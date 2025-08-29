import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from base.seq_recommender import SequentialRecommender
from util.loss_torch import l2_reg_loss
from random import shuffle
from util.evaluation import ranking_evaluation

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ----- GSAU Utilities -----

def u_i_neg_item_sampling(pos_item_emb):
    """
    Negative sampling by shuffling positive embeddings without retaining any in-place matches.
    """
    N = pos_item_emb.size(0)
    if N < 2:
        return pos_item_emb
    while True:
        perm = torch.randperm(N, device=pos_item_emb.device)
        neg = pos_item_emb[perm]
        if not (perm == torch.arange(N, device=perm.device)).any():
            return neg


def alignment(x, y, alpha=2):
    """
    Alignment loss: mean(||x - y||^alpha).
    """
    return (x - y).norm(p=2, dim=1).pow(alpha).mean()


def uniformity(x, y=None, t=2.0, sample_size=1024, eps=1e-6):
    """
    Uniformity loss:
      - intra-view if y is None: log mean exp(-t * pairwise_dist2(x))
      - cross-view if y provided: log mean exp(-t * ||x - y||^2)
    Random sampling to limit to sample_size.
    """
    N = x.size(0)
    if y is None:
        if N < 2:
            return torch.tensor(0., device=x.device)
        if N > sample_size:
            idx = torch.randperm(N, device=x.device)[:sample_size]
            x = x[idx]
            N = x.size(0)
            if N < 2:
                return torch.tensor(0., device=x.device)
        dist2 = torch.pdist(x, p=2).pow(2)
        val = torch.exp(-t * dist2).mean()
        return torch.log(val + eps)
    else:
        if N == 0:
            return torch.tensor(0., device=x.device)
        if N > sample_size:
            idx = torch.randperm(N, device=x.device)[:sample_size]
            x = x[idx]
            y = y[idx]
        dist2 = (x - y).norm(p=2, dim=1).pow(2)
        val = torch.exp(-t * dist2).mean()
        return torch.log(val + eps)


def gather_indexes(seq_emb, index):
    """
    Given seq_emb [B, L, D] and index [B, 1], return [B, D] embeddings at specified positions.
    """
    batch_size = seq_emb.size(0)
    idx = torch.arange(batch_size, device=seq_emb.device)
    pos = index.squeeze(-1)
    return seq_emb[idx, pos]

# ---------------------------------------

def next_batch_sequence(data, batch_size, max_len=50):
    """
    Yield (users, seq, pos, y, seq_len) for GSAU training.
    data.original_seq: list of (user_id, item_sequence).
    """
    training_data = data.original_seq.copy()
    shuffle(training_data)
    ptr = 0
    data_size = len(training_data)

    while ptr < data_size:
        end = min(ptr + batch_size, data_size)
        batch = training_data[ptr:end]
        B = len(batch)
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        y = np.zeros((B, max_len), dtype=int)
        seq_len = np.zeros(B, dtype=int)
        users = np.zeros(B, dtype=int)

        for n, (user_id, items_seq) in enumerate(batch):
            users[n] = user_id
            L_full = len(items_seq)
            start = max(0, L_full - max_len)
            truncated = items_seq[start:]
            L = len(truncated) - 1
            if L <= 0:
                continue
            seq_len[n] = L
            seq[n, :L] = truncated[:-1]
            pos[n, :L] = np.arange(1, L+1)
            y[n, :L] = truncated[1:]

        ptr = end
        yield users, seq, pos, y, seq_len


class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, A_hat, n_layers, emb_size):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers
        self.A_hat = A_hat
        self.embedding = nn.Embedding(num_users + num_items, emb_size)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self):
        all_emb = self.embedding.weight
        embs = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.A_hat, all_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1).mean(dim=1)
        user_emb = embs[:self.num_users]
        item_emb = embs[self.num_users:]
        return user_emb, item_emb


class GSAU(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super().__init__(conf, training_set, test_set)
        cfg = self.config['GSAU']
        # Core hyperparameters
        self.gamma = float(cfg.get('gamma', 0.1))
        self.use_rec_loss = bool(cfg.get('use_rec_loss', True))
        self.n_gcn_layers = int(cfg.get('gcn_layers', 3))
        try:
            self.reg = float(self.config['reg.lambda'])
        except:
            self.reg = float(self.config.get('reg', 0.0))

        # 1) Load rating file and map to 0-based if needed
        tr_file = self.config['training.set'] + '.rating'
        data_arr = np.loadtxt(tr_file, delimiter=',', dtype=int)
        need_map_users = data_arr[:, 0].min() >= 1
        need_map_items = data_arr[:, 1].min() >= 1
        if need_map_users:
            data_arr[:, 0] -= 1
        if need_map_items:
            data_arr[:, 1] -= 1
        users_arr, items_arr = data_arr[:, 0], data_arr[:, 1]

        # 2) Remap original_seq to 0-based
        if need_map_users or need_map_items:
            new_seq = []
            for uid, seq in self.data.original_seq:
                uid0 = (int(uid) - 1) if (need_map_users and int(uid) >= 1) else int(uid)
                seq0 = [((int(i) - 1) if (need_map_items and int(i) >= 1) else int(i)) for i in seq]
                new_seq.append((uid0, seq0))
            self.data.original_seq = new_seq

        # 3) Build adjacency for LightGCN
        num_users = int(users_arr.max()) + 1
        num_items = int(items_arr.max()) + 1
        self.num_users = num_users
        self.num_items = num_items
        N = num_users + num_items
        src = np.concatenate([users_arr, items_arr + num_users])
        dst = np.concatenate([items_arr + num_users, users_arr])
        idx = torch.tensor(np.vstack((src, dst)), dtype=torch.long)
        vals = torch.ones(idx.size(1), dtype=torch.float)
        deg = torch.zeros(N, dtype=torch.float).scatter_add_(0, idx[0], vals)
        inv_sqrt = deg.pow(-0.5)
        inv_sqrt[inv_sqrt == float('inf')] = 0
        norm_vals = inv_sqrt[idx[0]] * vals * inv_sqrt[idx[1]]
        A_hat = torch.sparse_coo_tensor(idx, norm_vals, (N, N)).coalesce().to(device)
        self.gcn = LightGCN(num_users, num_items, A_hat, self.n_gcn_layers, self.emb_size).to(device)

        # 4) Sequence & position embeddings
        self.item_emb_seq = nn.Embedding(self.data.item_num + 1, self.emb_size, padding_idx=0).to(device)
        nn.init.xavier_uniform_(self.item_emb_seq.weight)
        self.pos_emb = nn.Embedding(self.max_len + 1, self.emb_size).to(device)
        nn.init.xavier_uniform_(self.pos_emb.weight)

        # 5) Transformer Encoder
        blocks = int(cfg.get('seq_layers', 2))
        heads = int(cfg.get('n_heads', 2))
        dr = float(cfg.get('drop_rate', 0.1))
        self.mask_rate = float(cfg.get('mask_rate', 0.2))
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.emb_size, nhead=heads, dropout=dr)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=blocks).to(device)
        self.final_norm = nn.LayerNorm(self.emb_size).to(device)

    def seq_forward(self, seq, pos):
        x = self.item_emb_seq(seq) * (self.emb_size ** 0.5) + self.pos_emb(pos)
        x = x.masked_fill((seq == 0).unsqueeze(-1), 0)
        L = x.size(1)
        attn_mask = torch.triu(torch.ones(L, L, device=device), 1).bool()
        h = x.transpose(0, 1)
        h = self.transformer(h, mask=attn_mask)
        h = h.transpose(0, 1)
        return self.final_norm(h)

    def train(self):
        # 1) 聚集所有需要优化的参数
        params = (
                list(self.gcn.parameters())
                + list(self.item_emb_seq.parameters())
                + list(self.pos_emb.parameters())
                + list(self.transformer.parameters())
                + list(self.final_norm.parameters())
        )
        optimizer = torch.optim.Adam(params, lr=self.lRate)

        # 2) 迭代训练
        for epoch in range(self.maxEpoch):
            self.gcn.train()
            self.transformer.train()
            self.final_norm.train()

            for idx, (users, seq, pos, y, seq_len) in enumerate(
                    next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)
            ):
                valid = seq_len > 0
                if not valid.any():
                    continue

                # ——— 数据转张量 ———
                users_t = torch.LongTensor(users[valid]).to(device)  # [B]
                seq_t = torch.LongTensor(seq[valid]).to(device)  # [B, L]
                pos_t = torch.LongTensor(pos[valid]).to(device)  # [B, L]
                y_t = torch.LongTensor(y[valid]).clamp(0, self.num_items - 1).to(device)  # [B, L]
                seq_len_t = torch.LongTensor(seq_len[valid]).to(device)  # [B]

                # ——— 序列编码器前向，取最后一步序列表示 ———
                seq_emb = self.seq_forward(seq_t, pos_t)  # [B, L, D]
                last_idx = (seq_len_t - 1).unsqueeze(-1)  # [B, 1]
                seq_last_emb = gather_indexes(seq_emb, last_idx)  # [B, D]

                # ——— 图编码器前向，拿到全量嵌入后切当前批次 ———
                user_emb_full, item_emb_full = self.gcn()  # [U, D], [I, D]
                # 当前批次的用户 & 对应最后一步的物品索引
                last_items = y_t[torch.arange(len(seq_t), device=device), (seq_len_t - 1)]  # [B]
                # 只对本批次做对齐和均匀性
                graph_user_emb = user_emb_full[users_t]  # [B, D]
                graph_item_emb = item_emb_full[last_items]  # [B, D]

                # 1) 图－序列对齐（Graph-Sequential Alignment）
                graph_align = alignment(graph_user_emb, graph_item_emb)

                # 2) 图均匀性（Graph Uniformity）
                lu_user = uniformity(graph_user_emb)
                lu_item = uniformity(graph_item_emb)
                graph_uniform = self.gamma * (lu_user + lu_item)

                # 3) 序列对齐 / 推荐损失（Sequential Alignment / Rec Loss）
                if self.use_rec_loss:
                    logits = seq_last_emb @ self.item_emb_seq.weight.T
                    labels = last_items
                    sequential_align = F.cross_entropy(logits, labels)
                else:
                    sequential_align = alignment(seq_last_emb, graph_item_emb)

                # 4) 序列均匀性（Sequential Uniformity）
                neg_seq = u_i_neg_item_sampling(seq_last_emb)
                su_seq = uniformity(seq_last_emb)
                su_pos = uniformity(graph_item_emb)
                su_cross = uniformity(seq_last_emb, neg_seq)
                sequential_uniform = self.gamma * (su_seq + su_pos + su_cross)

                # 5) L2 正则化（图嵌入 + 序列/位置嵌入）
                all_weights = torch.cat([
                    self.gcn.embedding.weight,
                    self.item_emb_seq.weight,
                    self.pos_emb.weight
                ])
                reg_loss = l2_reg_loss(self.reg, all_weights)

                # 6) 总损失
                loss = (
                        graph_align
                        + graph_uniform
                        + sequential_align
                        + sequential_uniform
                        + reg_loss
                )

                if idx % 50 == 0:
                    print(f"Epoch {epoch} | "
                          f"g_align={graph_align.item():.4f} | g_uni={graph_uniform.item():.4f} | "
                          f"s_align={sequential_align.item():.4f} | s_uni={sequential_uniform.item():.4f} | "
                          f"reg={reg_loss.item():.4f} | total={loss.item():.4f}")
                # 7) 反向 & 更新
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

            # 每轮结束后评估
            self.fast_evaluation(epoch)

    def predict(self, seq, pos, seq_len, users=None):
        with torch.no_grad():
            seq = torch.LongTensor(seq).to(device)
            pos = torch.LongTensor(pos).to(device)
            seq_emb = self.seq_forward(seq, pos)
            last_idx = (torch.tensor(seq_len, device=device) - 1).unsqueeze(-1)
            s_emb = gather_indexes(seq_emb, last_idx)
            logits = s_emb @ self.item_emb_seq.weight.T
            return logits.cpu().numpy()

    def recommend(self, users, k=10, device=None):
        seqs = self.data._user_seq; poses = self.data._user_pos; sl = self.data._seq_len
        scores = self.predict(seqs, poses, sl)
        topk = np.argsort(scores, axis=1)[:, ::-1][:, :k]
        return {u: topk[i].tolist() for i, u in enumerate(users)}

    def test(self):
        rec_list = {}
        users = list(self.data.test_set.keys())
        n_users = len(users)

        # 构造所有用户的序列输入
        seqs = np.zeros((n_users, self.max_len), dtype=int)
        poses = np.zeros((n_users, self.max_len), dtype=int)
        seq_lens = [0] * n_users

        for idx, u in enumerate(users):
            hist = self.data.original_seq_map.get(u, [])
            if not hist:
                continue
            seq_in = hist[-self.max_len:]
            L = len(seq_in)
            seq_lens[idx] = L
            seqs[idx, :L] = seq_in
            poses[idx, :L] = np.arange(1, L + 1)

        # 分 batch 前向与 topk
        for start in range(0, n_users, self.batch_size):
            end = min(start + self.batch_size, n_users)
            batch_idxs = list(range(start, end))

            seq_batch = torch.LongTensor(seqs[batch_idxs]).to(device)  # [B, L]
            pos_batch = torch.LongTensor(poses[batch_idxs]).to(device)  # [B, L]
            lens_batch = [seq_lens[i] for i in batch_idxs]

            with torch.no_grad():
                # 序列编码与最后位置抽取
                seq_emb = self.seq_forward(seq_batch, pos_batch)  # [B, L, D]
                last_pos = torch.tensor([l - 1 for l in lens_batch],
                                        dtype=torch.long, device=device).unsqueeze(-1)
                s_emb = gather_indexes(seq_emb, last_pos)  # [B, D]

                # 一次性计算 scores 并取 topk
                scores = s_emb @ self.item_emb_seq.weight.T  # [B, I]
                topk_vals, topk_idx = torch.topk(scores, self.max_N, dim=1)  # [B, K]

            topk_idx = topk_idx.cpu().tolist()
            topk_vals = topk_vals.cpu().tolist()
            for offset, u in enumerate(users[start:end]):
                # 输出 (item_id, score) 格式，兼容现有评估逻辑
                rec_list[u] = list(zip(topk_idx[offset], topk_vals[offset]))

        # 确保每个测试用户都有返回
        for u in users:
            rec_list.setdefault(u, [])

        sample_u = next((u for u in users if u in self.data.original_seq_map), None)
        if sample_u is not None:
            print("=== Debug Sample After Test ===")
            print("User:", sample_u)
            print("Train hist (full):", self.data.original_seq_map[sample_u])
            print("Pred top5:", rec_list[sample_u][:5])
            print("Test target:", list(self.data.test_set[sample_u].keys()))
        return rec_list



    def fast_evaluation(self, epoch):
        from util.evaluation import ranking_evaluation

        print('Evaluating the model...')
        rec_list = self.test()

        # 用配置中的多个 Top-N 进行评价
        measure = ranking_evaluation(self.data.test_set, rec_list, self.topN)

        # 解析出各项指标，只拆分带冒号的行
        performance = {}
        for m in measure:
            line = m.strip()
            if ':' not in line:
                continue
            key, val = line.split(':', 1)
            try:
                performance[key] = float(val)
            except ValueError:
                # 如果 val 里还带有其他字符，比如 trailing '\n'，再做一次清洗
                performance[key] = float(val.strip())

        # 更新最优并保存
        if self.bestPerformance:
            count = sum(
                1 if self.bestPerformance[1][k] > performance[k] else -1
                for k in performance
            )
            if count < 0:
                self.bestPerformance = [epoch + 1, performance]
                self.save()
        else:
            self.bestPerformance = [epoch + 1, performance]
            self.save()

        # 打印实时和历史最优
        print('-' * 80)
        print(f'Real-Time Ranking Performance (Top-{self.max_N} Item Recommendation)')
        measure_str = ', '.join(f'{k}: {v}' for k, v in performance.items())
        print(f'*Current Performance*  Epoch: {epoch + 1}, {measure_str}')
        bp = ', '.join(f'{k}: {v}' for k, v in self.bestPerformance[1].items())
        print(f'*Best Performance*     Epoch: {self.bestPerformance[0]}, {bp}')
        print('-' * 80)

        return measure