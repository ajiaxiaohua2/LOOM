import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from typing import List


from base.seq_recommender import SequentialRecommender
from util.evaluation import ranking_evaluation
from util.sampler import next_batch_sequence_for_test, negSamp


# ------------------- 反频率负采样权重 -------------------
def compute_item_freq(data):
    freq = np.zeros(data.item_num + 1, dtype=np.int64)
    for _, items in data.original_seq:
        for it in items:
            freq[it] += 1
    weights = 1.0 / (freq + 1)
    weights[0] = 0.0
    return weights / weights.sum()

def get_sinusoid_encoding_table(n_position: int, d_hid: int) -> torch.FloatTensor:
    """
    生成长度为 n_position，隐藏维度为 d_hid 的正余弦位置编码表，
    参考 “Attention Is All You Need” 中的实现，并在最后除以 4.0。
    返回形状 [n_position, d_hid] 的 torch.FloatTensor。
    """
    def get_angle(pos: int, i_hid: int) -> float:
        return pos / (10000 ** (2 * (i_hid // 2) / d_hid))

    # 先生成 [n_position x d_hid] 的角度矩阵
    table = np.array([[get_angle(p, i) for i in range(d_hid)]
                      for p in range(n_position)], dtype=np.float32)
    # 偶数列用 sin，奇数列用 cos
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    # 论文里在 Sin/Cos 之后再除以 4.0
    table = table / 4.0

    return torch.from_numpy(table)

# ------------------- 负频率负采样 -------------------
def negSamp_fre(temLabel: dict, sampSize: int,
                neg_frequency: np.ndarray,
                pos_los: int) -> List[int]:
    """
    temLabel: 当前正样本集合的字典（key=item_id）
    sampSize: 需要采样的负样本数量
    neg_frequency: 长度为 item_num+1 的频率权重数组
    pos_los: 本位置的正样本 item_id，用于避免采到自己
    返回一个长度为 sampSize 的负样本列表
    """
    # 所有 item 的下标池
    pool = np.arange(len(neg_frequency))
    # 频率权重归一化
    p = neg_frequency / neg_frequency.sum()
    negs = []
    while len(negs) < sampSize:
        # 多项式分布采样
        cand = np.random.choice(pool, p=p)
        if cand != pos_los and cand not in temLabel:
            negs.append(int(cand))
    return negs


# ------------------- 本地训练 batch 生成器 -------------------
def next_batch_sequence(data, batch_size, max_len=50, neg_weights=None):
    training_data = data.original_seq[:]
    random.shuffle(training_data)
    ptr, N = 0, len(training_data)
    while ptr < N:
        batch = training_data[ptr:ptr+batch_size]
        B = len(batch)
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        y   = np.zeros((B, max_len), dtype=int)
        neg = np.zeros((B, max_len), dtype=int)
        lengths = []
        uids = []

        for i, (u, items) in enumerate(batch):
            L = len(items)
            start = max(0, L - max_len)
            length = min(L - 1, max_len)

            seq[i, :length] = items[start:start+length]
            pos[i, :length] = np.arange(1, length+1)
            if length > 1:
                y[i, :length-1] = items[start+1:start+length]

            # 反频率负采样（或 uniform）
            if neg_weights is not None:
                temLabel = {it:1 for it in items[start:start+length]}
                negs = negSamp_fre(temLabel, length, neg_weights, pos_los=None)
            else:
                pool = list(range(1, data.item_num+1))
                negs = random.sample(pool, length)
            neg[i, :length] = negs

            lengths.append(length)
            uids.append(data.seq[u])

        ptr += batch_size
        yield (
            torch.LongTensor(seq),
            torch.LongTensor(pos),
            torch.LongTensor(y),
            torch.LongTensor(neg),
            torch.LongTensor(lengths),   # ← 这里
            torch.LongTensor(uids),
            data.adjs
        )
# ------------------- 测试时 batch 生成器 -------------------
def next_batch_sequence_for_test(data, batch_size, max_len=50):
    """
    逐批返回 (seqs, poses, uids)
    """
    users = [u for u, _ in data.original_seq if u in data.test_set]
    ptr = 0
    N = len(users)
    while ptr < N:
        batch = users[ptr:ptr+batch_size]
        B = len(batch)
        seqs = np.zeros((B, max_len), dtype=int)
        poses = np.zeros((B, max_len), dtype=int)
        uids = []
        for i, u in enumerate(batch):
            hist = data.original_seq_map[u][-max_len:]
            L = len(hist)
            seqs[i, :L] = hist
            poses[i, :L] = np.arange(1, L+1)
            uids.append(data.seq[u])
        ptr += batch_size
        yield seqs, poses, uids

# ------------------- Additive Attention -------------------
class AdditiveAttention(nn.Module):
    def __init__(self, query_dim, candidate_dim):
        super().__init__()
        self.fc = nn.Linear(candidate_dim, query_dim)
        self.v  = nn.Parameter(torch.empty(query_dim, 1))
        nn.init.uniform_(self.v, -0.1, 0.1)

    def forward(self, candidates):
        x = torch.tanh(self.fc(candidates))       # [B x N x Q]
        scores = (x @ self.v).squeeze(-1)         # [B x N]
        w = F.softmax(scores, dim=1)              # [B x N]
        return (w.unsqueeze(1) @ candidates).squeeze(1)  # [B x C]

# ------------------- Sinusoidal Positional Encoding -------------------
def get_sinusoid_encoding_table(n_position, d_hid):
    def get_angle(pos, i_hid):
        return pos / (10000 ** (2 * (i_hid // 2) / d_hid))
    table = np.array([[get_angle(p, i) for i in range(d_hid)] for p in range(n_position)], dtype=np.float32)
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.FloatTensor(table) / 4.0

# ------------------- Transformer Block -------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-8)

    def forward(self, x):
        # x: [B, L, D] → [L, B, D]
        x2 = x.transpose(0, 1)
        # causal mask
        mask = ~torch.tril(torch.ones(x2.size(0), x2.size(0), device=x.device)).bool()
        attn_out, _ = self.attn(x2, x2, x2, attn_mask=mask)
        x = self.norm1(x + attn_out.transpose(0,1))
        x2 = self.ffn(x)
        return self.norm2(x + x2)


def sparse_dropout(adj_cpu: torch.sparse.FloatTensor,
                   drop_prob: float,
                   training: bool = True) -> torch.sparse.FloatTensor:
    """
    只在 training=True 且 drop_prob>0 时对 CPU 上的 coalesced 稀疏矩阵做 Bernoulli dropout。
    不再调用 ._indices() / ._values() 在 GPU 上，以免触发后端不支持的错误。
    """
    if not training or drop_prob <= 0.0:
        return adj_cpu

    # adj_cpu 一定是 CPU 上的 sparse_coo_tensor
    idx = adj_cpu._indices()   # [2, nnz]
    vals = adj_cpu._values()   # [nnz]

    keep = (torch.rand(vals.shape) > drop_prob)
    new_idx = idx[:, keep]
    new_val = vals[keep]

    return torch.sparse_coo_tensor(
        new_idx,
        new_val,
        adj_cpu.shape,
        device='cpu'
    )

# ------------------- SelfGNN_Model 类中的 __init__ -------------------
class SelfGNN_Model(nn.Module):
    def __init__(self, data, emb_size, max_len, T, L,
                 gru_dim, sal_dim, tr_layers, heads, drop, ssl_pairs):
        super().__init__()
        self.d = emb_size

        # --- embeddings ---
        self.user_emb = nn.Embedding(len(data.seq), emb_size)
        self.item_emb = nn.Embedding(data.item_num + 1, emb_size)
        # time‐view embeddings
        self.time_emb = nn.ParameterList([nn.Parameter(torch.randn(emb_size)) for _ in range(T)])

        # --- positional encoding ---
        # 这里改成调用顶层函数 get_sinusoid_encoding_table
        pe = get_sinusoid_encoding_table(max_len + 1, emb_size)
        self.register_buffer('pos_emb', pe)

        # --- GNN layers ---
        self.gc_layers = nn.ModuleList([nn.Linear(emb_size, emb_size, bias=False) for _ in range(L)])
        self.edge_dropout = nn.Dropout(drop)

        # --- GRU over views ---
        self.gru = nn.GRU(emb_size, gru_dim, batch_first=True)

        # --- view‐level fusion ---
        self.add_int   = AdditiveAttention(gru_dim, gru_dim)
        self.multi_int = nn.MultiheadAttention(gru_dim, heads, dropout=drop)
        self.norm_int  = nn.LayerNorm(gru_dim, eps=1e-8)
        self.ffn_int   = nn.Sequential(
            nn.Linear(gru_dim, gru_dim*4),
            nn.GELU(),
            nn.Linear(gru_dim*4, gru_dim),
            nn.Dropout(drop)
        )
        self.norm_int2 = nn.LayerNorm(gru_dim, eps=1e-8)

        # --- sequence Transformer ---
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(emb_size, heads, drop) for _ in range(tr_layers)
        ])

        # --- per-view SSL MLPs ---
        self.ssl_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gru_dim * 3, sal_dim),
                nn.LeakyReLU(),
                nn.Linear(sal_dim, 1)
            )
            for _ in range(T)
        ])
        self.ssl_pairs = ssl_pairs

    def short_gnn(self, adjs):
        """
        输入：
          adjs: List[ sparse.FloatTensor ] （可能都在 CPU 上）
        输出：
          views: Tensor [U x T x D]（全部在 GPU 上）
        """
        u0 = self.user_emb.weight      # [U, D], on GPU
        i0 = self.item_emb.weight      # [V, D], on GPU
        device = u0.device
        views = []

        for k, A in enumerate(adjs):
            # 1) 先把原始 A coalesce 到 CPU
            Aco_cpu = A.coalesce().cpu()  # 确保在 CPU
            # 2) 在 CPU 上做 dropout
            A_drop_cpu = sparse_dropout(Aco_cpu, self.edge_dropout.p, self.training)
            # 3) 再搬到 GPU
            A_drop = A_drop_cpu.to(device)

            # 4) time‐view embedding
            t_idx = torch.LongTensor([k]).to(device)  # [1]
            t_emb = self.time_emb(t_idx)              # [1, D]

            # 5) item embedding + 时间偏移
            i0t = i0 + t_emb                           # [V, D]

            # 6) 消息传播 （GPU上）
            x = torch.sparse.mm(A_drop, i0t)           # [U, D]

            # 7) GNN 层堆叠
            h = u0                                    # [U, D]
            res = [h]
            for g in self.gc_layers:
                h = F.leaky_relu(g(x) + h)
                res.append(h)

            # 8) 合并所有层输出
            views.append(torch.stack(res, dim=0).sum(0))  # [U, D]

        # 返回 [U, T, D]（GPU 上）
        return torch.stack(views, dim=1)       # [U x T x D]

    def forward(self, seq, pos, adjs, uids, lengths):
        # 1) short_gnn → views: [U, T, D]
        views = self.short_gnn(adjs)
        # 2) GRU → out: [U, T, G]
        out, _ = self.gru(views)
        # 3) view fusion … 得到 long_int: [U, G]
        # 4) seq transformer
        seq_e = self.item_emb(seq) * math.sqrt(self.d)
        seq_e = seq_e + self.pos_emb[pos]
        for blk in self.transformer_blocks:
            seq_e = blk(seq_e)  # [B, L, D]
        # **改为取每条序列的最后一个有效位置**
        idx = (lengths - 1).clamp(min=0)           # Tensor([len1-1, len2-1, …])
        inst = seq_e[torch.arange(seq_e.size(0)), idx]  # [B, D]
        # 5) final repr
        u_repr = long_int[uids] + inst               # [B, D]
        return u_repr, inst, out

    def ssl_loss(self, h, uids):
        H = h[uids]                             # [B x T x G]
        B, T, G = H.shape
        idx = torch.arange(B, device=H.device)
        hu = H.sum(1)
        loss = 0.0
        for k in range(T):
            ip = torch.randint(T, (B,), device=H.device)
            iq = torch.randint(T, (B,), device=H.device)
            hp = H[idx, ip]
            hq = H[idx, iq]
            inp = torch.cat([hp, hq, hu], dim=1)
            w = self.ssl_mlps[k](inp).squeeze(-1)
            loss += F.relu(1 - w).mean()
        return loss / T

# ------------------- SelfGNN Recommender -------------------
    # ------------------- SelfGNN 推荐器中的 __init__ -------------------
class SelfGNN(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super().__init__(conf, training_set, test_set)
        cfg = self.config['SelfGNN']
        self.test_set = test_set
        self.max_len = self.max_len
        self.rank_list = [int(k) for k in self.ranking]
        self.neg_weights = compute_item_freq(self.data)
        self.ssl_lambda = float(cfg.get('ssl.lambda', 1e-6))
        self.tst_epoch = int(cfg.get('tstEpoch', 1))

        self.model = SelfGNN_Model(
            data=self.data,
            emb_size=self.emb_size,
            max_len=self.max_len,
            T=int(cfg['num_intervals']),
            L=int(cfg['num_gnn_layers']),
            gru_dim=int(cfg['gru_hidden_dim']),
            sal_dim=int(cfg['num_ssl_hidden']),
            tr_layers=int(cfg['num_transformer_layers']),
            heads=int(cfg['num_heads']),
            drop=float(cfg['dropout']),
            ssl_pairs=int(self.config['training']['ssl_pairs'])
        ).cuda()

        self.optimizer = Adam(
            self.model.parameters(),
            lr=self.lRate,
            weight_decay=self.reg
        )
        self.scheduler = ExponentialLR(self.optimizer, gamma=float(cfg.get('lr_decay', 0.99)))

        # ------------------- SelfGNN 推荐器中的 train 方法 -------------------

    def train(self):
        total_steps = math.ceil(len(self.data.original_seq) / self.batch_size)
        for epoch in range(self.maxEpoch):
            self.model.train()
            for step, (seq, pos, y, neg, lengths, uids, adjs) in enumerate(
                    next_batch_sequence(self.data, self.batch_size, self.max_len, self.neg_weights)
            ):
                # 全部搬到 GPU
                seq, pos, y, neg, lengths, uids = [
                    t.cuda() for t in (seq, pos, y, neg, lengths, uids)
                ]

                # 把 lengths 也传进去
                r, inst, h = self.model(seq, pos, lengths, adjs, uids)

                # BPR 损失
                pe = self.model.item_emb(y)
                ne = self.model.item_emb(neg)
                pl = (r.unsqueeze(1) * pe).sum(-1)
                nl = (r.unsqueeze(1) * ne).sum(-1)
                mask = (y != 0)
                rec_loss = -F.logsigmoid(pl[mask] - nl[mask]).mean()

                ssl_loss = self.model.ssl_loss(h, uids)
                loss = rec_loss + self.ssl_lambda * ssl_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                if step % 50 == 0:
                    print(f"[E{epoch + 1} S{step + 1}/{total_steps}] "
                          f"Rec={rec_loss:.4f} SSL={ssl_loss:.4f} L2={l2:.4f}")

            self.scheduler.step()
            if (epoch + 1) % self.tst_epoch == 0 or epoch == self.maxEpoch - 1:
                self.evaluate(epoch)

    def evaluate(self, epoch):
        self.model.eval()
        print(f"\n--- Full‐ranking Eval @ epoch {epoch + 1} ---")

        # 1) 全部测试用户
        users = [u for u, _ in self.data.original_seq if u in self.data.test_set]
        B = len(users)
        max_k = max(self.rank_list)

        # 2) 构造大 batch 的 seq, pos, lengths, uids
        seqs = np.zeros((B, self.max_len), dtype=np.int64)
        poses = np.zeros_like(seqs)
        lengths = np.zeros(B, dtype=np.int64)
        uids = []
        for i, u in enumerate(users):
            hist = self.data.original_seq_map[u][-self.max_len:]
            L = len(hist)
            seqs[i, :L] = hist
            poses[i, :L] = np.arange(1, L + 1)
            lengths[i] = L - 1
            uids.append(self.data.seq[u])

        device = next(self.model.parameters()).device
        seq_t = torch.LongTensor(seqs).to(device)
        pos_t = torch.LongTensor(poses).to(device)
        len_t = torch.LongTensor(lengths).to(device)
        uids_t = torch.LongTensor(uids).to(device)

        # 3) GPU forward → CPU scores
        with torch.no_grad():
            r, _, _ = self.model(seq_t, pos_t, self.data.adjs, uids_t, len_t)
            scores = (r @ self.model.item_emb.weight.t()).cpu()
        torch.cuda.empty_cache()

        # 4) CPU 上 mask & topk
        mask = torch.zeros_like(scores, dtype=torch.bool)
        for i, u in enumerate(users):
            seen = set(self.data.original_seq_map[u])
            mask[i, list(seen)] = True
            mask[i, 0] = True
        vals, idxs = scores.masked_fill(mask, float('-inf')).topk(max_k, dim=1)
        vals, idxs = vals.tolist(), idxs.tolist()

        # 5) 构造 recs
        recs = {}
        for i, u in enumerate(users):
            recs[u] = [(self.data.id2item[idx], float(val))
                       for idx, val in zip(idxs[i], vals[i])
                       if idx != 0 and idx in self.data.id2item]

        # 6) 一次性调用 ranking_evaluation
        measure = ranking_evaluation(self.data.test_set, recs, self.rank_list)
        for k in self.rank_list:
            hr = float(measure[1].split(':')[1])
            ndcg = float(measure[2].split(':')[1])
            print(f"Epoch {epoch + 1} HR@{k} = {hr:.4f}, NDCG@{k} = {ndcg:.4f}")

    def test(self):
        return self.evaluate(0)