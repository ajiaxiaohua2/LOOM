import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from tqdm import tqdm
import time

# ----------- Configs -----------
train_file = '../dataset/amazon-kindle/train_1.txt'
test_file  = '../dataset/amazon-kindle/test_1.txt'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
embed_dim = 64
batch_size = 128
num_epochs = 100   # 调试阶段建议小一点
T = 4
gcn_layers = 2
seq_maxlen = 50
la_blocks = 2
K = 20
reg_weight = 1e-4

# --------- Data Utilities ---------
def parse_behavior_line(line):
    u, items = line.strip().split(':')
    u = int(u) - 1
    seq = []
    for x in items.strip().split():
        if '@' in x:
            i, t = x.split('@')
            seq.append((int(i)-1, int(t)))
        else:
            seq.append((int(x)-1, 0))
    return u, seq

def pairwise_collate(batch):
    uids, prefixes, pos, neg = zip(*batch)
    batch_prefixes = []
    for prefix in prefixes:
        items = [i for i, t in prefix]
        if len(items) < seq_maxlen:
            padded = [0]*(seq_maxlen - len(items)) + items
        else:
            padded = items[-seq_maxlen:]
        batch_prefixes.append(padded)
    return (
        torch.tensor(uids, dtype=torch.long),
        torch.tensor(batch_prefixes, dtype=torch.long),
        torch.tensor(pos, dtype=torch.long),
        torch.tensor(neg, dtype=torch.long)
    )

def load_data_with_ts(file):
    users, items, times = set(), set(), []
    data = []
    with open(file) as f:
        for line in f:
            u, seq = parse_behavior_line(line)
            users.add(u)
            for i, t in seq:
                items.add(i)
                times.append(t)
            data.append((u, seq))
    return data, users, items, min(times), max(times)

train_data, users, items, t_min, t_max = load_data_with_ts(train_file)
test_data, _, _, _, _ = load_data_with_ts(test_file)
num_users = max(users) + 1
num_items = max(items) + 1

user_train_hist = defaultdict(list)
for u, seq in train_data:
    user_train_hist[u].extend([i for i, t in seq])

def split_time_intervals(ts, T, t_min, t_max):
    period_len = max(1, (t_max - t_min + 1) / T)
    return int((ts - t_min) // period_len) if t_max != t_min else 0

def build_short_graphs(train_data, T, t_min, t_max):
    graphs = [ [] for _ in range(T) ]
    for u, seq in train_data:
        for i, t in seq:
            t_idx = split_time_intervals(t, T, t_min, t_max)
            graphs[t_idx].append((u, i))
    return graphs

graphs = build_short_graphs(train_data, T, t_min, t_max)

# --------- Short-term GCN ---------
class ShortTermGCN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, T, gcn_layers):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)
        self.T = T
        self.gcn_layers = gcn_layers
        self.embed_dim = embed_dim

    def forward(self, graphs):
        user_emb_t, item_emb_t = [], []
        for t in range(self.T):
            u_emb = self.user_emb.weight
            i_emb = self.item_emb.weight
            edges = graphs[t]
            if not edges:
                u_emb_layers = [u_emb] * (self.gcn_layers + 1)
                i_emb_layers = [i_emb] * (self.gcn_layers + 1)
            else:
                u_nodes, i_nodes = zip(*edges)
                u_nodes = torch.LongTensor(u_nodes).to(u_emb.device)
                i_nodes = torch.LongTensor(i_nodes).to(u_emb.device)
                vals = torch.ones(len(u_nodes), device=u_emb.device)
                adj_u2i = torch.sparse_coo_tensor(
                    torch.stack([u_nodes, i_nodes]),
                    vals, (self.user_emb.num_embeddings, self.item_emb.num_embeddings)
                ).coalesce()
                deg_u = torch.sparse.sum(adj_u2i, 1).to_dense().unsqueeze(1).clamp(min=1)
                adj_i2u = torch.sparse_coo_tensor(
                    torch.stack([i_nodes, u_nodes]),
                    vals, (self.item_emb.num_embeddings, self.user_emb.num_embeddings)
                ).coalesce()
                deg_i = torch.sparse.sum(adj_i2u, 1).to_dense().unsqueeze(1).clamp(min=1)
                u_list, i_list = u_emb, i_emb
                u_emb_layers, i_emb_layers = [u_list], [i_list]
                for l in range(self.gcn_layers):
                    u_new = torch.sparse.mm(adj_u2i, i_list) / deg_u
                    i_new = torch.sparse.mm(adj_i2u, u_list) / deg_i
                    u_list = F.leaky_relu(u_new)
                    i_list = F.leaky_relu(i_new)
                    u_emb_layers.append(u_list)
                    i_emb_layers.append(i_list)
            user_emb_t.append(torch.cat(u_emb_layers, dim=-1))  # [num_users, embed_dim * (gcn_layers+1)]
            item_emb_t.append(torch.cat(i_emb_layers, dim=-1))
        return user_emb_t, item_emb_t

# --------- SelfGNN Main Model ---------
class SelfGNN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, T, gcn_layers, la_blocks, seq_maxlen):
        super().__init__()
        self.short_gcn = ShortTermGCN(num_users, num_items, embed_dim, T, gcn_layers)
        self.gru_user = nn.GRU(embed_dim*(gcn_layers+1), embed_dim, batch_first=True)
        self.attn_user = nn.MultiheadAttention(embed_dim, 2, batch_first=True)
        self.pos_emb = nn.Embedding(seq_maxlen, embed_dim)
        self.item_proj = nn.Linear(embed_dim * (gcn_layers + 1), embed_dim)
        self.la_blocks = la_blocks
        self.seq_maxlen = seq_maxlen
        self.embed_dim = embed_dim

    def compute_interval_embeddings(self, u_embs, i_embs):
        u_stack = torch.stack([u_embs[t] for t in range(T)], dim=1) # [num_users, T, dim_all]
        out, _ = self.gru_user(u_stack)
        attn_out, _ = self.attn_user(out, out, out)
        interval_emb_user = attn_out.sum(dim=1)      # [num_users, dim]
        i_stack = torch.stack([i_embs[t] for t in range(T)], dim=1)
        interval_emb_item = i_stack.mean(dim=1)      # [num_items, dim_all]
        return interval_emb_user, interval_emb_item

    def forward(self, uids, prefixes, interval_emb_user, interval_emb_item):
        user_final = interval_emb_user[uids]   # [batch, dim]
        interval_emb_item_proj = self.item_proj(interval_emb_item)  # [num_items, dim]
        item_vecs = interval_emb_item_proj[prefixes]           # [batch, seq_maxlen, dim]
        pos_idx = torch.arange(item_vecs.shape[1], device=item_vecs.device).unsqueeze(0)
        item_vecs = item_vecs + self.pos_emb(pos_idx)
        x = item_vecs
        for _ in range(self.la_blocks):
            x_, _ = self.attn_user(x, x, x)
            x = F.relu(x_ + x)
        user_inst_embs = x.sum(dim=1)        # [batch, dim]
        user_final = user_final + user_inst_embs
        return user_final, interval_emb_item_proj

# --------- Dataset For Training ---------
class PairwiseRecDataset(Dataset):
    def __init__(self, train_data, num_items):
        self.samples = []
        for u, seq in train_data:
            seen = set(i for i, t in seq)
            for idx in range(1, len(seq)):
                prefix = seq[:idx]
                pos = seq[idx][0]
                neg = torch.randint(0, num_items, (1,)).item()
                while neg in seen:
                    neg = torch.randint(0, num_items, (1,)).item()
                self.samples.append((u, prefix, pos, neg))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

train_set = PairwiseRecDataset(train_data, num_items)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=pairwise_collate, num_workers=2)

# --------- Training & Evaluation ---------
def pairwise_hinge_loss(user_vec, pos_item_vec, neg_item_vec):
    return (1 - (user_vec * pos_item_vec).sum(-1) + (user_vec * neg_item_vec).sum(-1)).clamp(min=0).mean()

def evaluate(model, interval_emb_user, interval_emb_item):
    model.eval()
    # 收集所有测试用户的prefix和uid
    test_prefixes = []
    test_uids = []
    gt_items = []
    mask_items = []
    for u, seq in test_data:
        train_hist = user_train_hist.get(u, [])
        if not train_hist: continue
        prefix = train_hist[-seq_maxlen:]
        pad = [0] * (seq_maxlen - len(prefix))
        test_prefixes.append(pad + prefix)
        test_uids.append(u)
        gt_items.append(seq[-1][0])
        mask_items.append(set(train_hist))

    test_prefixes = torch.tensor(test_prefixes, dtype=torch.long).to(device)
    test_uids = torch.tensor(test_uids, dtype=torch.long).to(device)
    gt_items = torch.tensor(gt_items, dtype=torch.long).to(device)
    batch_size_eval = 1024
    hits, ndcg, total = 0, 0.0, 0

    with torch.no_grad():
        for batch_start in range(0, len(test_uids), batch_size_eval):
            batch_end = min(batch_start + batch_size_eval, len(test_uids))
            uids_batch = test_uids[batch_start:batch_end]
            prefixes_batch = test_prefixes[batch_start:batch_end]
            gt_batch = gt_items[batch_start:batch_end]
            mask_batch = mask_items[batch_start:batch_end]

            user_final, item_final = model(uids_batch, prefixes_batch, interval_emb_user, interval_emb_item)
            scores = user_final @ item_final.t()    # [batch, num_items]
            for i, train_set in enumerate(mask_batch):
                scores[i, list(train_set)] = -1e9
            topk = scores.topk(K, dim=1).indices.cpu()
            gt_batch_cpu = gt_batch.cpu()
            for i in range(topk.size(0)):
                topk_list = topk[i].tolist()
                gt = gt_batch_cpu[i].item()
                if total < 5:  # 只打印前几个
                    print(f"[EVAL] GT: {gt}, TopK: {topk_list[:10]}")
                if gt in topk_list:
                    hits += 1
                for idx, it in enumerate(topk_list):
                    if it == gt:
                        ndcg += 1 / math.log2(idx + 2)
                        break
                total += 1
    return hits / total if total > 0 else 0, ndcg / total if total > 0 else 0

# --------- MAIN TRAINING LOOP ---------
model = SelfGNN(num_users, num_items, embed_dim, T, gcn_layers, la_blocks, seq_maxlen).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=reg_weight)
best_recall, best_ndcg = 0.0, 0.0

for ep in range(1, num_epochs+1):
    model.train()
    total_loss = 0.0
    t0 = time.time()
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {ep}")
    for batch_idx, (uids, prefixes, pos, neg) in pbar:
        uids = uids.to(device)
        prefixes = prefixes.to(device)
        pos = pos.to(device)
        neg = neg.to(device)

        u_embs, i_embs = model.short_gcn(graphs)
        for t in range(T):
            u_embs[t] = u_embs[t].to(device)
            i_embs[t] = i_embs[t].to(device)
        interval_emb_user, interval_emb_item = model.compute_interval_embeddings(u_embs, i_embs)
        interval_emb_user = interval_emb_user.to(device)
        interval_emb_item = interval_emb_item.to(device)

        user_vec, item_vec = model(uids, prefixes, interval_emb_user, interval_emb_item)
        pos_item_vec = item_vec[pos]
        neg_item_vec = item_vec[neg]
        loss = pairwise_hinge_loss(user_vec, pos_item_vec, neg_item_vec)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if batch_idx == 0 and ep == 1:
            print("\n[DEBUG BATCH 0]")
            print("Prefix (first sample):", prefixes[0].cpu().tolist())
            print("Pos item:", pos[0].item(), "Neg item:", neg[0].item())
            print("User emb sample:", user_vec[0][:5].detach().cpu().numpy())
            print("Pos emb sample:", pos_item_vec[0][:5].detach().cpu().numpy())
            print("Neg emb sample:", neg_item_vec[0][:5].detach().cpu().numpy())
            print("Dot(score) pos:", (user_vec[0] * pos_item_vec[0]).sum().item(),
                  "neg:", (user_vec[0] * neg_item_vec[0]).sum().item())
        if batch_idx % 20 == 0:
            pbar.set_postfix({'loss': loss.item()})

    recall20, ndcg20 = evaluate(model, interval_emb_user, interval_emb_item)
    print(f"Epoch {ep}: Loss={total_loss/len(train_loader):.4f}, Recall@20={recall20:.4f}, NDCG@20={ndcg20:.4f}, time={time.time()-t0:.1f}s")
    if recall20 > best_recall: best_recall = recall20
    if ndcg20 > best_ndcg: best_ndcg = ndcg20

print(f"Best Recall@20={best_recall:.4f}, Best NDCG@20={best_ndcg:.4f}")