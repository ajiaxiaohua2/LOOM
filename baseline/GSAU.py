# import os
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
# from torch.nn.utils.rnn import pack_padded_sequence
#
# # ------------- Configurations -------------
# train_file    = '../dataset/amazon-kindle/train_1.txt'
# test_file     = '../dataset/amazon-kindle/test_1.txt'
# embed_pth     = './results/lgnn_emb.pth'
# output_dir    = './results'
# os.makedirs(output_dir, exist_ok=True)
#
# device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
# # Model hyperparameters
# embed_dim     = 64    # latent dimension
# gamma         = 0.1   # uniformity weight
# lgcn_steps    = 2     # LightGCN propagation steps
# max_len       = 150    # max sequence length
# batch_size    = 64    # batch size
# learning_rate = 1e-3  # learning rate
# num_epochs    = 50    # number of epochs
# K             = 20    # cutoff for recall@K and ndcg@K
#
# # ---------- Data Preparation ----------
# class InteractionDataset(Dataset):
#     def __init__(self, path, max_len):
#         self.users, self.seqs, self.masks, self.targets = [], [], [], []
#         self.max_len = max_len
#         with open(path) as f:
#             for line in f:
#                 u_str, items_str = line.strip().split(':')
#                 u = int(u_str) - 1
#                 items = [int(i)-1 for i in items_str.split()]
#                 for t in range(1, len(items)):
#                     hist = items[:t]
#                     pad = max_len - len(hist)
#                     seq = [0]*pad + hist[-max_len:]
#                     mask = [0]*pad + [1]*min(len(hist), max_len)
#                     self.users.append(u)
#                     self.seqs.append(seq)
#                     self.masks.append(mask)
#                     self.targets.append(items[t])
#     def __len__(self):
#         return len(self.targets)
#     def __getitem__(self, idx):
#         return (
#             torch.tensor(self.users[idx], dtype=torch.long),
#             torch.tensor(self.seqs[idx],  dtype=torch.long),
#             torch.tensor(self.masks[idx], dtype=torch.long),
#             torch.tensor(self.targets[idx],dtype=torch.long),
#         )
#
# train_ds = InteractionDataset(train_file, max_len)
# train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
#
# def load_hist(path):
#     hist = {}
#     with open(path) as f:
#         for line in f:
#             u_str, items_str = line.strip().split(':')
#             u = int(u_str) - 1
#             hist[u] = [int(i)-1 for i in items_str.split()]
#     return hist
#
# train_hist = load_hist(train_file)
# test_hist  = load_hist(test_file)
#
# def get_counts(ds, hist_map):
#     users = set(ds.users) | set(hist_map.keys())
#     items = set(ds.targets)
#     for seq in ds.seqs:
#         items.update(x for x in seq if x != 0)
#     for v in hist_map.values():
#         items.update(v)
#     return max(users)+1, max(items)+1
#
# num_users, num_items = get_counts(train_ds, test_hist)
# print(f"Num users: {num_users}, Num items: {num_items}")
#
# # ---------- Shared Embedding Layers ----------
# user_emb_layer = nn.Embedding(num_users, embed_dim).to(device)
# item_emb_layer = nn.Embedding(num_items, embed_dim, padding_idx=0).to(device)
# pos_emb_layer  = nn.Embedding(max_len, embed_dim).to(device)
#
# # ---------- Offline LightGCN Precompute ----------
# def build_and_save_lgcn():
#     u_emb = user_emb_layer.weight.data.clone().cpu()
#     i_emb = item_emb_layer.weight.data.clone().cpu()
#     u_nodes, i_nodes = [], []
#     for u, seq in zip(train_ds.users, train_ds.seqs):
#         for itm in seq:
#             if itm != 0:
#                 u_nodes.append(u); i_nodes.append(itm)
#     vals = torch.ones(len(u_nodes), dtype=torch.float32)
#     adj_u2i = torch.sparse_coo_tensor(
#         torch.LongTensor([u_nodes, i_nodes]), vals, (num_users, num_items)
#     ).coalesce()
#     deg_u = torch.sparse.sum(adj_u2i, 1).to_dense().unsqueeze(1).clamp(min=1)
#     adj_i2u = torch.sparse_coo_tensor(
#         torch.LongTensor([i_nodes, u_nodes]), vals, (num_items, num_users)
#     ).coalesce()
#     deg_i = torch.sparse.sum(adj_i2u, 1).to_dense().unsqueeze(1).clamp(min=1)
#     for _ in range(lgcn_steps):
#         new_u = torch.sparse.mm(adj_u2i, i_emb) / deg_u
#         new_i = torch.sparse.mm(adj_i2u, new_u) / deg_i
#         u_emb, i_emb = new_u, new_i
#     torch.save({'u_emb': u_emb, 'i_emb': i_emb}, embed_pth)
#     print("Saved LightGCN embeddings.")
#
# def load_lgcn():
#     if not os.path.exists(embed_pth):
#         build_and_save_lgcn()
#     else:
#         tmp = torch.load(embed_pth, map_location='cpu')
#         if tmp['u_emb'].size(0) != num_users or tmp['i_emb'].size(0) != num_items:
#             build_and_save_lgcn()
#     data = torch.load(embed_pth, map_location=device)
#     return data['u_emb'].to(device), data['i_emb'].to(device)
#
# G_u, G_i = load_lgcn()
# print(f"Loaded G_u shape {G_u.shape}, G_i shape {G_i.shape}")
#
# # ---------- SeqGRU Model ----------
# class SeqGRU(nn.Module):
#     def __init__(self, item_emb, pos_emb, hid_dim):
#         super().__init__()
#         self.item_emb = item_emb
#         self.pos_emb  = pos_emb
#         self.gru      = nn.GRU(hid_dim, hid_dim, batch_first=True)
#     def forward(self, seq, mask):
#         b, L = seq.size()
#         pos_ids = torch.arange(L, device=seq.device).unsqueeze(0).expand(b, -1)
#         x = self.item_emb(seq) + self.pos_emb(pos_ids)
#         lengths = mask.sum(dim=1).cpu()
#         packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
#         _, h = self.gru(packed)
#         return h.squeeze(0)
#
# model = SeqGRU(item_emb_layer, pos_emb_layer, embed_dim).to(device)
# optimizer = torch.optim.Adam(
#     list(model.parameters()) +
#     list(item_emb_layer.parameters()) +
#     list(pos_emb_layer.parameters()),
#     lr=learning_rate
# )
#
# # ---------- Loss Functions ----------
# def align_loss(a, b):
#     a_n = F.normalize(a, p=2, dim=-1)
#     b_n = F.normalize(b, p=2, dim=-1)
#     return ((a_n - b_n).pow(2)).mean()
#
# def uni_loss(z, eps=1e-8):
#     z_n = F.normalize(z, p=2, dim=-1)
#     sq = torch.pdist(z_n, 2).pow(2)
#     m = torch.exp(-2 * sq).mean().clamp(min=eps)
#     return torch.log(m)
#
# # ---------- Training & Evaluation ----------
# best_recall20, best_ndcg20 = 0.0, 0.0
#
# for ep in range(1, num_epochs+1):
#     model.train()
#     total_loss = 0.0
#     print(f"--- Epoch {ep} ---")
#     for batch_idx, (u_ids, seq, mask, tgt) in enumerate(train_loader):
#         u_ids, seq, mask, tgt = [x.to(device) for x in (u_ids, seq, mask, tgt)]
#         ue, pe    = G_u[u_ids], G_i[tgt]
#         seq_emb   = model(seq, mask)
#
#         # alignment & uniformity
#         LGA = align_loss(ue, pe)
#         LSA = align_loss(seq_emb, pe)
#         LGU = uni_loss(torch.cat([ue, pe], dim=0))
#         LSU = uni_loss(seq_emb)
#
#         # sequential CE loss
#         scores  = seq_emb @ item_emb_layer.weight.t()  # (B, num_items)
#         ce_loss = F.cross_entropy(scores, tgt)
#
#         loss = ce_loss + LGA + LSA + gamma * (LGU + LSU)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item()
#
#         if ep==1 and batch_idx==0:
#             print("  Sample seq tail:", seq[0,-10:].cpu().tolist(),
#                   " mask sum:", mask[0].sum().item())
#             print(f"  GT={tgt[0].item()}, CE={ce_loss.item():.4f}, "
#                   f"LGA={LGA.item():.4f}, LSA={LSA.item():.4f}")
#
#     # evaluation
#     model.eval()
#     hits20, sum_ndcg20, cnt = 0, 0.0, 0
#     with torch.no_grad():
#         for u, hist in test_hist.items():
#             seq_h = train_hist.get(u, [])[-max_len:]
#             pad   = [0] * (max_len - len(seq_h))
#             inp   = torch.tensor([pad+seq_h], device=device)
#             msk   = torch.tensor([[0]*len(pad)+[1]*len(seq_h)], device=device)
#             seq_e = model(inp, msk)
#             scores = seq_e @ item_emb_layer.weight.t()
#             for itm in train_hist.get(u, []):
#                 scores[0, itm] = -1e9
#
#             topk = scores.topk(K, dim=1)[1][0].cpu().tolist()
#             gt   = hist[-1]
#             if gt in topk:
#                 hits20 += 1
#             for idx, it in enumerate(topk):
#                 if it == gt:
#                     sum_ndcg20 += 1.0 / math.log2(idx+2)
#                     break
#             cnt += 1
#
#     recall20 = hits20/cnt
#     ndcg20   = sum_ndcg20/cnt
#     print(f"Epoch {ep}: Loss={total_loss/len(train_loader):.4f}, "
#           f"Recall@{K}={recall20:.4f}, NDCG@{K}={ndcg20:.4f}")
#
#     best_recall20 = max(best_recall20, recall20)
#     best_ndcg20   = max(best_ndcg20, ndcg20)
#
# print(f"Done. Best Recall@{K}={best_recall20:.4f}, Best NDCG@{K}={best_ndcg20:.4f}")
#
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

# ------------- Configurations -------------
train_file    = '../dataset/amazon-kindle/train_1.txt'
test_file     = '../dataset/amazon-kindle/test_1.txt'
embed_pth     = './results/lgnn_emb.pth'
output_dir    = './results'
os.makedirs(output_dir, exist_ok=True)

device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model hyperparameters
embed_dim     = 64
kl_weight     = 0.1      # KL对齐权重（beta）
lgcn_steps    = 2
max_len       = 150
batch_size    = 64
learning_rate = 1e-3
num_epochs    = 50
K             = 20

# ---------- Data Preparation ----------
class InteractionDataset(Dataset):
    def __init__(self, path, max_len):
        self.users, self.seqs, self.masks, self.targets = [], [], [], []
        self.max_len = max_len
        with open(path) as f:
            for line in f:
                u_str, items_str = line.strip().split(':')
                u = int(u_str) - 1
                items = [int(i)-1 for i in items_str.split()]
                for t in range(1, len(items)):
                    hist = items[:t]
                    pad = max_len - len(hist)
                    seq = [0]*pad + hist[-max_len:]
                    mask = [0]*pad + [1]*min(len(hist), max_len)
                    self.users.append(u)
                    self.seqs.append(seq)
                    self.masks.append(mask)
                    self.targets.append(items[t])
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        return (
            torch.tensor(self.users[idx], dtype=torch.long),
            torch.tensor(self.seqs[idx],  dtype=torch.long),
            torch.tensor(self.masks[idx], dtype=torch.long),
            torch.tensor(self.targets[idx],dtype=torch.long),
        )

train_ds = InteractionDataset(train_file, max_len)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

def load_hist(path):
    hist = {}
    with open(path) as f:
        for line in f:
            u_str, items_str = line.strip().split(':')
            u = int(u_str) - 1
            hist[u] = [int(i)-1 for i in items_str.split()]
    return hist

train_hist = load_hist(train_file)
test_hist  = load_hist(test_file)

def get_counts(ds, hist_map):
    users = set(ds.users) | set(hist_map.keys())
    items = set(ds.targets)
    for seq in ds.seqs:
        items.update(x for x in seq if x != 0)
    for v in hist_map.values():
        items.update(v)
    return max(users)+1, max(items)+1

num_users, num_items = get_counts(train_ds, test_hist)
print(f"Num users: {num_users}, Num items: {num_items}")

# ---------- Shared Embedding Layers ----------
user_emb_layer = nn.Embedding(num_users, embed_dim).to(device)
item_emb_layer = nn.Embedding(num_items, embed_dim, padding_idx=0).to(device)
pos_emb_layer  = nn.Embedding(max_len, embed_dim).to(device)
proj_layer     = nn.Linear(embed_dim, embed_dim).to(device)   # 投影层

# ---------- Offline LightGCN Precompute ----------
def build_and_save_lgcn():
    u_emb = user_emb_layer.weight.data.clone().cpu()
    i_emb = item_emb_layer.weight.data.clone().cpu()
    u_nodes, i_nodes = [], []
    for u, seq in zip(train_ds.users, train_ds.seqs):
        for itm in seq:
            if itm != 0:
                u_nodes.append(u); i_nodes.append(itm)
    vals = torch.ones(len(u_nodes), dtype=torch.float32)
    adj_u2i = torch.sparse_coo_tensor(
        torch.LongTensor([u_nodes, i_nodes]), vals, (num_users, num_items)
    ).coalesce()
    deg_u = torch.sparse.sum(adj_u2i, 1).to_dense().unsqueeze(1).clamp(min=1)
    adj_i2u = torch.sparse_coo_tensor(
        torch.LongTensor([i_nodes, u_nodes]), vals, (num_items, num_users)
    ).coalesce()
    deg_i = torch.sparse.sum(adj_i2u, 1).to_dense().unsqueeze(1).clamp(min=1)
    for _ in range(lgcn_steps):
        new_u = torch.sparse.mm(adj_u2i, i_emb) / deg_u
        new_i = torch.sparse.mm(adj_i2u, new_u) / deg_i
        u_emb, i_emb = new_u, new_i
    torch.save({'u_emb': u_emb, 'i_emb': i_emb}, embed_pth)
    print("Saved LightGCN embeddings.")

def load_lgcn():
    if not os.path.exists(embed_pth):
        build_and_save_lgcn()
    else:
        tmp = torch.load(embed_pth, map_location='cpu')
        if tmp['u_emb'].size(0) != num_users or tmp['i_emb'].size(0) != num_items:
            build_and_save_lgcn()
    data = torch.load(embed_pth, map_location=device)
    return data['u_emb'].to(device), data['i_emb'].to(device)

G_u, G_i = load_lgcn()
print(f"Loaded G_u shape {G_u.shape}, G_i shape {G_i.shape}")

# ---------- SeqGRU Model ----------
class SeqGRU(nn.Module):
    def __init__(self, item_emb, pos_emb, hid_dim):
        super().__init__()
        self.item_emb = item_emb
        self.pos_emb  = pos_emb
        self.gru      = nn.GRU(hid_dim, hid_dim, batch_first=True)
    def forward(self, seq, mask):
        b, L = seq.size()
        pos_ids = torch.arange(L, device=seq.device).unsqueeze(0).expand(b, -1)
        x = self.item_emb(seq) + self.pos_emb(pos_ids)
        lengths = mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h.squeeze(0)

model = SeqGRU(item_emb_layer, pos_emb_layer, embed_dim).to(device)
optimizer = torch.optim.Adam(
    list(model.parameters()) +
    list(item_emb_layer.parameters()) +
    list(pos_emb_layer.parameters()) +
    list(proj_layer.parameters()),
    lr=learning_rate
)

# ---------- Loss Functions ----------
def kl_div_loss(graph_emb, seq_emb):
    # KL(softmax(graph_emb) || softmax(proj(seq_emb)))
    q = F.softmax(graph_emb, dim=-1)
    p = F.softmax(proj_layer(seq_emb), dim=-1)
    kl = F.kl_div(q.log(), p, reduction='batchmean')  # or use p.log(), q for reverse KL
    return kl

# ---------- Training & Evaluation ----------
best_recall20, best_ndcg20 = 0.0, 0.0

for ep in range(1, num_epochs+1):
    model.train()
    total_loss = 0.0
    print(f"--- Epoch {ep} ---")
    for batch_idx, (u_ids, seq, mask, tgt) in enumerate(train_loader):
        u_ids, seq, mask, tgt = [x.to(device) for x in (u_ids, seq, mask, tgt)]
        ue, pe    = G_u[u_ids], G_i[tgt]
        seq_emb   = model(seq, mask)

        # sequential CE loss
        scores  = seq_emb @ item_emb_layer.weight.t()
        ce_loss = F.cross_entropy(scores, tgt)

        # KL知识迁移损失
        kl_loss = kl_div_loss(pe, seq_emb)

        loss = ce_loss + kl_weight * kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if ep==1 and batch_idx==0:
            print("  Sample seq tail:", seq[0,-10:].cpu().tolist(),
                  " mask sum:", mask[0].sum().item())
            print(f"  GT={tgt[0].item()}, CE={ce_loss.item():.4f}, "
                  f"KL={kl_loss.item():.4f}")

    # evaluation
    model.eval()
    hits20, sum_ndcg20, cnt = 0, 0.0, 0
    with torch.no_grad():
        for u, hist in test_hist.items():
            seq_h = train_hist.get(u, [])[-max_len:]
            pad   = [0] * (max_len - len(seq_h))
            inp   = torch.tensor([pad+seq_h], device=device)
            msk   = torch.tensor([[0]*len(pad)+[1]*len(seq_h)], device=device)
            seq_e = model(inp, msk)
            scores = seq_e @ item_emb_layer.weight.t()
            for itm in train_hist.get(u, []):
                scores[0, itm] = -1e9
            topk = scores.topk(K, dim=1)[1][0].cpu().tolist()
            gt   = hist[-1]
            if gt in topk:
                hits20 += 1
            for idx, it in enumerate(topk):
                if it == gt:
                    sum_ndcg20 += 1.0 / math.log2(idx+2)
                    break
            cnt += 1

    recall20 = hits20/cnt
    ndcg20   = sum_ndcg20/cnt
    print(f"Epoch {ep}: Loss={total_loss/len(train_loader):.4f}, "
          f"Recall@{K}={recall20:.4f}, NDCG@{K}={ndcg20:.4f}")

    best_recall20 = max(best_recall20, recall20)
    best_ndcg20   = max(best_ndcg20, ndcg20)

print(f"Done. Best Recall@{K}={best_recall20:.4f}, Best NDCG@{K}={best_ndcg20:.4f}")