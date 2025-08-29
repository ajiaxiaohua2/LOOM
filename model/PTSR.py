# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# from random import shuffle, sample
#
# from base.seq_recommender import SequentialRecommender
# from util.loss_torch import l2_reg_loss
# # import faiss
#
# def next_batch_sequence_for_test(data, batch_size, max_len=50):
#     """
#     Generate batches for evaluation:
#       seq:     [B, max_len]  输入序列（padding=0）
#       pos:     [B, max_len]  位置索引 1…L（padding=0）
#       seq_len: [B]           每条序列真实长度 L
#     """
#     all_seqs = [hist for _, hist in data.original_seq]
#     N = len(all_seqs)
#     for start in range(0, N, batch_size):
#         batch = all_seqs[start : start + batch_size]
#         B = len(batch)
#         seq     = np.zeros((B, max_len), dtype=int)
#         pos     = np.zeros((B, max_len), dtype=int)
#         seq_len = np.zeros(B, dtype=int)
#         for i, hist in enumerate(batch):
#             L = min(len(hist) - 1, max_len)
#             seq[i, :L]     = hist[-L-1:-1]
#             pos[i, :L]     = np.arange(1, L+1)
#             seq_len[i]     = L
#         yield seq, pos, seq_len
#
#
# def next_batch_sequence(data, batch_size, max_len=50):
#     """
#     Generate batches: sequences, positive targets, negative samples, and lengths.
#     """
#     training_data = [item[1] for item in data.original_seq]
#     shuffle(training_data)
#     ptr, N = 0, len(training_data)
#     item_list = list(range(1, data.item_num + 1))
#     while ptr < N:
#         end = min(ptr + batch_size, N)
#         B = end - ptr
#         seq = np.zeros((B, max_len), dtype=int)
#         y   = np.zeros((B, max_len), dtype=int)
#         neg = np.zeros((B, max_len), dtype=int)
#         seq_len = np.zeros(B, dtype=int)
#         for i in range(B):
#             hist = training_data[ptr + i]
#             L = min(len(hist) - 1, max_len)
#             seq[i, :L] = hist[-L-1:-1]
#             y[i, :L]   = hist[-L:]
#             negs = sample(item_list, L)
#             while set(negs) & set(hist[-L-1:-1]):
#                 negs = sample(item_list, L)
#             neg[i, :L] = negs
#             seq_len[i] = L
#         ptr = end
#         yield seq, y, neg, seq_len
#
# class PTSR(SequentialRecommender):
#     """
#     Pattern-wise Transparent Sequential Recommendation
#     with BPR training and CPU-only inference.
#     """
#     def __init__(self, conf, training_set, test_set):
#         super().__init__(conf, training_set, test_set)
#         args = self.config['PTSR']
#         self.topk = int(args.get('topk', 5000))
#         # Hyperparameters
#         self.emb_dim     = self.emb_size
#         self.max_len     = int(args.get('max_len', 50))
#         levels_arg       = args.get('levels', [1, 2, 3])
#         self.levels      = levels_arg if isinstance(levels_arg, list) else list(map(int, levels_arg.split(',')))
#         self.lambda_bias = float(args.get('lambda_bias', 0.4))
#         self.gamma       = float(args.get('gamma', 2.0))
#
#         # Probabilistic embeddings
#         N = self.data.item_num + 1
#         d = self.emb_dim
#         self.raw_alpha = nn.Parameter(torch.randn(N, d))
#         self.raw_beta  = nn.Parameter(torch.randn(N, d))
#         self.softplus  = nn.Softplus()
#         with torch.no_grad():
#             alpha_np = self._alpha().cpu().numpy()
#             beta_np = self._beta().cpu().numpy()
#         emb_repr = alpha_np / (alpha_np + beta_np + 1e-8)
#         # self.index = faiss.IndexFlatL2(self.emb_dim)
#         self.index.add(emb_repr.astype('float32'))
#
#         # Conjunction MLP
#         self.w_mlp = nn.Linear(2 * d, d)
#         # Sequence-aware bias MLPs
#         self.bias_mlps = nn.ModuleDict({
#             f"lvl{l}": nn.Sequential(
#                 nn.Linear(self.max_len, self.max_len // 2),
#                 nn.ReLU(),
#                 nn.Linear(self.max_len // 2, self.max_len - l + 1)
#             ) for l in self.levels
#         })
#
#         if hasattr(torch, "compile"):
#             self.predict = torch.compile(self.predict, backend="inductor")
#
#     def _alpha(self):
#         return self.softplus(self.raw_alpha)
#
#     def _beta(self):
#         return self.softplus(self.raw_beta)
#
#     def train(self):
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         # 1) 把模型搬到设备
#         self.w_mlp = self.w_mlp.to(device)
#         for mlp in self.bias_mlps.values():
#             mlp.to(device)
#         self.raw_alpha = nn.Parameter(self.raw_alpha.detach().to(device), requires_grad=True)
#         self.raw_beta = nn.Parameter(self.raw_beta.detach().to(device), requires_grad=True)
#
#         # 2) 优化器
#         params = [self.raw_alpha, self.raw_beta] + list(self.w_mlp.parameters())
#         for mlp in self.bias_mlps.values():
#             params += list(mlp.parameters())
#         optimizer = torch.optim.Adam(params, lr=self.lRate)
#
#         # 3) 训练循环
#         for epoch in range(self.maxEpoch):
#             print(f"Epoch {epoch + 1}/{self.maxEpoch}")
#             for batch_idx, (seq_np, y_np, neg_np, seq_len) in enumerate(
#                     next_batch_sequence(self.data, self.batch_size, self.max_len), 1
#             ):
#                 # --- 准备张量 ---
#                 seq = torch.LongTensor(seq_np).to(device)
#                 tgt = torch.LongTensor(y_np).to(device)
#                 neg = torch.LongTensor(neg_np).to(device)
#                 sl = torch.LongTensor(seq_len).to(device)
#                 B = seq.size(0)
#
#                 # --- 模式提取（不变） ---
#                 alpha = self._alpha()
#                 beta = self._beta()
#                 pat_alpha, pat_beta = [], []
#                 for l in self.levels:
#                     for k in range(self.max_len - l + 1):
#                         idx = seq[:, k:k + l]
#                         a = alpha[idx];
#                         b = beta[idx]
#                         cat = torch.cat([a, b], dim=-1)
#                         w = F.softmax(self.w_mlp(cat), dim=1)
#                         pat_alpha.append((w * a).sum(dim=1))
#                         pat_beta.append((w * b).sum(dim=1))
#                 pat_alpha = torch.stack(pat_alpha, dim=1)
#                 pat_beta = torch.stack(pat_beta, dim=1)
#
#                 # --- 取最后一步正负样本 & 计算 KL ---
#                 tgt_idx = tgt[torch.arange(B), sl - 1]
#                 neg_idx = neg[torch.arange(B), sl - 1]
#                 tgt_a = alpha[tgt_idx];
#                 tgt_b = beta[tgt_idx]
#                 neg_a = alpha[neg_idx];
#                 neg_b = beta[neg_idx]
#                 kl_pos = self._kl_dist(pat_alpha, pat_beta, tgt_a, tgt_b)  # [B, P]
#                 kl_neg = self._kl_dist(pat_alpha, pat_beta, neg_a, neg_b)
#
#                 # --- 计算 score ---
#                 w_pos = F.softmax(-kl_pos, dim=1)
#                 w_neg = F.softmax(-kl_neg, dim=1)
#                 seq_e = (alpha[seq] / (alpha[seq] + beta[seq] + 1e-8)).mean(-1)
#                 bias = torch.cat([
#                     F.softmax(self.bias_mlps[f"lvl{l}"](seq_e), dim=1)
#                     for l in self.levels
#                 ], dim=1)
#                 score_pos = ((w_pos + self.lambda_bias * bias) * (self.gamma - kl_pos)).sum(dim=1)
#                 score_neg = ((w_neg + self.lambda_bias * bias) * (self.gamma - kl_neg)).sum(dim=1)
#
#                 # --- margin‐hinge loss（确保是标量） ---
#                 hinge = F.relu(score_neg - score_pos + self.gamma)  # [B]
#                 loss = hinge.mean()  # ← scalar
#
#                 # --- L2 正则（手动确保标量） ---
#                 l2 = (self.raw_alpha.pow(2).sum() + self.raw_beta.pow(2).sum())
#                 loss = loss + float(self.config['reg.lambda']) * l2
#
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#
#                 if batch_idx % 50 == 0:
#                     print(f"  Batch {batch_idx} Loss: {loss.item():.4f}")
#
#             # 4) 每个 epoch 末尾评估
#             self.fast_evaluation(epoch)
#
#     # 在 PTSR 类中，替换原有 predict 方法
#     def predict(self, seq, pos, seq_len):
#         """
#         KL‐based scoring with autocast + torch.compile fusion.
#         输入：seq, pos, seq_len 来自 next_batch_sequence_for_test。
#         """
#
#         with torch.no_grad(), torch.cuda.amp.autocast():
#             device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
#             # 1) 嵌入 & 序列搬到设备
#             alpha = self._alpha().to(device)  # [N, d]
#             beta = self._beta().to(device)  # [N, d]
#             seq_t = torch.LongTensor(seq).to(device)  # [B, max_len]
#             sl = torch.LongTensor(seq_len).to(device)
#             B = seq_t.size(0)
#
#             # 2) 向量化多级滑窗模式提取
#             patterns_alpha = []
#             patterns_beta = []
#             for l in self.levels:
#                 windows = seq_t.unfold(1, l, 1)  # [B, cnt, l]
#                 a = alpha[windows]  # [B, cnt, l, d]
#                 b = beta[windows]
#                 cat = torch.cat([a, b], dim=-1)  # [B, cnt, l, 2d]
#                 w = F.softmax(self.w_mlp(cat), dim=2)  # [B, cnt, l, d]
#                 patterns_alpha.append((w * a).sum(dim=2))  # [B, cnt, d]
#                 patterns_beta.append((w * b).sum(dim=2))
#             pat_alpha = torch.cat(patterns_alpha, dim=1)  # [B, P, d]
#             pat_beta = torch.cat(patterns_beta, dim=1)  # [B, P, d]
#
#             # 3) 序列感知偏置
#             seq_e = (alpha[seq_t] / (alpha[seq_t] + beta[seq_t] + 1e-8)).mean(dim=-1)  # [B]
#             bias = torch.cat([
#                 F.softmax(self.bias_mlps[f"lvl{l}"](seq_e), dim=1)
#                 for l in self.levels
#             ], dim=1)  # [B, P]
#
#             # 4) 分块计算 KL 并聚合打分
#             N = alpha.size(0)
#             scores = torch.zeros(B, N, device=device)
#             chunk = 512
#             pa = pat_alpha.unsqueeze(2)  # [B, P, 1, d]
#             pb = pat_beta.unsqueeze(2)
#
#             for start in range(0, N, chunk):
#                 end = min(N, start + chunk)
#                 aa = alpha[start:end].view(1, 1, end - start, -1)  # [1,1,chunk,d]
#                 bb = beta[start:end].view(1, 1, end - start, -1)
#                 kl = self._kl_tensor(pa, pb, aa, bb)  # [B, P, chunk]
#                 w = F.softmax(-kl, dim=1)  # [B, P, chunk]
#                 agg = (w + self.lambda_bias * bias.unsqueeze(-1)) * (self.gamma - kl)
#                 scr = agg.sum(dim=1)  # [B, chunk]
#                 scores[:, start:end] = -scr
#
#             return scores.cpu().numpy()
#
#     def _kl_dist(self, pa, pb, ta, tb):
#         eps = 1e-8
#         term1 = pa * (torch.log(pb + eps) - torch.log(tb.unsqueeze(1) + eps))
#         term2 = torch.lgamma(pb) - torch.lgamma(tb.unsqueeze(1))
#         term3 = (pb - pa) * torch.digamma(pb)
#         term4 = pa * (pb - tb.unsqueeze(1)) / (tb.unsqueeze(1) + eps)
#         return (term1 + term2 + term3 + term4).sum(dim=-1)
#
#     def _kl_tensor(self, pa, pb, ta, tb):
#         eps = 1e-8
#         # Compute KL in a memory-efficient way
#         log_ratio = torch.log(pb + eps) - torch.log(tb + eps)
#         term1     = (pa * log_ratio).sum(dim=-1)
#         term2     = (torch.lgamma(pb) - torch.lgamma(tb)).sum(dim=-1)
#         term3     = ((pb - pa) * torch.digamma(pb)).sum(dim=-1)
#         term4     = (pa * (pb - tb) / (tb + eps)).sum(dim=-1)
#         return term1 + term2 + term3 + term4
