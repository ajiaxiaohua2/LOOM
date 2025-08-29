# # # import torch
# # # import torch.nn as nn
# # # import torch.nn.functional as F
# # # import numpy as np
# # # import math
# # # from torch.utils.data import Dataset, DataLoader
# # # import torch.cuda.amp as amp
# # # from base.seq_recommender import SequentialRecommender
# # # from util.structure import PointWiseFeedForward
# # #
# # # class RecContrastiveDataset(Dataset):
# # #     def __init__(self, data, max_len, noise_size, gamma):
# # #         self.data = data
# # #         self.max_len = max_len
# # #         self.noise_size = noise_size
# # #         self.gamma = gamma
# # #         # Precompute item frequency distribution on CPU then move to GPU
# # #         freq = np.zeros(data.item_num + 1, dtype=np.float32)
# # #         for _, hist in data.original_seq:
# # #             for i in hist:
# # #                 freq[i] += 1
# # #         freq /= freq.sum() if freq.sum() > 0 else 1
# # #         self.freq = torch.tensor(freq, device='cuda')
# # #
# # #     def __len__(self):
# # #         return len(self.data.original_seq)
# # #
# # #     def __getitem__(self, idx):
# # #         u, hist = self.data.original_seq[idx]
# # #         L = min(len(hist) - 1, self.max_len)
# # #         seq = np.zeros(self.max_len, dtype=np.int64)
# # #         pos = np.zeros(self.max_len, dtype=np.int64)
# # #         seq[:L] = hist[-L-1:-1]
# # #         pos[:L] = np.arange(1, L + 1, dtype=np.int64)
# # #         # soft labels
# # #         soft = np.zeros(self.data.item_num + 1, dtype=np.float32)
# # #         full_seq = self.data.training_data[u]
# # #         t = len(hist) - 1
# # #         future = full_seq[t:t+3]
# # #         if future:
# # #             weights = [self.gamma**j for j in range(len(future))]
# # #             s = sum(weights)
# # #             for j, it in enumerate(future):
# # #                 soft[self.data.item[it]] = weights[j] / s
# # #         # noise negatives sampled on GPU
# # #         noise = torch.multinomial(self.freq, self.noise_size, replacement=True)
# # #         return {
# # #             'seq': torch.from_numpy(seq),
# # #             'pos': torch.from_numpy(pos),
# # #             'seq_len': L,
# # #             'soft': torch.from_numpy(soft),
# # #             'noise_neg': noise
# # #         }
# # #
# # # class FENRecModel(nn.Module):
# # #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads,
# # #                  hidden_dropout_prob, initializer_range, attention_dropout_prob):
# # #         super().__init__()
# # #         self.item_emb = nn.Embedding(data.item_num + 1, emb_size, padding_idx=0)
# # #         self.pos_emb  = nn.Embedding(max_len + 1, emb_size, padding_idx=0)
# # #         self.emb_ln   = nn.LayerNorm(emb_size, eps=1e-8)
# # #         self.emb_drop = nn.Dropout(hidden_dropout_prob)
# # #         self.layers   = nn.ModuleList()
# # #         for _ in range(n_blocks):
# # #             layer = nn.Module()
# # #             layer.ln1       = nn.LayerNorm(emb_size, eps=1e-8)
# # #             layer.attn      = nn.MultiheadAttention(emb_size, n_heads,
# # #                                                     dropout=attention_dropout_prob)
# # #             layer.attn_drop = nn.Dropout(attention_dropout_prob)
# # #             layer.ln2       = nn.LayerNorm(emb_size, eps=1e-8)
# # #             layer.ffn       = PointWiseFeedForward(emb_size, hidden_dropout_prob)
# # #             layer.ffn_drop  = nn.Dropout(hidden_dropout_prob)
# # #             self.layers.append(layer)
# # #         self.final_ln = nn.LayerNorm(emb_size, eps=1e-8)
# # #         # cache causal mask up to max_len
# # #         mask = torch.triu(torch.ones((max_len, max_len), dtype=torch.bool), diagonal=1)
# # #         self.register_buffer('subsequent_mask', mask)
# # #
# # #     def forward(self, seq, pos):
# # #         x = self.item_emb(seq) + self.pos_emb(pos)
# # #         x = self.emb_ln(x)
# # #         x = self.emb_drop(x)
# # #         mask = (seq == 0)  # [B, L]
# # #         x = x * (~mask.unsqueeze(-1))
# # #         B, L, H = x.size()
# # #         h = x
# # #         for layer in self.layers:
# # #             # self-attention
# # #             q = layer.ln1(h).transpose(0, 1)  # [L, B, H]
# # #             out, _ = layer.attn(
# # #                 q, q, q,
# # #                 attn_mask=self.subsequent_mask[:L, :L],
# # #                 key_padding_mask=mask
# # #             )
# # #             out = layer.attn_drop(out).transpose(0, 1)
# # #             h = h + out
# # #             # feed-forward
# # #             y = layer.ln2(h)
# # #             y = layer.ffn(y)
# # #             y = layer.ffn_drop(y)
# # #             h = h + y
# # #             # zero pad
# # #             h = h * (~mask.unsqueeze(-1))
# # #         return self.final_ln(h)
# # #
# # # class FENRec(SequentialRecommender):
# # #     def __init__(self, conf, train_set, test_set):
# # #         super().__init__(conf, train_set, test_set)
# # #         args = self.config['FENRec']
# # #         # hyperparameters
# # #         self.gamma         = args['gamma']
# # #         self.lam           = args['lambda']
# # #         self.mu            = args['mu']
# # #         self.m             = args['m']
# # #         self.tau1          = args['tau1']
# # #         self.tau2          = args['tau2']
# # #         self.alpha         = args['alpha']
# # #         self.noise_size    = args.get('noise_size', 100)
# # #         self.hard_size     = args.get('hard_size', 100)
# # #         self.warmup_steps  = args.get('warmup_steps', 1000)
# # #         steps_per_epoch    = math.ceil(len(train_set.original_seq) / self.batch_size)
# # #         self.total_steps   = self.maxEpoch * steps_per_epoch
# # #         self.weight_decay  = args.get('weight_decay', 0.0)
# # #
# # #         # model
# # #         self.model = FENRecModel(
# # #             train_set,
# # #             self.emb_size,
# # #             self.max_len,
# # #             args['n_blocks'],
# # #             args['n_heads'],
# # #             args['hidden_dropout_prob'],
# # #             args['initializer_range'],
# # #             args['attention_probs_dropout_prob']
# # #         ).cuda()
# # #
# # #         # dataset & loader
# # #         dataset = RecContrastiveDataset(
# # #             train_set, self.max_len, self.noise_size, self.gamma
# # #         )
# # #         self.loader = DataLoader(
# # #             dataset,
# # #             batch_size=self.batch_size,
# # #             shuffle=True,
# # #             num_workers=4,
# # #             pin_memory=True
# # #         )
# # #
# # #     def train(self):
# # #         model     = self.model
# # #         optimizer = torch.optim.AdamW(
# # #             model.parameters(), lr=self.lRate, weight_decay=self.weight_decay
# # #         )
# # #         scaler = amp.GradScaler()
# # #         step   = 0
# # #
# # #         for epoch in range(self.maxEpoch):
# # #             model.train()
# # #             for batch in self.loader:
# # #                 seq       = batch['seq'].cuda(non_blocking=True)
# # #                 pos       = batch['pos'].cuda(non_blocking=True)
# # #                 seq_len   = batch['seq_len']  # scalar L per sample
# # #                 soft      = batch['soft'].cuda(non_blocking=True)
# # #                 noise_neg = batch['noise_neg'].cuda(non_blocking=True)
# # #
# # #                 with amp.autocast():
# # #                     h      = model(seq, pos)
# # #                     idx    = torch.arange(h.size(0), device=h.device)
# # #                     h_last = h[idx, seq_len - 1]
# # #
# # #                     # hard negatives
# # #                     noise_emb = model.item_emb(noise_neg)  # [B, Nn, H]
# # #                     sim       = F.cosine_similarity(
# # #                         h_last.unsqueeze(1), noise_emb, dim=-1
# # #                     )  # [B, Nn]
# # #                     _, topk  = sim.topk(self.hard_size, dim=1, largest=True)
# # #                     hard_neg = noise_neg.gather(1, topk)
# # #
# # #                     # logits
# # #                     pos_logits   = h_last @ model.item_emb.weight.T
# # #                     noise_logits = (
# # #                         h_last.unsqueeze(1) @ noise_emb.transpose(1, 2)
# # #                     ).squeeze(1) / self.tau1
# # #                     hard_emb     = model.item_emb(hard_neg)
# # #                     hard_logits  = (
# # #                         h_last.unsqueeze(1) @ hard_emb.transpose(1, 2)
# # #                     ).squeeze(1) / self.tau1
# # #
# # #                     # losses
# # #                     loss_rec = self._rec_loss(pos_logits, soft)
# # #                     loss_cl  = self._contrastive_loss(
# # #                         pos_logits, noise_logits, hard_logits,
# # #                         mix_ratio=step >= self.warmup_steps
# # #                     )
# # #                     loss     = loss_rec + self.alpha * loss_cl
# # #
# # #                 scaler.scale(loss).backward()
# # #                 scaler.step(optimizer)
# # #                 scaler.update()
# # #                 step += 1
# # #
# # #                 if step % 50 == 0:
# # #                     print(f"Epoch {epoch+1}/{self.maxEpoch} "
# # #                           f"Step {step}/{self.total_steps}  "
# # #                           f"loss_rec={loss_rec.item():.4f}  "
# # #                           f"loss_cl={loss_cl.item():.4f}  "
# # #                           f"total_loss={loss.item():.4f}")
# # #
# # #             model.eval()
# # #             print(f"\n>>> Epoch {epoch+1} finished. Evaluating...")
# # #             self.fast_evaluation(epoch)
# # #
# # #     def _contrastive_loss(self, pos_logits, noise_logits, hard_logits, mix_ratio):
# # #         B = pos_logits.size(0)
# # #         logits_list = [pos_logits, noise_logits]
# # #         weights    = [1.0] * pos_logits.size(1) + [self.mu] * noise_logits.size(1)
# # #         if mix_ratio:
# # #             logits_list.append(hard_logits)
# # #             weights += [self.lam] * hard_logits.size(1)
# # #         logits        = torch.cat(logits_list, dim=1) / self.tau2
# # #         labels        = torch.zeros(B, dtype=torch.long, device=logits.device)
# # #         weight_tensor = torch.tensor(weights, device=logits.device, dtype=torch.float)
# # #         loss_fn       = nn.CrossEntropyLoss(weight=weight_tensor)
# # #         return loss_fn(logits, labels)
# # #
# # #     def _rec_loss(self, logits, soft_labels):
# # #         logp = F.log_softmax(logits, dim=-1)
# # #         return -(soft_labels * logp).sum(dim=1).mean()
# # #
# # #     def predict(self, seq, pos, seq_len):
# # #         seq = torch.LongTensor(seq).to(next(self.model.parameters()).device)
# # #         pos = torch.LongTensor(pos).to(next(self.model.parameters()).device)
# # #         with torch.no_grad():
# # #             h    = self.model(seq, pos)
# # #             idx  = torch.arange(h.size(0), device=h.device)
# # #             last = h[idx, seq_len - 1]
# # #             return (last @ self.model.item_emb.weight.T).cpu().numpy()
# # #
# # # # #
# # # # # # # # # fenrec_with_graphadapter.py
# # # # # # # #
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# # from random import shuffle
# #
# # from base.seq_recommender import SequentialRecommender
# # from util.loss_torch import l2_reg_loss
# # from util.structure import PointWiseFeedForward
# # from model.sequential.GraphAdapter import GraphAdapter
# #
# #
# # def negSamp(temLabel, sampSize, user, items, item_num, item_freq_list):
# #     pool = np.arange(item_num)
# #     pw = item_freq_list
# #     neg = np.random.choice(pool, sampSize, replace=True, p=pw)
# #     bad = np.isin(neg, items)
# #     while bad.any():
# #         neg[bad] = np.random.choice(pool, bad.sum(), replace=True, p=pw)
# #         bad = np.isin(neg, items)
# #     return neg
# #
# #
# # def next_batch_sequence(data, batch_size, max_len=50):
# #     training_data = data.original_seq
# #     shuffle(training_data)
# #     ptr, N = 0, len(training_data)
# #     while ptr < N:
# #         end = min(ptr + batch_size, N)
# #         B = end - ptr
# #         users, seq, pos, seq_len = [], np.zeros((B, max_len), int), np.zeros((B, max_len), int), []
# #         for i in range(B):
# #             u, hist = training_data[ptr + i]
# #             users.append(u)
# #             L = min(len(hist) - 1, max_len)
# #             seq[i, :L] = hist[-L-1:-1]
# #             pos[i, :L] = np.arange(1, L+1)
# #             seq_len.append(L)
# #         ptr = end
# #         yield users, seq, pos, np.array(seq_len, int)
# #
# #
# # def next_batch_sequence_for_test(data, batch_size, max_len=50):
# #     sequences = data.original_seq
# #     ptr, N = 0, len(sequences)
# #     while ptr < N:
# #         end = min(ptr + batch_size, N)
# #         B = end - ptr
# #         users, seq, pos, seq_len = [], np.zeros((B, max_len), int), np.zeros((B, max_len), int), []
# #         for i in range(B):
# #             u, hist = sequences[ptr + i]
# #             users.append(u)
# #             L = min(len(hist), max_len)
# #             seq[i, :L] = hist[-L:]
# #             pos[i, :L] = np.arange(1, L+1)
# #             seq_len.append(L)
# #         ptr = end
# #         yield users, seq, pos, np.array(seq_len, int)
# #
# #
# # class FENRecModel(nn.Module):
# #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
# #         super().__init__()
# #         self.data, self.emb_size = data, emb_size
# #         self.block_num, self.head_num = n_blocks, n_heads
# #         self.drop_rate, self.max_len = drop_rate, max_len
# #         self._init_model()
# #
# #     def _init_model(self):
# #         init = nn.init.xavier_uniform_
# #         self.item_emb = nn.Parameter(init(torch.empty(self.data.item_num+1, self.emb_size)))
# #         self.pos_emb = nn.Parameter(init(torch.empty(self.max_len+1, self.emb_size)))
# #         self.attn_ln, self.attn = nn.ModuleList(), nn.ModuleList()
# #         self.ffn_ln, self.ffn = nn.ModuleList(), nn.ModuleList()
# #         self.dropout = nn.Dropout(self.drop_rate)
# #         self.final_ln = nn.LayerNorm(self.emb_size, eps=1e-8)
# #         for _ in range(self.block_num):
# #             self.attn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.attn.append(nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate))
# #             self.ffn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.ffn.append(PointWiseFeedForward(self.emb_size, self.drop_rate))
# #
# #     def forward(self, seq, pos):
# #         emb = self.item_emb[seq] * (self.emb_size**0.5) + self.pos_emb[pos]
# #         emb = self.dropout(emb)
# #         mask = (seq == 0)
# #         emb = emb.masked_fill(mask.unsqueeze(-1), 0.0)
# #         L = emb.size(1)
# #         attn_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=emb.device))
# #         x = emb
# #         for ln1, mha, ln2, ffn in zip(self.attn_ln, self.attn, self.ffn_ln, self.ffn):
# #             h = ln1(x.transpose(0,1))
# #             out, _ = mha(h, h, h, attn_mask=attn_mask, key_padding_mask=mask)
# #             x = (h + out).transpose(0,1)
# #             x = ln2(x)
# #             x = ffn(x)
# #             x = x.masked_fill(mask.unsqueeze(-1), 0.0)
# #         return self.final_ln(x)
# #
# #
# # class FENRec(SequentialRecommender):
# #     """
# #     FENRec: Future-aware with Enduring Negatives + GraphAdapter Enhancement
# #     Adaptive weighting for CL and KL via homoscedastic uncertainty
# #     """
# #     def __init__(self, conf, training_set, test_set):
# #         super().__init__(conf, training_set, test_set)
# #         args = self.config['FENRec']
# #         self.gamma = float(args['gamma']); self.lam = float(args['lambda'])
# #         self.mu = float(args['mu']); self.m = float(args['m'])
# #         self.tau1 = float(args['tau1']); self.tau2 = float(args['tau2'])
# #         self.alpha = float(args['alpha']); self.beta = float(args.get('beta',0.1))
# #         self.warmup_epochs = int(args['warmup_epochs'])
# #         blocks, heads = int(args['n_blocks']), int(args['n_heads']); rate=float(args['drop_rate'])
# #
# #         # modules
# #         self.model = FENRecModel(self.data, self.emb_size, self.max_len, blocks, heads, rate).cuda()
# #         self.graph_adapter = GraphAdapter(self.emb_size).cuda()
# #         # homoscedastic uncertainty weights
# #         self.log_sigma_cl = nn.Parameter(torch.zeros(()))
# #         self.log_sigma_kl = nn.Parameter(torch.zeros(()))
# #
# #     def train(self):
# #         optimizer = torch.optim.Adam(
# #             list(self.model.parameters()) + list(self.graph_adapter.parameters()) + [self.log_sigma_cl, self.log_sigma_kl],
# #             lr=self.lRate
# #         )
# #         for epoch in range(self.maxEpoch):
# #             self.model.train(); self.graph_adapter.train()
# #             use_end = epoch >= self.warmup_epochs
# #             for n, (users, seq_np, pos_np, seq_len) in enumerate(next_batch_sequence(self.data, self.batch_size, self.max_len)):
# #                 seq = torch.LongTensor(seq_np).cuda(); pos = torch.LongTensor(pos_np).cuda()
# #                 labels = self._time_dependent_soft_labels(users, seq_len).cuda()
# #
# #                 emb1 = self.model(seq, pos); emb2 = self.model(seq, pos)
# #                 idx = torch.arange(seq.size(0), device=seq.device)
# #                 h1 = emb1[idx, seq_len-1]; h2 = emb2[idx, seq_len-1]
# #
# #                 pad_mask = (seq == 0)
# #                 G, P, _, _ = self.graph_adapter(emb1, pad_mask)
# #                 kl_loss = F.kl_div(F.log_softmax(G, dim=-1), F.softmax(P, dim=-1), reduction='batchmean')
# #
# #                 H = emb1 + G
# #                 H_last = H[idx, seq_len-1]
# #                 rec_logits = torch.matmul(H_last, self.model.item_emb.T)
# #                 loss_rec = self._rec_loss(rec_logits, labels)
# #                 loss_cl = self._contrastive_loss(h1, h2, use_end)
# #
# #                 # adaptive weighting
# #                 loss = loss_rec
# #                 loss += loss_cl * torch.exp(-self.log_sigma_cl) + 0.5 * self.log_sigma_cl
# #                 loss += kl_loss * torch.exp(-self.log_sigma_kl) + 0.5 * self.log_sigma_kl
# #                 loss += l2_reg_loss(self.reg, self.model.item_emb)
# #
# #                 optimizer.zero_grad(); loss.backward(); optimizer.step()
# #                 if n % 50 == 0:
# #                     print(f"Epoch {epoch+1} Batch {n} | rec={loss_rec:.4f} | cl={loss_cl:.4f} | kl={kl_loss:.4f}")
# #
# #             self.model.eval(); self.fast_evaluation(epoch)
# #
# #     def predict(self, seq, pos, seq_len):
# #         if not isinstance(seq, torch.Tensor): seq=torch.LongTensor(seq).to(next(self.model.parameters()).device)
# #         if not isinstance(pos, torch.Tensor): pos=torch.LongTensor(pos).to(next(self.model.parameters()).device)
# #         with torch.no_grad():
# #             emb = self.model(seq, pos)
# #             pad_mask = (seq==0)
# #             G, _, _, _ = self.graph_adapter(emb, pad_mask)
# #             H = emb + G; idx=torch.arange(H.size(0), device=H.device)
# #             last = [H[i,l-1] for i,l in enumerate(seq_len)]
# #             scores=torch.matmul(torch.stack(last), self.model.item_emb.T)
# #         return scores.cpu().numpy()
# #
# #     def _time_dependent_soft_labels(self, users, seq_lens):
# #         B = len(users)
# #         num_items = self.data.item_num + 1
# #         soft = torch.zeros(B, num_items)
# #         for i, u in enumerate(users):
# #             full_seq = self.data.training_data[u]
# #             t = seq_lens[i]
# #             future = full_seq[t:t+3]
# #             if not future:
# #                 continue
# #             weights = [self.gamma ** j for j in range(len(future))]
# #             norm = sum(weights)
# #             for j, item in enumerate(future):
# #                 idx = self.data.item[item]
# #                 soft[i, idx] = weights[j] / norm
# #         return soft
# #
# #     def _contrastive_loss(self, h_anchor, h_pos, use_enduring):
# #         B, D = h_anchor.shape
# #         h_tilde = F.normalize(h_anchor, p=2, dim=1)
# #         h_pos_tilde = F.normalize(h_pos, p=2, dim=1)
# #         sim_pos = (h_tilde * h_pos_tilde).sum(dim=1) / self.tau1
# #         raw = h_anchor
# #         mask_eye = ~torch.eye(B, dtype=torch.bool, device=raw.device)
# #         raw_neg = raw.unsqueeze(1).expand(B, B, D)[mask_eye].view(B, B-1, D)
# #         neg_tilde = F.normalize(raw_neg, p=2, dim=2)
# #         sim_neg = (h_tilde.unsqueeze(1) * neg_tilde).sum(dim=2) / self.tau1
# #         if use_enduring:
# #             raw_norm = raw_neg.norm(p=2, dim=2)
# #             m = self.lam * h_tilde.unsqueeze(1) + (1 - self.lam) * neg_tilde
# #             m_normed = F.normalize(m, p=2, dim=2)
# #             h_prime = m_normed * raw_norm.unsqueeze(2)
# #             sim_neg = (h_tilde.unsqueeze(1) * h_prime).sum(dim=2) / self.tau1
# #         s_pos = torch.tanh(sim_pos / self.tau2)
# #         s_neg = torch.tanh(sim_neg / self.tau2)
# #         num = torch.exp(sim_pos * s_pos)
# #         denom = num + self.mu * torch.exp(sim_neg * (s_neg + self.m)).sum(dim=1)
# #         return -torch.log(num / denom).mean()
# #
# #     def _rec_loss(self, logits, soft_labels):
# #         logp = F.log_softmax(logits, dim=-1)
# #         return -(soft_labels * logp).sum(dim=1).mean()
#
# # # # # fenrec.py
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# # from base.seq_recommender import SequentialRecommender
# # from util.loss_torch import l2_reg_loss
# # from util.structure import PointWiseFeedForward
# #
# # from random import shuffle
# # import math
# #
# # def next_batch_sequence(data, batch_size, max_len=50):
# #     # 训练时：丢掉最后一个，保留至多 max_len
# #     training_data = data.original_seq
# #     shuffle(training_data)
# #     ptr = 0
# #     N = len(training_data)
# #     while ptr < N:
# #         end = min(ptr + batch_size, N)
# #         B = end - ptr
# #         users = []
# #         seq = np.zeros((B, max_len), dtype=np.int64)
# #         pos = np.zeros((B, max_len), dtype=np.int64)
# #         seq_len = []
# #         for i in range(B):
# #             u, hist = training_data[ptr + i]
# #             users.append(u)
# #             L = min(len(hist) - 1, max_len)
# #             seq[i, :L] = hist[-L-1:-1]
# #             pos[i, :L] = np.arange(1, L + 1, dtype=np.int64)
# #             seq_len.append(L)
# #         ptr = end
# #         yield users, seq, pos, np.array(seq_len, dtype=np.int64)
# #
# #
# # def next_batch_sequence_for_test(data, batch_size, max_len=50):
# #     # 测试时：保留最后 max_len
# #     sequences = data.original_seq
# #     ptr = 0
# #     N = len(sequences)
# #     while ptr < N:
# #         end = min(ptr + batch_size, N)
# #         B = end - ptr
# #         users = []
# #         seq = np.zeros((B, max_len), dtype=np.int64)
# #         pos = np.zeros((B, max_len), dtype=np.int64)
# #         seq_len = []
# #         for i in range(B):
# #             u, hist = sequences[ptr + i]
# #             users.append(u)
# #             L = min(len(hist), max_len)
# #             seq[i, :L] = hist[-L:]
# #             pos[i, :L] = np.arange(1, L + 1, dtype=np.int64)
# #             seq_len.append(L)
# #         ptr = end
# #         yield users, seq, pos, np.array(seq_len, dtype=np.int64)
# #
# #
# # class FENRecModel(nn.Module):
# #     """
# #     Transformer encoder adapted from SASRec for FENRec
# #     """
# #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
# #         super().__init__()
# #         self.data = data
# #         self.emb_size = emb_size
# #         self.block_num = n_blocks
# #         self.head_num = n_heads
# #         self.drop_rate = drop_rate
# #         self.max_len = max_len
# #         self._init_model()
# #
# #     def _init_model(self):
# #         initializer = nn.init.xavier_uniform_
# #         # Embedding + PositionEmbedding with padding_idx
# #         self.item_emb = nn.Embedding(self.data.item_num + 1, self.emb_size, padding_idx=0)
# #         initializer(self.item_emb.weight)
# #         self.pos_emb = nn.Embedding(self.max_len + 1, self.emb_size, padding_idx=0)
# #         initializer(self.pos_emb.weight)
# #         # Normalize embeddings
# #         self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-8)
# #         # Transformer layers
# #         self.attn_ln = nn.ModuleList()
# #         self.attn = nn.ModuleList()
# #         self.ffn_ln = nn.ModuleList()
# #         self.ffn = nn.ModuleList()
# #         self.dropout = nn.Dropout(self.drop_rate)
# #         self.final_ln = nn.LayerNorm(self.emb_size, eps=1e-8)
# #         for _ in range(self.block_num):
# #             self.attn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.attn.append(nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate))
# #             self.ffn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.ffn.append(PointWiseFeedForward(self.emb_size, self.drop_rate))
# #
# #     def forward(self, seq, pos):
# #         # Embedding + positional + norm + dropout
# #         emb = self.item_emb(seq) + self.pos_emb(pos)
# #         emb = self.emb_ln(emb)
# #         emb = self.dropout(emb)
# #         mask = (seq == 0)  # padding mask
# #         emb = emb * (~mask.unsqueeze(-1))
# #         B, L, _ = emb.shape
# #         # Causal mask for attention
# #         attn_mask = torch.triu(torch.full((L, L), float('-inf'), device=emb.device), diagonal=1)
# #         x = emb
# #         for ln1, mha, ln2, ffn in zip(self.attn_ln, self.attn, self.ffn_ln, self.ffn):
# #             h = ln1(x.transpose(0, 1))
# #             out, _ = mha(h, h, h, attn_mask=attn_mask, key_padding_mask=mask)
# #             x = torch.transpose(h + out, 0, 1)
# #             x = ln2(x)
# #             x = ffn(x)
# #             x = x * (~mask.unsqueeze(-1))
# #         return self.final_ln(x)
# #
# #
# # class FENRec(SequentialRecommender):
# #     """
# #     FENRec: Future-aware with Enduring Negatives
# #     """
# #     def __init__(self, conf, training_set, test_set):
# #         super().__init__(conf, training_set, test_set)
# #         args = self.config['FENRec']
# #         # Soft label / contrastive params
# #         self.gamma = float(args['gamma'])
# #         self.lam = float(args['lambda'])
# #         self.mu = float(args['mu'])
# #         self.m = float(args['m'])
# #         self.tau1 = float(args['tau1'])
# #         self.tau2 = float(args['tau2'])
# #         self.alpha = float(args['alpha'])
# #         # Warmup and mix ratio schedule
# #         self.warmup_epochs = int(args.get('warmup_epochs', 0) or 0)
# #         self.ramp_length = int(args.get('ramp_length', 10) or 10)
# #         self.mix_ratio_rate = float(args.get('mix_ratio_rate', 0.0))
# #         self.min_mix_ratio = float(args.get('min_mix_ratio', 0.0))
# #         self.max_mix_ratio = float(args.get('max_mix_ratio', 1.0))
# #         steps_per_epoch = math.ceil(len(self.data.original_seq) / self.batch_size)
# #         self.total_steps = self.maxEpoch * steps_per_epoch
# #         self.noise_size = int(args.get('noise_negative_portion', 100))
# #         self.hard_size = int(args.get('hard_negative_portion', self.noise_size))
# #         # Optimizer weight decay
# #         self.weight_decay = float(args.get('weight_decay', 0.0))
# #         blocks = int(args['n_blocks'])
# #         heads = int(args['n_heads'])
# #         rate = float(args['drop_rate'])
# #         self.model = FENRecModel(self.data, self.emb_size, self.max_len, blocks, heads, rate)
# #
# #     def train(self):
# #         model = self.model.cuda()
# #         opt = torch.optim.AdamW(
# #             model.parameters(),
# #             lr=self.lRate,
# #             weight_decay=self.weight_decay
# #         )
# #         # 完整 warmup→decay 调度器
# #         scheduler = None
# #         if self.warmup_epochs > 0 and self.total_steps > self.warmup_epochs:
# #             scheduler = torch.optim.lr_scheduler.LambdaLR(
# #                 opt,
# #                 lr_lambda=lambda step: (
# #                     step / self.warmup_epochs
# #                     if step < self.warmup_epochs
# #                     else max(
# #                         (self.total_steps - step)
# #                         / (self.total_steps - self.warmup_epochs),
# #                         0.0
# #                     )
# #                 )
# #             )
# #
# #         step = 0
# #         for epoch in range(self.maxEpoch):
# #             model.train()
# #             # 平滑 ramp-up mix_ratio
# #             if epoch < self.warmup_epochs:
# #                 mix_ratio = 0.0
# #             else:
# #                 ramp_epoch = epoch - self.warmup_epochs + 1
# #                 mix_ratio = min(ramp_epoch / self.ramp_length, 1.0)
# #
# #             for n, (users, seq, pos, seq_len) in enumerate(
# #                     next_batch_sequence(self.data, self.batch_size, self.max_len)):
# #
# #                 # 1) 准备输入
# #                 seq_tensor = torch.LongTensor(seq).cuda()
# #                 pos_tensor = torch.LongTensor(pos).cuda()
# #                 labels = self._time_dependent_soft_labels(users, seq_len).cuda()
# #
# #                 # 2) 两次前向，取最后时刻表示
# #                 emb1 = model(seq_tensor, pos_tensor)
# #                 emb2 = model(seq_tensor, pos_tensor)
# #                 idx = torch.arange(emb1.size(0), device=emb1.device)
# #                 h1 = emb1[idx, seq_len - 1]
# #                 h2 = emb2[idx, seq_len - 1]
# #
# #                 # 3) Recommendation loss
# #                 rec_logits = torch.matmul(h1, model.item_emb.weight.T)
# #                 loss_rec = self._rec_loss(rec_logits, labels)
# #
# #                 # 4) Contrastive loss 用平滑的 mix_ratio
# #                 loss_cl = self._contrastive_loss(h1, h2, mix_ratio)
# #
# #                 # 5) 总损失 + 反向 + 裁剪 + 更新
# #                 loss = loss_rec + self.alpha * loss_cl
# #                 opt.zero_grad()
# #                 loss.backward()
# #                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# #                 opt.step()
# #                 if scheduler:
# #                     scheduler.step()
# #                 step += 1
# #
# #                 if n % 50 == 0:
# #                     print(
# #                         f"Epoch {epoch + 1}/{self.maxEpoch} "
# #                         f"Batch {n}/{len(self.data.original_seq) // self.batch_size}  "
# #                         f"mix_ratio={mix_ratio:.2f}  "
# #                         f"loss_rec={loss_rec.item():.4f}  "
# #                         f"loss_cl={loss_cl.item():.4f}  "
# #                         f"total={loss.item():.4f}"
# #                     )
# #
# #             model.eval()
# #             print(f"\n>>> Epoch {epoch + 1} completed. Evaluating...")
# #             self.fast_evaluation(epoch)
# #
# #     def predict(self, seq, pos, seq_len):
# #         if not isinstance(seq, torch.Tensor):
# #             seq = torch.LongTensor(seq).to(next(self.model.parameters()).device)
# #         if not isinstance(pos, torch.Tensor):
# #             pos = torch.LongTensor(pos).to(next(self.model.parameters()).device)
# #         with torch.no_grad():
# #             seq_emb = self.model(seq, pos)
# #             last_embs = [seq_emb[i, l - 1] for i, l in enumerate(seq_len)]
# #             scores = torch.matmul(torch.stack(last_embs), self.model.item_emb.weight.T)
# #         return scores.cpu().numpy()
# #
# #     def _time_dependent_soft_labels(self, users, seq_lens):
# #         B = len(users)
# #         num_items = self.data.item_num + 1
# #         soft = torch.zeros(B, num_items)
# #         for i, u in enumerate(users):
# #             full_seq = self.data.training_data[u]
# #             t = seq_lens[i]
# #             future = full_seq[t:t+3]
# #             if not future:
# #                 continue
# #             weights = [self.gamma ** j for j in range(len(future))]
# #             norm = sum(weights)
# #             for j, item in enumerate(future):
# #                 idx = self.data.item[item]
# #                 soft[i, idx] = weights[j] / norm
# #         return soft
# #
# #     def _contrastive_loss(self, h_anchor, h_pos, use_enduring):
# #         """
# #         用 CrossEntropy 来实现 InfoNCE，内部做 log-sum-exp 稳定化，
# #         签名与原版完全一致，只替换这段即可。
# #         """
# #         B, D = h_anchor.size()
# #         # 1) 归一化
# #         h_tilde = F.normalize(h_anchor, p=2, dim=1)  # [B,H]
# #         h_pos_tilde = F.normalize(h_pos, p=2, dim=1)  # [B,H]
# #         # 2) 计算正例相似度
# #         sim_pos = (h_tilde * h_pos_tilde).sum(dim=1) / self.tau1  # [B]
# #
# #         # 3) 批内随机噪声负例
# #         raw = h_anchor  # [B,H]
# #         raw_neg = raw.unsqueeze(1).expand(B, B, D)[
# #             ~torch.eye(B, device=raw.device, dtype=torch.bool)
# #         ].view(B, B - 1, D)  # [B,B-1,H]
# #         neg_tilde = F.normalize(raw_neg, p=2, dim=2)  # [B,B-1,H]
# #         sim_neg = (h_tilde.unsqueeze(1) * neg_tilde).sum(dim=2) / self.tau1  # [B,B-1]
# #
# #         # 4) 如果要加持久 hard‐neg，做一次替换
# #         if use_enduring:
# #             raw_neg_norm = raw_neg.norm(p=2, dim=2)  # [B,B-1]
# #             m_mix = self.lam * h_tilde.unsqueeze(1) + (1 - self.lam) * neg_tilde
# #             hard = F.normalize(m_mix, p=2, dim=2) * raw_neg_norm.unsqueeze(2)  # [B,B-1,H]
# #             sim_neg = (h_tilde.unsqueeze(1) * hard).sum(dim=2) / self.tau1  # [B,B-1]
# #
# #         # 5) 拼 logits：第一列正例，后面是所有负例
# #         logits = torch.cat([sim_pos.unsqueeze(1), sim_neg], dim=1) / self.tau2  # [B,1+B-1]
# #
# #         # 6) 构造标签和权重
# #         labels = torch.zeros(B, dtype=torch.long, device=logits.device)
# #         # 第 0 类是正例权重 1，其它噪声类权重 μ
# #         weights = [1.0] + [self.mu] * (B - 1)
# #         weight_tensor = torch.tensor(weights, device=logits.device)
# #
# #         # 7) 数值稳定的交叉熵
# #         return F.cross_entropy(logits, labels, weight=weight_tensor)
# #
# #     def _rec_loss(self, logits, soft_labels):
# #         logp = F.log_softmax(logits, dim=-1)
# #         return - (soft_labels * logp).sum(dim=1).mean()
# #
# #     def _build_logits(self, h_last, noise_neg, hard_neg):
# #         # 1) 正例 logits：B × V
# #         pos_logits = h_last @ self.model.item_emb.weight.T
# #
# #         # 2) 噪声负例 logits：B × Nn
# #         noise_emb   = self.model.item_emb(noise_neg)           # B × Nn × H
# #         noise_logits = (h_last.unsqueeze(1)                      # B × 1 × H
# #                        @ noise_emb.transpose(1,2)).squeeze(1)    # -> B × Nn
# #         noise_logits = noise_logits / self.tau1
# #
# #         # 3) 硬负例 logits：B × Nh
# #         hard_emb    = self.model.item_emb(hard_neg)
# #         hard_logits = (h_last.unsqueeze(1)
# #                        @ hard_emb.transpose(1,2)).squeeze(1)
# #         hard_logits = hard_logits / self.tau1
# #
# #         return pos_logits, noise_logits, hard_logits
#
#
# # # fenrec.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# from base.seq_recommender import SequentialRecommender
# from util.loss_torch import l2_reg_loss
# from util.structure import PointWiseFeedForward
#
# from random import shuffle
#
#
# def negSamp(temLabel, sampSize, user, items, item_num, item_freq_list):
#     pool = np.arange(item_num)
#     pw = item_freq_list
#     neg = np.random.choice(pool, sampSize, replace=True, p=pw)
#     bad = np.isin(neg, items)
#     while bad.any():
#         neg[bad] = np.random.choice(pool, bad.sum(), replace=True, p=pw)
#         bad = np.isin(neg, items)
#     return neg
#
#
# def next_batch_sequence(data, batch_size, max_len=50):
#     training_data = data.original_seq
#     shuffle(training_data)
#     ptr = 0
#     N = len(training_data)
#     while ptr < N:
#         end = min(ptr + batch_size, N)
#         B = end - ptr
#         users, seq, pos, seq_len = [], np.zeros((B, max_len), int), np.zeros((B, max_len), int), []
#         for i in range(B):
#             u, hist = training_data[ptr + i]
#             users.append(u)
#             L = min(len(hist) - 1, max_len)
#             seq[i, :L] = hist[-L-1:-1]
#             pos[i, :L] = np.arange(1, L + 1)
#             seq_len.append(L)
#         ptr = end
#         yield users, seq, pos, np.array(seq_len, int)
#
#
# def next_batch_sequence_for_test(data, batch_size, max_len=50):
#     sequences = data.original_seq
#     ptr = 0
#     N = len(sequences)
#     while ptr < N:
#         end = min(ptr + batch_size, N)
#         B = end - ptr
#         users, seq, pos, seq_len = [], np.zeros((B, max_len), int), np.zeros((B, max_len), int), []
#         for i in range(B):
#             u, hist = sequences[ptr + i]
#             users.append(u)
#             L = min(len(hist), max_len)
#             seq[i, :L] = hist[-L:]
#             pos[i, :L] = np.arange(1, L + 1)
#             seq_len.append(L)
#         ptr = end
#         yield users, seq, pos, np.array(seq_len, int)
#
#
# class FENRecModel(nn.Module):
#     """
#     Transformer encoder adapted from SASRec for FENRec
#     """
#     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
#         super().__init__()
#         self.data = data
#         self.emb_size = emb_size
#         self.block_num = n_blocks
#         self.head_num = n_heads
#         self.drop_rate = drop_rate
#         self.max_len = max_len
#         self._init_model()
#
#     def _init_model(self):
#         initializer = nn.init.xavier_uniform_
#         self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num+1, self.emb_size)))
#         self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len+1, self.emb_size)))
#         self.attn_ln = nn.ModuleList()
#         self.attn = nn.ModuleList()
#         self.ffn_ln = nn.ModuleList()
#         self.ffn = nn.ModuleList()
#         self.dropout = nn.Dropout(self.drop_rate)
#         self.final_ln = nn.LayerNorm(self.emb_size, eps=1e-8)
#
#         for _ in range(self.block_num):
#             self.attn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
#             self.attn.append(nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate))
#             self.ffn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
#             self.ffn.append(PointWiseFeedForward(self.emb_size, self.drop_rate))
#
#     def forward(self, seq, pos):
#         emb = self.item_emb[seq] * (self.emb_size ** 0.5)
#         emb = emb + self.pos_emb[pos]
#         emb = self.dropout(emb)
#         mask = (seq == 0)
#         emb = emb * (~mask.unsqueeze(-1))
#         L = emb.size(1)
#         attn_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=emb.device))
#         x = emb
#         for ln1, mha, ln2, ffn in zip(self.attn_ln, self.attn, self.ffn_ln, self.ffn):
#             h = ln1(torch.transpose(x, 0, 1))
#             out, _ = mha(h, h, h, attn_mask=attn_mask)
#             x = torch.transpose(h + out, 0, 1)
#             x = ln2(x)
#             x = ffn(x)
#             x = x * (~mask.unsqueeze(-1))
#         return self.final_ln(x)
#
#
# class FENRec(SequentialRecommender):
#     """
#     FENRec: Future-aware with Enduring Negatives
#     """
#     def __init__(self, conf, training_set, test_set):
#         super().__init__(conf, training_set, test_set)
#         args = self.config['FENRec']
#         self.gamma = float(args['gamma'])
#         self.lam = float(args['lambda'])
#         self.mu = float(args['mu'])
#         self.m = float(args['m'])
#         self.tau1 = float(args['tau1'])
#         self.tau2 = float(args['tau2'])
#         self.alpha = float(args['alpha'])
#         # 如果配置里没给 warmup_epochs，就默认 0
#         self.warmup_epochs = int(args.get('warmup_epochs', 100) or 100)
#         blocks = int(args['n_blocks'])
#         heads = int(args['n_heads'])
#         rate = float(args['drop_rate'])
#         self.model = FENRecModel(self.data, self.emb_size, self.max_len, blocks, heads, rate)
#
#     def train(self):
#         model = self.model.cuda()
#         opt = torch.optim.Adam(model.parameters(), lr=self.lRate)
#         for epoch in range(self.maxEpoch):
#             model.train()
#             use_end = epoch >= self.warmup_epochs
#             for n, (users, seq, pos, seq_len) in enumerate(next_batch_sequence(self.data, self.batch_size, self.max_len)):
#                 seq, pos = map(lambda x: torch.LongTensor(x).cuda(), (seq, pos))
#                 labels = self._time_dependent_soft_labels(users, seq_len).cuda()
#                 emb1 = model(seq, pos)
#                 emb2 = model(seq, pos)
#                 idx = torch.arange(seq.size(0), device=seq.device)
#                 h1, h2 = emb1[idx, seq_len-1], emb2[idx, seq_len-1]
#                 rec_logits = torch.matmul(h1, model.item_emb.T)
#                 loss_rec = self._rec_loss(rec_logits, labels)
#                 loss_cl = self._contrastive_loss(h1, h2, use_end)
#                 loss = loss_rec + self.alpha * loss_cl + l2_reg_loss(self.reg, model.item_emb)
#                 opt.zero_grad(); loss.backward(); opt.step()
#                 if n % 50 == 0:
#                     print(f"Epoch {epoch+1} Batch {n} Loss {loss.item():.4f}")
#             model.eval(); self.fast_evaluation(epoch)
#
#     def predict(self, seq, pos, seq_len):
#         # Ensure inputs are torch tensors on correct device
#         if not isinstance(seq, torch.Tensor):
#             seq = torch.LongTensor(seq).to(next(self.model.parameters()).device)
#         if not isinstance(pos, torch.Tensor):
#             pos = torch.LongTensor(pos).to(next(self.model.parameters()).device)
#         # Forward through encoder
#         with torch.no_grad():
#             seq_emb = self.model(seq, pos)
#             last_embs = [seq_emb[i, l - 1] for i, l in enumerate(seq_len)]
#             scores = torch.matmul(torch.stack(last_embs), self.model.item_emb.T)
#         return scores.cpu().numpy()
#
#     def _time_dependent_soft_labels(self, users, seq_lens):
#         """
#         按 Eq.(6)-(7) 生成软标签：
#         future = full_seq[t:t+3], weight = γ^j, 归一化
#         """
#         B = len(users)
#         num_items = self.data.item_num + 1
#         soft = torch.zeros(B, num_items)
#         for i, u in enumerate(users):
#             full_seq = self.data.training_data[u]
#             t = seq_lens[i]
#             future = full_seq[t:t+3]
#             if not future:
#                 continue
#             weights = [self.gamma ** j for j in range(len(future))]
#             norm = sum(weights)
#             for j, item in enumerate(future):
#                 idx = self.data.item[item]
#                 soft[i, idx] = weights[j] / norm
#         return soft
#
#     def _contrastive_loss(self, h_anchor, h_pos, use_enduring):
#         B, D = h_anchor.shape
#         # 规范化（Eq.9）
#         h_tilde = F.normalize(h_anchor, p=2, dim=1)
#         h_pos_tilde = F.normalize(h_pos, p=2, dim=1)
#         sim_pos = (h_tilde * h_pos_tilde).sum(dim=1) / self.tau1
#
#         # 准备负样本（忽略同样索引）
#         raw = h_anchor
#         raw_neg = raw.unsqueeze(1).expand(B, B, D)[~torch.eye(B, dtype=torch.bool, device=raw.device)].view(B, B-1, D)
#         neg_tilde = F.normalize(raw_neg, p=2, dim=2)
#         sim_neg = (h_tilde.unsqueeze(1) * neg_tilde).sum(dim=2) / self.tau1
#
#         if use_enduring:
#             # 持续难负例混合（Eq.10）
#             raw_neg_norm = raw_neg.norm(p=2, dim=2)
#             m = self.lam * h_tilde.unsqueeze(1) + (1 - self.lam) * neg_tilde
#             m_normed = F.normalize(m, p=2, dim=2)
#             h_prime = m_normed * raw_neg_norm.unsqueeze(2)
#             sim_neg = (h_tilde.unsqueeze(1) * h_prime).sum(dim=2) / self.tau1
#
#         # 对比损失（Eq.14）
#         s_pos = torch.tanh(sim_pos / self.tau2)
#         s_neg = torch.tanh(sim_neg / self.tau2)
#         num = torch.exp(sim_pos * s_pos)
#         denom = num + self.mu * torch.exp(sim_neg * (s_neg + self.m)).sum(dim=1)
#         return -torch.log(num / denom).mean()
#
#     def _rec_loss(self, logits, soft_labels):
#         """
#         推荐任务交叉熵（Eq.8）：- Σ y * log p
#         """
#         logp = F.log_softmax(logits, dim=-1)
#         return - (soft_labels * logp).sum(dim=1).mean()



import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from random import shuffle

from base.seq_recommender import SequentialRecommender
from util.loss_torch import l2_reg_loss
from util.structure import PointWiseFeedForward
from model.sequential.GraphAdapter import GraphAdapter

def negSamp(temLabel, sampSize, user, items, item_num, item_freq_list):
    """
    负采样函数：根据物品出现频率列表，以概率 p 采样 sampSize 个负样本，确保不在用户历史 items 中
    :param temLabel: （unused placeholder）
    :param sampSize: 负样本数量
    :param user: 用户 ID
    :param items: 用户已交互物品列表
    :param item_num: 总物品数量
    :param item_freq_list: 每个物品的采样权重（频率归一化后）
    :return: 负样本数组
    """
    pool = np.arange(item_num)
    pw = item_freq_list
    neg = np.random.choice(pool, sampSize, replace=True, p=pw)
    bad = np.isin(neg, items)
    while bad.any():
        neg[bad] = np.random.choice(pool, bad.sum(), replace=True, p=pw)
        bad = np.isin(neg, items)
    return neg

def next_batch_sequence(data, batch_size, max_len=50):
    """
    生成训练批次：用于对比学习时序输入
    :param data: 包含 original_seq 的数据对象
    :param batch_size: 批大小
    :param max_len: 序列最大长度
    :yield: users, seq (items), pos (positions), seq_len (各序列真实长度)
    """
    training_data = data.original_seq
    shuffle(training_data)
    ptr, N = 0, len(training_data)
    while ptr < N:
        end = min(ptr + batch_size, N)
        B = end - ptr
        users = []
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        seq_len = []
        for i in range(B):
            u, hist = training_data[ptr + i]
            users.append(u)
            L = min(len(hist) - 1, max_len)
            seq[i, :L] = hist[-L-1:-1]
            pos[i, :L] = np.arange(1, L + 1)
            seq_len.append(L)
        ptr = end
        yield users, seq, pos, np.array(seq_len, dtype=int)

def next_batch_sequence_for_test(data, batch_size, max_len=50):
    """
    生成测试批次：完整历史序列输入预测
    :param data: 包含 original_seq 的数据对象
    :param batch_size: 批大小
    :param max_len: 序列最大长度
    :yield: users, seq (items), pos (positions), seq_len (各序列真实长度)
    """
    sequences = data.original_seq
    ptr, N = 0, len(sequences)
    while ptr < N:
        end = min(ptr + batch_size, N)
        B = end - ptr
        users = []
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        seq_len = []
        for i in range(B):
            u, hist = sequences[ptr + i]
            users.append(u)
            L = min(len(hist), max_len)
            seq[i, :L] = hist[-L:]
            pos[i, :L] = np.arange(1, L + 1)
            seq_len.append(L)
        ptr = end
        yield users, seq, pos, np.array(seq_len, dtype=int)

class FENRecModel(nn.Module):
    """
    Transformer encoder adapted from SASRec for FENRec
    """
    def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
        super().__init__()
        self.data = data
        self.emb_size = emb_size
        self.block_num = n_blocks
        self.head_num = n_heads
        self.drop_rate = drop_rate
        self.max_len = max_len
        self._init_model()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        # 物品嵌入 & 位置嵌入
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 1, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len + 1, self.emb_size)))
        # 多层 Transformer blocks
        self.attn_ln = nn.ModuleList()
        self.attn = nn.ModuleList()
        self.ffn_ln = nn.ModuleList()
        self.ffn = nn.ModuleList()
        self.dropout = nn.Dropout(self.drop_rate)
        self.final_ln = nn.LayerNorm(self.emb_size, eps=1e-8)

        for _ in range(self.block_num):
            self.attn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
            self.attn.append(nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate))
            self.ffn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
            self.ffn.append(PointWiseFeedForward(self.emb_size, self.drop_rate))

    def forward(self, seq, pos):
        # embedding + position + dropout
        emb = self.item_emb[seq] * (self.emb_size ** 0.5)
        emb = emb + self.pos_emb[pos]
        emb = self.dropout(emb)

        # mask padding
        mask = (seq == 0)
        emb = emb * (~mask.unsqueeze(-1))

        # causal mask for autoregressive
        L = emb.size(1)
        attn_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=emb.device))

        x = emb
        for ln1, mha, ln2, ffn in zip(self.attn_ln, self.attn, self.ffn_ln, self.ffn):
            h = ln1(x.transpose(0, 1))
            out, _ = mha(h, h, h, attn_mask=attn_mask, key_padding_mask=mask)
            x = (h + out).transpose(0, 1)
            x = ln2(x)
            x = ffn(x)
            x = x * (~mask.unsqueeze(-1))

        return self.final_ln(x)

class FENRec(SequentialRecommender):
    """
    FENRec: Future-aware with Enduring Negatives + GraphAdapter Enhancement
    """
    def __init__(self, conf, training_set, test_set):
        super().__init__(conf, training_set, test_set)
        args = self.config['FENRec']
        # 超参数
        self.gamma = float(args['gamma'])
        self.lam = float(args['lambda'])
        self.mu = float(args['mu'])
        self.m = float(args['m'])
        self.tau1 = float(args['tau1'])
        self.tau2 = float(args['tau2'])
        self.alpha = float(args['alpha'])
        self.beta = float(args.get('beta', 0.1))
        self.warmup_epochs = int(args['warmup_epochs'])
        blocks = int(args['n_blocks'])
        heads = int(args['n_heads'])
        rate = float(args['drop_rate'])

        # 序列编码器 + 图适配器
        self.model = FENRecModel(self.data, self.emb_size, self.max_len, blocks, heads, rate).cuda()
        self.graph_adapter = GraphAdapter(self.emb_size).cuda()

    def train(self):
        model = self.model
        graph_adapter = self.graph_adapter
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(graph_adapter.parameters()),
            lr=self.lRate
        )

        for epoch in range(self.maxEpoch):
            model.train()
            use_end = epoch >= self.warmup_epochs

            for n, (users, seq_np, pos_np, seq_len) in enumerate(
                    next_batch_sequence(self.data, self.batch_size, self.max_len)):

                # 转为 Tensor 并送入 GPU
                seq = torch.LongTensor(seq_np).cuda()
                pos = torch.LongTensor(pos_np).cuda()
                labels = self._time_dependent_soft_labels(users, seq_len).cuda()

                # 1) 序列编码两次，做对比学习
                emb1 = model(seq, pos)
                emb2 = model(seq, pos)
                idx = torch.arange(seq.size(0), device=seq.device)
                h1 = emb1[idx, seq_len - 1]
                h2 = emb2[idx, seq_len - 1]

                # 2) GraphAdapter 获取图增强表示 G
                pad_mask = (seq == 0)
                G, P, _, _ = graph_adapter(emb1, pad_mask)
                kl_loss = F.kl_div(
                    F.log_softmax(G, dim=-1),
                    F.softmax(P, dim=-1),
                    reduction='batchmean'
                )

                # 3) 推荐 logits，用增强特征 H = emb1 + G
                H = emb1 + G
                H_last = H[idx, seq_len - 1]
                rec_logits = torch.matmul(H_last, model.item_emb.T)
                loss_rec = self._rec_loss(rec_logits, labels)

                # 4) 对比损失
                loss_cl = self._contrastive_loss(h1, h2, use_end)

                # 5) L2 正则
                reg_loss = l2_reg_loss(self.reg, model.item_emb)

                loss = loss_rec + self.alpha * loss_cl + self.beta * kl_loss + reg_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if n % 50 == 0:
                    print(f"Epoch {epoch+1} Batch {n} | Rec={loss_rec:.4f} | CL={loss_cl:.4f} | "
                          f"KL={kl_loss:.4f} | Reg={reg_loss:.4f}")

            model.eval()
            self.fast_evaluation(epoch)

    def predict(self, seq, pos, seq_len):
        """
        给定输入序列，使用训练好的模型和 GraphAdapter 输出打分
        """
        # 张量转换并 GPU
        if not isinstance(seq, torch.Tensor):
            seq = torch.LongTensor(seq).to(next(self.model.parameters()).device)
        if not isinstance(pos, torch.Tensor):
            pos = torch.LongTensor(pos).to(next(self.model.parameters()).device)

        with torch.no_grad():
            emb = self.model(seq, pos)
            pad_mask = (seq == 0)
            G, _, _, _ = self.graph_adapter(emb, pad_mask)
            H = emb + G
            idx = torch.arange(H.size(0), device=H.device)
            last_embs = [H[i, l - 1] for i, l in enumerate(seq_len)]
            scores = torch.matmul(torch.stack(last_embs), self.model.item_emb.T)

        return scores.cpu().numpy()

    def _time_dependent_soft_labels(self, users, seq_lens):
        """
        按 Eq.(6)-(7) 生成时间依赖的软标签：
        对未来 3 步交互加权（γ^j），再归一化
        """
        B = len(users)
        num_items = self.data.item_num + 1
        soft = torch.zeros(B, num_items)
        for i, u in enumerate(users):
            full_seq = self.data.training_data[u]
            t = seq_lens[i]
            future = full_seq[t:t + 3]
            if not future:
                continue
            weights = [self.gamma ** j for j in range(len(future))]
            norm = sum(weights)
            for j, item in enumerate(future):
                idx = self.data.item[item]
                soft[i, idx] = weights[j] / norm
        return soft

    def _contrastive_loss(self, h_anchor, h_pos, use_enduring):
        """
        对比损失（Eq.14）：
        正样本对比、负样本采样、可选持久难负例混合（Eq.10）
        """
        B, D = h_anchor.shape
        # 规范化
        h_tilde = F.normalize(h_anchor, p=2, dim=1)
        h_pos_tilde = F.normalize(h_pos, p=2, dim=1)
        sim_pos = (h_tilde * h_pos_tilde).sum(dim=1) / self.tau1

        # 构造批内负样本（排除自己）
        raw = h_anchor
        mask_eye = ~torch.eye(B, dtype=torch.bool, device=raw.device)
        raw_neg = raw.unsqueeze(1).expand(B, B, D)[mask_eye].view(B, B - 1, D)
        neg_tilde = F.normalize(raw_neg, p=2, dim=2)
        sim_neg = (h_tilde.unsqueeze(1) * neg_tilde).sum(dim=2) / self.tau1

        if use_enduring:
            # Enduring negatives 混合
            raw_neg_norm = raw_neg.norm(p=2, dim=2)
            m = self.lam * h_tilde.unsqueeze(1) + (1 - self.lam) * neg_tilde
            m_normed = F.normalize(m, p=2, dim=2)
            h_prime = m_normed * raw_neg_norm.unsqueeze(2)
            sim_neg = (h_tilde.unsqueeze(1) * h_prime).sum(dim=2) / self.tau1

        s_pos = torch.tanh(sim_pos / self.tau2)
        s_neg = torch.tanh(sim_neg / self.tau2)
        num = torch.exp(sim_pos * s_pos)
        denom = num + self.mu * torch.exp(sim_neg * (s_neg + self.m)).sum(dim=1)
        return -torch.log(num / denom).mean()

    def _rec_loss(self, logits, soft_labels):
        """
        推荐任务交叉熵（Eq.8）：- Σ y * log p
        """
        logp = F.log_softmax(logits, dim=-1)
        return - (soft_labels * logp).sum(dim=1).mean()