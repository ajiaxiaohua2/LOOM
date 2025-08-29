# import random
# from math import floor
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.fft import fft, ifft
#
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from util.loss_torch import l2_reg_loss
#
#
# class BSABlock(nn.Module):
#     def __init__(self, d_model, n_head, seq_len, c, alpha):
#         super().__init__()
#         self.alpha = alpha
#         self.c = c
#         self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=0.1)
#         self.beta = nn.Parameter(torch.ones(1, d_model))
#         self.norm1 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(0.1)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * 4),
#             nn.GELU(),
#             nn.Linear(d_model * 4, d_model),
#             nn.Dropout(0.1),
#         )
#         self.norm2 = nn.LayerNorm(d_model)
#
#     def forward(self, X):
#         # X: (seq_len, batch, d_model)
#         # Perform FFT on CPU to avoid cuFFT issues
#         X_t = X.permute(1, 2, 0).detach().cpu().float()  # (batch, d_model, seq_len)
#         X_f = torch.fft.fft(X_t, dim=-1)
#         low = X_f[..., :self.c]
#         high = X_f[..., self.c:]
#         zeros_high = torch.zeros_like(high)
#         zeros_low = torch.zeros_like(low)
#         lfc = torch.fft.ifft(torch.cat([low, zeros_high], dim=-1), dim=-1).real
#         hfc = torch.fft.ifft(torch.cat([zeros_low, high], dim=-1), dim=-1).real
#         A_cpu = lfc + self.beta.detach().cpu().unsqueeze(-1) * hfc  # (batch, d_model, seq_len)
#         A_IB_X = A_cpu.to(X.device).permute(2, 0, 1)  # (seq_len, batch, d_model)
#
#         attn_out, _ = self.self_attn(X, X, X)
#         S = self.alpha * A_IB_X + (1 - self.alpha) * attn_out
#         X2 = self.norm1(X + self.dropout1(S))
#         Y = self.norm2(X2 + self.ffn(X2))
#         return Y
#
#
# class BSARec(SequentialRecommender):
#     def __init__(self, config, training_set, test_set):
#         super().__init__(config, training_set, test_set)
#         m = config['model']
#         bsacfg = m['BSARec']
#         d_model = int(bsacfg['hidden_size'])
#         n_head = int(bsacfg['n_heads'])
#         n_layers = int(bsacfg['n_layers'])
#         alpha = float(bsacfg['alpha'])
#         freq_cut = int(bsacfg['freq_cut'])
#         self.seq_len = int(m['max_len'])
#
#         # Embedding & Position
#         self.item_emb = nn.Embedding(self.data.item_num + 1, d_model, padding_idx=0)
#         self.pos_emb = nn.Embedding(self.seq_len, d_model)
#         nn.init.xavier_uniform_(self.item_emb.weight)
#         nn.init.xavier_uniform_(self.pos_emb.weight)
#         self.dropout = nn.Dropout(0.1)
#         self.norm = nn.LayerNorm(d_model)
#
#         # Stack BSA blocks
#         self.layers = nn.ModuleList([
#             BSABlock(d_model, n_head, self.seq_len, freq_cut, alpha)
#             for _ in range(n_layers)
#         ])
#
#         # Training hyperparameters
#         self.batch_size = config['batch.size']
#         self.maxEpoch = config['max.epoch']
#         # self.lRate and self.reg are set by the parent class
#
#         # Optimizer
#         params = list(self.item_emb.parameters()) + \
#                  list(self.pos_emb.parameters()) + \
#                  list(self.norm.parameters())
#         for blk in self.layers:
#             params += list(blk.parameters())
#         self.optimizer = torch.optim.Adam(params, lr=self.lRate)
#
#     def forward(self, seq):
#         # seq: (batch, seq_len)
#         if isinstance(seq, np.ndarray):
#             seq = torch.tensor(seq, device=self.item_emb.weight.device)
#         bsz = seq.size(0)
#         pos_idx = torch.arange(self.seq_len, device=seq.device).unsqueeze(0).expand(bsz, -1)
#
#         X = self.item_emb(seq) + self.pos_emb(pos_idx)
#         X = self.norm(self.dropout(X))
#         X = X.permute(1, 0, 2)  # (seq_len, batch, d_model)
#         for blk in self.layers:
#             X = blk(X)
#         X = X.permute(1, 0, 2)  # (batch, seq_len, d_model)
#
#         # always return full seq logits for training & loss computation
#         logits = X @ self.item_emb.weight.t()  # (batch, seq_len, item_num)
#         return logits
#
#     def calculate_loss(self, seq, y, neg_idx, pos_unused):
#         logits = self.forward(seq)  # (batch, seq_len, item_num)
#         B, L, C = logits.shape
#
#         # flatten for CE
#         logits_flat = logits.view(-1, C)  # (B*L, C)
#         if isinstance(y, np.ndarray):
#             y = torch.tensor(y, device=logits.device)
#         y_flat = y.view(-1).long()  # (B*L,)
#
#         # ignore padding label=0
#         return F.cross_entropy(logits_flat, y_flat, ignore_index=self.item_emb.padding_idx)
#
#     def train(self):
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         # move modules to device
#         self.item_emb.to(device)
#         self.pos_emb.to(device)
#         self.dropout.to(device)
#         self.norm.to(device)
#         for i, blk in enumerate(self.layers):
#             self.layers[i] = blk.to(device)
#
#         for epoch in range(self.maxEpoch):
#             for n, batch in enumerate(
#                     next_batch_sequence(self.data, self.batch_size, max_len=self.seq_len)
#             ):
#                 seq, pos, y, neg_idx, seq_len = batch
#                 seq = torch.tensor(seq, device=device)
#                 y = torch.tensor(y, device=device)
#
#                 loss = self.calculate_loss(seq, y, neg_idx, pos)
#                 reg = self.reg * l2_reg_loss(self.reg, self.item_emb.weight)
#                 batch_loss = loss + reg
#
#                 self.optimizer.zero_grad()
#                 batch_loss.backward()
#                 self.optimizer.step()
#
#                 if n % 50 == 0:
#                     print(f"Epoch {epoch + 1}/{self.maxEpoch} "
#                           f"Batch {n} loss={batch_loss.item():.4f}")
#
#             self.fast_evaluation(epoch)
#
#     def predict(self, seq, pos, seq_len, user_ids=None):
#         # for recommendation: only want last-position scores
#
#         with torch.no_grad():
#             if isinstance(seq, np.ndarray):
#                 seq = torch.tensor(seq, device=self.item_emb.weight.device)
#             logits = self.forward(seq)  # (batch, seq_len, item_num)
#             last = logits[:, -1, :]  # (batch, item_num)
#         return last.cpu().numpy()
#
#     def recommend(self, users, k=10, device='cuda'):
#         self.eval()
#         seqs = self.test_set._user_seq
#         seq_t = torch.tensor(seqs, device=self.item_emb.weight.device)
#         scores = self.predict(seq_t, None, None)
#         topk = np.argsort(scores, axis=1)[:, ::-1][:, :k]
#         return {u: topk[i].tolist() for i, u in enumerate(users)}

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from base.seq_recommender import SequentialRecommender
from util.sampler import next_batch_sequence
from util.loss_torch import l2_reg_loss
from model.sequential.GraphAdapter import GraphAdapter

# ---- Define BSABlock locally ----
class BSABlock(nn.Module):
    def __init__(self, d_model, n_head, seq_len, c, alpha, drop_rate=0.1):
        super().__init__()
        self.alpha = alpha
        self.c = c
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=drop_rate)
        self.beta = nn.Parameter(torch.ones(1, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(drop_rate)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(drop_rate),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, X):
        # X: (seq_len, batch, d_model)
        X_t = X.permute(1, 2, 0).detach().cpu().float()
        X_f = torch.fft.fft(X_t, dim=-1)
        low, high = X_f[..., :self.c], X_f[..., self.c:]
        zeros_high, zeros_low = torch.zeros_like(high), torch.zeros_like(low)
        lfc = torch.fft.ifft(torch.cat([low, zeros_high], dim=-1), dim=-1).real
        hfc = torch.fft.ifft(torch.cat([zeros_low, high], dim=-1), dim=-1).real
        A_cpu = lfc + self.beta.detach().cpu().unsqueeze(-1) * hfc
        A_IB_X = A_cpu.to(X.device).permute(2, 0, 1)

        attn_out, _ = self.self_attn(X, X, X)
        S = self.alpha * A_IB_X + (1 - self.alpha) * attn_out
        X2 = self.norm1(X + self.dropout1(S))
        Y = self.norm2(X2 + self.ffn(X2))
        return Y

# ---- BSARecModel with embedded BSABlock ----
class BSARecModel(nn.Module):
    def __init__(self, data, d_model, max_len, n_layers, n_heads, freq_cut, alpha, drop_rate=0.1):
        super().__init__()
        self.seq_len = max_len
        self.item_emb = nn.Embedding(data.item_num + 1, d_model, padding_idx=0)
        self.pos_emb  = nn.Embedding(max_len, d_model)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.pos_emb.weight)
        self.dropout = nn.Dropout(drop_rate)
        self.norm    = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([
            BSABlock(d_model, n_heads, max_len, freq_cut, alpha, drop_rate)
            for _ in range(n_layers)
        ])

    def forward(self, seq, pos=None):
        bsz = seq.size(0)
        device = seq.device
        pos_idx = torch.arange(self.seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        X = self.item_emb(seq) + self.pos_emb(pos_idx)
        X = self.norm(self.dropout(X))
        X = X.permute(1, 0, 2)
        for blk in self.blocks:
            X = blk(X)
        X = X.permute(1, 0, 2)
        return X

# ---- Main BSARec combining BSARecModel and GraphAdapter ----
class BSARec(SequentialRecommender):
    def __init__(self, config, training_set, test_set):
        super().__init__(config, training_set, test_set)
        mcfg = config['model']['BSARec']
        d_model   = int(mcfg['hidden_size'])
        n_layers  = int(mcfg['n_layers'])
        n_heads   = int(mcfg['n_heads'])
        freq_cut  = int(mcfg['freq_cut'])
        alpha     = float(mcfg['alpha'])
        max_len   = int(config['model']['max_len'])
        beta      = float(mcfg.get('beta', 0.1))
        drop_rate = float(mcfg.get('drop_rate', 0.1))

        # read regularization lambda
        try:
            reg_lambda = float(config['reg.lambda'])
        except KeyError:
            try:
                reg_lambda = float(config['reg'])
            except KeyError:
                reg_lambda = 0.0

        self.model = BSARecModel(self.data, d_model, max_len,
                                 n_layers, n_heads, freq_cut, alpha, drop_rate)
        self.graph_adapter = GraphAdapter(d_model)
        self.rec_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.beta     = beta
        self.batch_size = int(config['batch.size'])
        self.maxEpoch   = int(config['max.epoch'])
        self.lRate      = float(config['learning.rate'])
        self.reg        = reg_lambda

        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.graph_adapter.parameters()),
            lr=self.lRate
        )

    def train(self):
        # dynamic device selection: use cuda:1 if available, else cuda:0 or cpu
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            device_index = 1 if gpu_count > 1 else 0
            device = torch.device(f'cuda:{device_index}')
        else:
            device = torch.device('cpu')

        self.model.to(device)
        self.graph_adapter.to(device)

        for epoch in range(self.maxEpoch):
            self.model.train()
            self.graph_adapter.train()
            for n, batch in enumerate(
                    next_batch_sequence(self.data, self.batch_size, max_len=self.model.seq_len)
            ):
                seq, pos, y, neg_idx, _ = batch
                seq = torch.tensor(seq, device=device)
                y   = torch.tensor(y,   device=device)

                # 1) Base BSA representation
                seq_emb = self.model(seq)

                # 2) GraphAdapter → G, P
                mask = (seq == 0)
                G, P, _, _ = self.graph_adapter(seq_emb, mask)
                kl_loss = F.kl_div(
                    F.log_softmax(G, dim=-1),
                    F.softmax(P, dim=-1),
                    reduction='batchmean'
                )

                # 3) Fuse and compute logits
                H = seq_emb + G
                B, L, d = H.shape
                logits = H.reshape(B*L, d) @ self.model.item_emb.weight.t()
                y_flat = y.reshape(-1).long()

                rec_loss = self.rec_loss(logits, y_flat)
                reg_loss = l2_reg_loss(self.reg, self.model.item_emb.weight)
                loss = rec_loss + reg_loss + self.beta * kl_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                if n % 50 == 0:
                    print(f"Epoch {epoch+1}/{self.maxEpoch} Batch {n} | Total={loss.item():.4f} | Rec={rec_loss.item():.4f} | KL={kl_loss.item():.4f} | Reg={reg_loss.item():.4f}")

            self.model.eval()
            self.graph_adapter.eval()
            self.fast_evaluation(epoch)

    def predict(self, seq, pos, seq_len, user_ids=None):
        device = next(self.model.parameters()).device
        self.model.eval()
        self.graph_adapter.eval()
        with torch.no_grad():
            seq = torch.tensor(seq, device=device)
            seq_emb = self.model(seq)
            G, _, _, _ = self.graph_adapter(seq_emb, seq==0)
            H = seq_emb + G
            last = H[range(H.size(0)), np.array(seq_len)-1]
            scores = last @ self.model.item_emb.weight.t()
        return scores.cpu().numpy()


# import random
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.fft import rfft, irfft
#
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from util.loss_torch import l2_reg_loss
#
#
# class BSABlock(nn.Module):
#     def __init__(self, d_model, n_head, seq_len, c, alpha):
#         super().__init__()
#         self.alpha = alpha
#         self.c = c
#         self.seq_len = seq_len
#         # Self-attention
#         self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=0.1)
#         # Learnable sqrt_beta → beta = sqrt_beta**2 ≥ 0
#         self.sqrt_beta = nn.Parameter(torch.ones(1, 1, d_model) * 0.1)
#         # Norms and Dropouts
#         self.norm1 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(0.1)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * 4),
#             nn.GELU(),
#             nn.Linear(d_model * 4, d_model),
#         )
#         self.dropout2 = nn.Dropout(0.1)
#         self.norm2 = nn.LayerNorm(d_model)
#         # Causal mask buffer for attention (seq_len × seq_len)
#         causal = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)
#         self.register_buffer('causal_mask', causal)
#
#     def forward(self, X, key_padding_mask=None):
#         # X: (seq_len, batch, d_model)
#         device = X.device
#         L, B, D = X.size()
#
#         # --- Frequency path ---
#         X_t = X.permute(1, 0, 2).contiguous().float()  # (batch, seq_len, d_model)
#         # FFT with GPU fallback
#         if X_t.is_cuda:
#             try:
#                 X_f = rfft(X_t, dim=1, norm='ortho')
#             except RuntimeError:
#                 X_f = rfft(X_t.cpu(), dim=1, norm='ortho').to(device)
#         else:
#             X_f = rfft(X_t, dim=1, norm='ortho')
#
#         low = X_f[:, :self.c, :]
#         high = X_f[:, self.c:, :]
#         zeros_high = torch.zeros_like(high)
#         zeros_low = torch.zeros_like(low)
#         cat_low = torch.cat([low, zeros_high], dim=1)
#         cat_high = torch.cat([zeros_low, high], dim=1)
#
#         # iFFT with GPU fallback
#         try:
#             lfc = irfft(cat_low, n=self.seq_len, dim=1, norm='ortho')
#         except RuntimeError:
#             lfc = irfft(cat_low.cpu(), n=self.seq_len, dim=1, norm='ortho').to(device)
#         try:
#             hfc = irfft(cat_high, n=self.seq_len, dim=1, norm='ortho')
#         except RuntimeError:
#             hfc = irfft(cat_high.cpu(), n=self.seq_len, dim=1, norm='ortho').to(device)
#
#         freq_out = lfc + (self.sqrt_beta ** 2) * hfc
#         freq_out = freq_out.permute(1, 0, 2)  # (seq_len, batch, d_model)
#
#         # --- Attention path ---
#         mask = self.causal_mask[:L, :L]
#         attn_out, _ = self.self_attn(
#             X, X, X,
#             attn_mask=mask,
#             key_padding_mask=key_padding_mask
#         )
#
#         # --- Fusion & FFN ---
#         S = self.alpha * freq_out + (1 - self.alpha) * attn_out
#         X2 = self.norm1(X + self.dropout1(S))
#         ff_out = self.ffn(X2)
#         ff_out = self.dropout2(ff_out)
#         Y = self.norm2(X2 + ff_out)
#         return Y
#
#
# class BSARec(SequentialRecommender):
#     def __init__(self, config, training_set, test_set):
#         super().__init__(config, training_set, test_set)
#         m = config['model']
#         bsacfg = m['BSARec']
#         d_model = int(bsacfg['hidden_size'])
#         n_head = int(bsacfg['n_heads'])
#         n_layers = int(bsacfg['n_layers'])
#         alpha = float(bsacfg['alpha'])
#         freq_cut = int(bsacfg['freq_cut'])
#         self.seq_len = int(m['max_len'])
#
#         # Embedding & position encoding
#         self.item_emb = nn.Embedding(self.data.item_num + 1, d_model, padding_idx=0)
#         self.pos_emb = nn.Embedding(self.seq_len, d_model)
#         nn.init.xavier_uniform_(self.item_emb.weight)
#         nn.init.xavier_uniform_(self.pos_emb.weight)
#         self.dropout = nn.Dropout(0.1)
#         self.norm = nn.LayerNorm(d_model)
#
#         # Stack BSABlocks
#         self.layers = nn.ModuleList([
#             BSABlock(d_model, n_head, self.seq_len, freq_cut, alpha)
#             for _ in range(n_layers)
#         ])
#
#         # Training hyperparameters
#         self.batch_size = config['batch.size']
#         self.maxEpoch = config['max.epoch']
#
#         # Optimizer with separate lr for sqrt_beta
#         params = (
#             list(self.item_emb.parameters()) +
#             list(self.pos_emb.parameters()) +
#             list(self.norm.parameters()) +
#             [p for blk in self.layers for p in blk.parameters()]
#         )
#         beta_params = [blk.sqrt_beta for blk in self.layers]
#         beta_ids = set(map(id, beta_params))
#         other_params = [p for p in params if id(p) not in beta_ids]
#
#         self.optimizer = torch.optim.Adam([
#             {'params': other_params},
#             {'params': beta_params, 'lr': self.lRate * 0.1}
#         ], lr=self.lRate)
#
#     def forward(self, seq):
#         # seq: (batch, seq_len)
#         if isinstance(seq, np.ndarray):
#             seq = torch.tensor(seq, device=self.item_emb.weight.device)
#
#         # Padding mask: True for positions to mask
#         key_padding_mask = seq.eq(self.item_emb.padding_idx)
#
#         bsz = seq.size(0)
#         pos_idx = torch.arange(self.seq_len, device=seq.device).unsqueeze(0).expand(bsz, -1)
#
#         X = self.item_emb(seq) + self.pos_emb(pos_idx)
#         X = self.norm(self.dropout(X))
#         X = X.permute(1, 0, 2)  # (seq_len, batch, d_model)
#
#         for blk in self.layers:
#             X = blk(X, key_padding_mask=key_padding_mask)
#
#         X = X.permute(1, 0, 2)  # (batch, seq_len, d_model)
#         logits = X @ self.item_emb.weight.t()
#         return logits
#
#     def calculate_loss(self, seq, y, neg_idx=None, pos_unused=None):
#         logits = self.forward(seq)
#         B, L, C = logits.shape
#         logits_flat = logits.reshape(-1, C)
#         if isinstance(y, np.ndarray):
#             y = torch.tensor(y, device=logits.device)
#         y_flat = y.reshape(-1).long()
#         return F.cross_entropy(logits_flat, y_flat, ignore_index=self.item_emb.padding_idx)
#
#     def train(self):
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         # Move modules to device
#         self.item_emb.to(device)
#         self.pos_emb.to(device)
#         self.dropout.to(device)
#         self.norm.to(device)
#         for i, blk in enumerate(self.layers):
#             self.layers[i] = blk.to(device)
#
#         for epoch in range(self.maxEpoch):
#             print(f"Training Model... Epoch {epoch+1}/{self.maxEpoch}")
#             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.seq_len)):
#                 seq, pos, y, neg_idx, seq_len = batch
#                 seq = torch.tensor(seq, device=device)
#                 y = torch.tensor(y, device=device)
#
#                 loss = self.calculate_loss(seq, y, neg_idx, pos)
#                 reg = self.reg * l2_reg_loss(self.reg, self.item_emb.weight)
#                 batch_loss = loss + reg
#
#                 self.optimizer.zero_grad()
#                 batch_loss.backward()
#                 self.optimizer.step()
#
#                 if n % 50 == 0:
#                     print(f"Batch {n} loss={batch_loss.item():.4f}")
#
#             self.fast_evaluation(epoch)
#
#     def predict(self, seq, pos=None, seq_len=None, user_ids=None):
#         # Switch to eval mode for inference
#         self.dropout.eval()
#         self.norm.eval()
#         for blk in self.layers:
#             blk.eval()
#         with torch.no_grad():
#             if isinstance(seq, np.ndarray):
#                 seq = torch.tensor(seq, device=self.item_emb.weight.device)
#             logits = self.forward(seq)
#             last = logits[:, -1, :]
#         # Restore train mode
#         self.dropout.train()
#         self.norm.train()
#         for blk in self.layers:
#             blk.train()
#         return last.cpu().numpy()
#
#     def recommend(self, users, k=10, device='cuda'):
#         # Eval mode
#         self.dropout.eval()
#         self.norm.eval()
#         for blk in self.layers:
#             blk.eval()
#         seqs = self.test_set._user_seq
#         seq_t = torch.tensor(seqs, device=self.item_emb.weight.device)
#         scores = self.predict(seq_t)
#         topk = np.argsort(scores, axis=1)[:, ::-1][:, :k]
#         # Restore train mode
#         self.dropout.train()
#         self.norm.train()
#         for blk in self.layers:
#             blk.train()
#         return {u: topk[i].tolist() for i, u in enumerate(users)}