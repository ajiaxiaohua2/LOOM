import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SetAdapter(nn.Module):

    def __init__(self,
                 emb_dim: int,
                 n_seeds: int = 16,
                 n_heads: int = 2,
                 drop_rate: float = 0.1,
                 top_k: int = 0,
                 ):
        super().__init__()
        self.d = emb_dim
        self.m = n_seeds
        self.h = n_heads
        self.top_k = top_k

        self.seeds = nn.Parameter(torch.empty(self.m, self.d))
        nn.init.xavier_uniform_(self.seeds)

        self.pma_attn = nn.MultiheadAttention(self.d, self.h, dropout=drop_rate, batch_first=True)
        self.pma_ln_q = nn.LayerNorm(self.d)
        self.pma_ln_o = nn.LayerNorm(self.d)
        self.pma_ffn  = nn.Sequential(
            nn.Linear(self.d, self.d*4), nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.d*4, self.d)
        )

        self.brd_q = nn.Linear(self.d, self.d, bias=False)
        self.brd_k = nn.Linear(self.d, self.d, bias=False)
        self.brd_v = nn.Linear(self.d, self.d, bias=False)
        self.brd_ln_i = nn.LayerNorm(self.d)
        self.brd_ln_o = nn.LayerNorm(self.d)
        self.brd_ffn  = nn.Sequential(
            nn.Linear(self.d, self.d*4), nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.d*4, self.d)
        )

        self.proj = nn.Linear(self.d, self.d)

        self.g_alpha = nn.Parameter(torch.tensor(-0.5))  # sigmoid 后 ~0.38 起步

        self.dropout = nn.Dropout(drop_rate)

    @staticmethod
    def _apply_key_padding_mask(scores: torch.Tensor, key_padding_mask: torch.Tensor):
        # scores: (B, Lq, Lk), mask: (B, Lk) True=padding
        if key_padding_mask is None:
            return scores
        return scores.masked_fill(key_padding_mask.unsqueeze(1), float('-inf'))

    def _broadcast(self, X: torch.Tensor, S: torch.Tensor, token_mask: torch.Tensor = None, top_k: int = 0):
        B, L, d = X.shape
        M = S.shape[1]
        Q = self.brd_q(self.brd_ln_i(X))      # (B,L,d)
        K = self.brd_k(S)                     # (B,M,d)
        V = self.brd_v(S)                     # (B,M,d)

        scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(d)  # (B,L,M)
        H = torch.softmax(scores, dim=-1)                           # (B,L,M)

        if top_k and top_k < M:
            top_idx = torch.topk(H, k=top_k, dim=-1).indices        # (B,L,k)
            keep = torch.zeros_like(H, dtype=torch.bool)            # (B,L,M)
            keep.scatter_(-1, top_idx, True)
            H = H * keep.float()
            H = H / (H.sum(dim=-1, keepdim=True).clamp_min(1e-9))

        msg = torch.matmul(H, V)   # (B,L,d)
        if token_mask is not None:
            msg = msg.masked_fill(token_mask.unsqueeze(-1), 0.0)

        return msg, H

    def forward(self, X_seq: torch.Tensor, mask: torch.Tensor):
        B, L, d = X_seq.shape
        device = X_seq.device

        G_init = F.layer_norm(X_seq, X_seq.shape[-1:])

        S0 = self.seeds.unsqueeze(0).expand(B, -1, -1).to(device)    # (B,M,d)
        S_q = self.pma_ln_q(S0)
        X_kv = X_seq                                                 # (B,L,d)
        # key_padding_mask: True=padding
        S_out, _ = self.pma_attn(query=S_q, key=X_kv, value=X_kv,
                                  key_padding_mask=mask, need_weights=False)  # (B,M,d)
        S_out = self.pma_ln_o(S0 + self.dropout(S_out))              # pre-norm
        S_out = S_out + self.dropout(self.pma_ffn(S_out))            # FFN
        S_out = F.layer_norm(S_out, S_out.shape[-1:])
        msg, H_set = self._broadcast(X_seq, S_out, token_mask=mask, top_k=self.top_k)
        Y = self.brd_ln_o(X_seq + self.dropout(msg))
        Y = Y + self.dropout(self.brd_ffn(Y))
        G_final = F.layer_norm(Y, Y.shape[-1:])
        alpha = torch.sigmoid(self.g_alpha)
        G_final = alpha * G_final
        P_seq = self.proj(X_seq)

        return G_final, P_seq, H_set, G_init