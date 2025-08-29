import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SetAdapter(nn.Module):
    """
    集合适配器（Set-Transformer风格）：
      1) PMA: seeds(可学习) 作为 Query，从 tokens(X_seq) 抽取 M 个集合摘要
      2) Broadcast: tokens 作为 Query，从 seeds 摘要取上下文，得到 per-token 集合增强
      3) 输出与输入同形状的 G_final，并返回 token->seed 注意力 H_set 作为“集合结构”
    """

    def __init__(self,
                 emb_dim: int,
                 n_seeds: int = 16,
                 n_heads: int = 2,
                 drop_rate: float = 0.1,
                 top_k: int = 0,             # token->seed 注意力的稀疏化（0 表示不稀疏）
                 ):
        super().__init__()
        self.d = emb_dim
        self.m = n_seeds
        self.h = n_heads
        self.top_k = top_k

        # --- PMA: seeds 作为 Query，从 tokens 聚合 ---
        self.seeds = nn.Parameter(torch.empty(self.m, self.d))
        nn.init.xavier_uniform_(self.seeds)

        # 使用官方 MultiheadAttention 做 PMA（batch_first=True 省事）
        self.pma_attn = nn.MultiheadAttention(self.d, self.h, dropout=drop_rate, batch_first=True)
        self.pma_ln_q = nn.LayerNorm(self.d)
        self.pma_ln_o = nn.LayerNorm(self.d)
        self.pma_ffn  = nn.Sequential(
            nn.Linear(self.d, self.d*4), nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.d*4, self.d)
        )

        # --- Broadcast: tokens 作为 Query，从 seeds 摘要回注 ---
        # 自己实现单头注意力（便于拿到权重做 top-k 稀疏化）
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

        # 序列 teacher 投影（保持与之前一致，用于 KL(P||G)）
        self.proj = nn.Linear(self.d, self.d)

        # 注入强度（可学习 gating）
        self.g_alpha = nn.Parameter(torch.tensor(-0.5))  # sigmoid 后 ~0.38 起步

        self.dropout = nn.Dropout(drop_rate)

    @staticmethod
    def _apply_key_padding_mask(scores: torch.Tensor, key_padding_mask: torch.Tensor):
        # scores: (B, Lq, Lk), mask: (B, Lk) True=padding
        if key_padding_mask is None:
            return scores
        return scores.masked_fill(key_padding_mask.unsqueeze(1), float('-inf'))

    def _broadcast(self, X: torch.Tensor, S: torch.Tensor, token_mask: torch.Tensor = None, top_k: int = 0):
        """
        tokens->seeds 注意力，把集合摘要 S 回注到每个 token。
        X: (B,L,d), S: (B,M,d), token_mask: (B,L) True=padding
        返回：
          msg: (B,L,d)   per-token 集合消息
          H:   (B,L,M)   token->seed 注意力（softmax 后）
        """
        B, L, d = X.shape
        M = S.shape[1]
        Q = self.brd_q(self.brd_ln_i(X))      # (B,L,d)
        K = self.brd_k(S)                     # (B,M,d)
        V = self.brd_v(S)                     # (B,M,d)

        scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(d)  # (B,L,M)
        # seeds 没有 padding；如果 token 有 padding，则在输出阶段置零
        H = torch.softmax(scores, dim=-1)                           # (B,L,M)

        # 稀疏化（可选）
        if top_k and top_k < M:
            top_idx = torch.topk(H, k=top_k, dim=-1).indices        # (B,L,k)
            keep = torch.zeros_like(H, dtype=torch.bool)            # (B,L,M)
            keep.scatter_(-1, top_idx, True)
            H = H * keep.float()
            H = H / (H.sum(dim=-1, keepdim=True).clamp_min(1e-9))   # 重新归一化

        msg = torch.matmul(H, V)   # (B,L,d)
        if token_mask is not None:
            msg = msg.masked_fill(token_mask.unsqueeze(-1), 0.0)    # padding 置零

        return msg, H

    def forward(self, X_seq: torch.Tensor, mask: torch.Tensor):
        """
        X_seq: (B,L,d)  序列编码器输出
        mask : (B,L)    True=padding
        返回:
          G_final: (B,L,d)   集合增强的表征（可加到 seq_emb 上）
          P_seq  : (B,L,d)   teacher 投影（用于 KL）
          H_set  : (B,L,M)   token->seed 的注意力（集合结构）
          G_init : (B,L,d)   初始 set 表征（这里简单用 LN(X_seq)）
        """
        B, L, d = X_seq.shape
        device = X_seq.device

        # --- 初始 set 表征 ---
        G_init = F.layer_norm(X_seq, X_seq.shape[-1:])  # 不引入任何顺序结构

        # --- PMA: seeds 从 tokens 聚合集合摘要 ---
        # 组装 batch 维 seeds 作为 Query
        S0 = self.seeds.unsqueeze(0).expand(B, -1, -1).to(device)    # (B,M,d)
        S_q = self.pma_ln_q(S0)
        X_kv = X_seq                                                 # (B,L,d)
        # key_padding_mask: True=padding
        S_out, _ = self.pma_attn(query=S_q, key=X_kv, value=X_kv,
                                  key_padding_mask=mask, need_weights=False)  # (B,M,d)
        S_out = self.pma_ln_o(S0 + self.dropout(S_out))              # pre-norm 残差
        S_out = S_out + self.dropout(self.pma_ffn(S_out))            # FFN 残差
        S_out = F.layer_norm(S_out, S_out.shape[-1:])

        # --- Broadcast: tokens 从 seeds 摘要取上下文 ---
        msg, H_set = self._broadcast(X_seq, S_out, token_mask=mask, top_k=self.top_k)

        # 残差 + FFN
        Y = self.brd_ln_o(X_seq + self.dropout(msg))
        Y = Y + self.dropout(self.brd_ffn(Y))
        G_final = F.layer_norm(Y, Y.shape[-1:])

        # 可学习 gating（叠加到外部 λ 时更稳）
        alpha = torch.sigmoid(self.g_alpha)
        G_final = alpha * G_final

        # 序列 teacher 投影
        P_seq = self.proj(X_seq)

        return G_final, P_seq, H_set, G_init