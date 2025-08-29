#超图
# model/sequential/HypergraphAdapter.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class HypergraphAdapter(nn.Module):
    """
    将 GraphAdapter 替换为超图版本：
      - 先用序列和初始图嵌入得到中间特征 L_mid
      - 与 M 个可学习超边锚点 A 做相似度，得到软关联 H (B,L,M)
      - 超图卷积: Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2} X + residual
      - 单向 KL: 让序列投影 P_seq 作为 teacher，超图嵌入 G_final 作为 student
    """

    def __init__(self,
                 emb_dim: int,
                 m_edges: int = 16,     # 超边个数 M
                 tau: float = 0.25,     # 温度
                 gamma: float = 1.0,    # H 的差分缩放
                 top_k: int = 0         # 可选稀疏化：每个点只保留 top-k 超边
                 ):
        super().__init__()

        self.emb_dim = emb_dim
        self.m_edges = m_edges
        self.tau = tau
        self.gamma = gamma
        self.top_k = top_k

        # inner denoising 的三个权重（与 GraphAdapter 对齐）
        self.Wf    = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wnode = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wseq  = nn.Parameter(torch.empty(emb_dim, emb_dim))

        # 可学习的超边锚点（原型）A: (M, d)
        self.anchors = nn.Parameter(torch.empty(m_edges, emb_dim))

        # 超边权重 W_e（对角，使用 softplus 保正）
        self.edge_logits = nn.Parameter(torch.zeros(m_edges))

        # 序列投影（teacher）
        self.proj  = nn.Linear(emb_dim, emb_dim)

        # 初始化
        for w in (self.Wf, self.Wnode, self.Wseq, self.anchors):
            nn.init.xavier_uniform_(w if w is not self.edge_logits else torch.empty(1,))

    @staticmethod
    def _masked_zero(x: torch.Tensor, mask: torch.Tensor):
        # mask: (B, L) True 表示 padding；将对应位置置 0
        if mask is None:
            return x
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    def _structure_build(self, X_seq, G_init, mask):
        """
        生成软超图关联矩阵 H (B,L,M)，以及超边权重 w_e (M,)
        做法：用 L_mid/G_init 与锚点 A 的归一化余弦相似度，
             序列作为参考，构造差分 logits，并过 sigmoid 得到 [0,1] 归属。
        """
        B, L, d = X_seq.shape
        M = self.m_edges

        # 中间融合特征（复用你原来的思路）
        F_aff = torch.tanh(G_init @ self.Wf @ X_seq.transpose(1, 2))  # (B,L,L)
        L_mid = torch.tanh(G_init @ self.Wnode + F_aff @ X_seq @ self.Wseq)  # (B,L,d)

        # 归一化
        A = F.normalize(self.anchors, p=2, dim=-1)                 # (M,d)
        Lm = F.normalize(L_mid, p=2, dim=-1)                       # (B,L,d)
        Gm = F.normalize(G_init, p=2, dim=-1)                      # (B,L,d)

        # 与锚点的相似度（温度缩放）
        # S_ref: 序列参考相似度；S_base: 基线（当前图）相似度
        S_ref  = torch.matmul(Lm, A.t()) / self.tau                # (B,L,M)
        S_base = torch.matmul(Gm, A.t()) / self.tau                # (B,L,M)

        # 差分 -> 归属
        # 用 sigmoid( gamma * (S_ref - S_base) )，值域 [0,1]
        H = torch.sigmoid(self.gamma * (S_ref - S_base))           # (B,L,M)

        # mask 掉 padding 节点
        if mask is not None:
            H = H.masked_fill(mask.unsqueeze(-1), 0.0)

        # 超边权重
        w = F.softplus(self.edge_logits) + 1e-6                    # (M,)

        # 可选稀疏化：每个点只保留 top-k 超边
        if self.top_k and self.top_k < M:
            topk = torch.topk(H, k=self.top_k, dim=-1).indices     # (B,L,top_k)
            keep = torch.zeros_like(H, dtype=torch.bool)           # (B,L,M)
            keep.scatter_(-1, topk, True)
            H = H * keep.float()

        return H, w

    def _hypergraph_encode(self, X: torch.Tensor, H: torch.Tensor, w: torch.Tensor):
        """
        计算 Y = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2} X
        并加 residual + LayerNorm，返回 G_final
        - X: (B,L,d)
        - H: (B,L,M)
        - w: (M,)
        """
        B, L, d = X.shape
        M = H.shape[-1]
        eps = 1e-6

        # 度矩阵（对角，下面用元素乘实现）
        # D_e (B,M): 超边度 = sum_v H_{v,e}
        De = H.sum(dim=1).clamp_min(eps)                           # (B,M)
        De_inv = (1.0 / De).unsqueeze(-1)                          # (B,M,1)

        # D_v (B,L): 点度 = sum_e H_{v,e} * w_e
        w_b = w.view(1, 1, M)                                      # (1,1,M)
        Dv = (H * w_b).sum(dim=2).clamp_min(eps)                    # (B,L)
        Dv_inv_sqrt = (1.0 / torch.sqrt(Dv)).unsqueeze(-1)         # (B,L,1)

        # 连乘法：避免构造 L×L 的 A_HG
        X_tilde = X * Dv_inv_sqrt                                  # (B,L,d)
        Z = torch.bmm(H.transpose(1, 2), X_tilde)                   # (B,M,d) = H^T X~
        Z = Z * De_inv                                              # (B,M,d) = De^{-1} Z
        Z = Z * w.view(1, M, 1)                                     # (B,M,d) = W Z
        Y = torch.bmm(H, Z)                                         # (B,L,d) = H Z
        Y = Y * Dv_inv_sqrt                                         # (B,L,d) = Dv^{-1/2} Y

        E_item = Y + X                                              # residual
        G_final = F.layer_norm(E_item, E_item.shape[-1:])
        return G_final

    def forward(self, X_seq: torch.Tensor, mask: torch.Tensor):
        """
        - X_seq: (B,L,d) 序列编码器输出
        - mask:  (B,L)   True 为 padding
        """
        B, L, d = X_seq.shape

        # 初始图嵌入：复用你的 GraphEncoder 逻辑（全 1 邻接）
        W0 = torch.ones((B, L, L), device=X_seq.device)
        # 简化地把 graph_encode 写在此处（等价于用 A=W0 的一层 GCN）
        deg = W0.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        A0  = W0 / torch.sqrt(deg * deg.transpose(1, 2))
        E0  = A0 @ X_seq + X_seq
        G_init = F.layer_norm(E0, E0.shape[-1:])                    # (B,L,d)

        # 结构构建：序列单向指导 -> H
        H, w = self._structure_build(X_seq, G_init, mask)           # (B,L,M), (M,)

        # 超图编码
        G_final = self._hypergraph_encode(X_seq, H, w)              # (B,L,d)

        # 序列 teacher 投影
        P_seq = self.proj(X_seq)                                    # (B,L,d)

        return G_final, P_seq, H, G_init