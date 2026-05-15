import torch
import torch.nn as nn
import torch.nn.functional as F

class HypergraphAdapter(nn.Module):

    def __init__(self,
                 emb_dim: int,
                 m_edges: int = 16,
                 tau: float = 0.25,
                 gamma: float = 1.0,
                 top_k: int = 0
                 ):
        super().__init__()

        self.emb_dim = emb_dim
        self.m_edges = m_edges
        self.tau = tau
        self.gamma = gamma
        self.top_k = top_k

        self.Wf    = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wnode = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wseq  = nn.Parameter(torch.empty(emb_dim, emb_dim))

        self.anchors = nn.Parameter(torch.empty(m_edges, emb_dim))

        self.edge_logits = nn.Parameter(torch.zeros(m_edges))

        self.proj  = nn.Linear(emb_dim, emb_dim)

        for w in (self.Wf, self.Wnode, self.Wseq, self.anchors):
            nn.init.xavier_uniform_(w if w is not self.edge_logits else torch.empty(1,))

    @staticmethod
    def _masked_zero(x: torch.Tensor, mask: torch.Tensor):
        if mask is None:
            return x
        return x.masked_fill(mask.unsqueeze(-1), 0.0)

    def _structure_build(self, X_seq, G_init, mask):
        B, L, d = X_seq.shape
        M = self.m_edges

        F_aff = torch.tanh(G_init @ self.Wf @ X_seq.transpose(1, 2))  # (B,L,L)
        L_mid = torch.tanh(G_init @ self.Wnode + F_aff @ X_seq @ self.Wseq)  # (B,L,d)

        A = F.normalize(self.anchors, p=2, dim=-1)                 # (M,d)
        Lm = F.normalize(L_mid, p=2, dim=-1)                       # (B,L,d)
        Gm = F.normalize(G_init, p=2, dim=-1)                      # (B,L,d)

        S_ref  = torch.matmul(Lm, A.t()) / self.tau                # (B,L,M)
        S_base = torch.matmul(Gm, A.t()) / self.tau                # (B,L,M)

        H = torch.sigmoid(self.gamma * (S_ref - S_base))           # (B,L,M)

        if mask is not None:
            H = H.masked_fill(mask.unsqueeze(-1), 0.0)

        w = F.softplus(self.edge_logits) + 1e-6                    # (M,)

        if self.top_k and self.top_k < M:
            topk = torch.topk(H, k=self.top_k, dim=-1).indices     # (B,L,top_k)
            keep = torch.zeros_like(H, dtype=torch.bool)           # (B,L,M)
            keep.scatter_(-1, topk, True)
            H = H * keep.float()

        return H, w

    def _hypergraph_encode(self, X: torch.Tensor, H: torch.Tensor, w: torch.Tensor):
        B, L, d = X.shape
        M = H.shape[-1]
        eps = 1e-6


        De = H.sum(dim=1).clamp_min(eps)                           # (B,M)
        De_inv = (1.0 / De).unsqueeze(-1)                          # (B,M,1)

        w_b = w.view(1, 1, M)                                      # (1,1,M)
        Dv = (H * w_b).sum(dim=2).clamp_min(eps)                    # (B,L)
        Dv_inv_sqrt = (1.0 / torch.sqrt(Dv)).unsqueeze(-1)         # (B,L,1)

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
        B, L, d = X_seq.shape

        W0 = torch.ones((B, L, L), device=X_seq.device)
        deg = W0.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        A0  = W0 / torch.sqrt(deg * deg.transpose(1, 2))
        E0  = A0 @ X_seq + X_seq
        G_init = F.layer_norm(E0, E0.shape[-1:])                    # (B,L,d)

        H, w = self._structure_build(X_seq, G_init, mask)           # (B,L,M), (M,)

        G_final = self._hypergraph_encode(X_seq, H, w)              # (B,L,d)

        P_seq = self.proj(X_seq)                                    # (B,L,d)

        return G_final, P_seq, H, G_init