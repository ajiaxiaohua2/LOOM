import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAdapter(nn.Module):
    """
    GraphAdapter implements the Inner Semantic Structure Denoising and
    Graph Encoding steps of LOOM4SR. It takes a sequence embedding X_seq
    and an initial graph embedding X_node (G_init), computes an adaptive
    edge weight matrix W, and then re-encodes the graph to produce G_final.
    It also projects the sequence embedding for outer KL alignment.
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        # parameters for inner denoising
        self.Wf    = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wnode = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.Wseq  = nn.Parameter(torch.empty(emb_dim, emb_dim))
        # projection for outer KL alignment
        self.proj  = nn.Linear(emb_dim, emb_dim)

        # weight initialization
        for w in (self.Wf, self.Wnode, self.Wseq):
            nn.init.xavier_uniform_(w)

    def structure_denoise(self, X_seq, G_init, mask):
        F_aff = torch.tanh(
            G_init @ self.Wf @ X_seq.transpose(1, 2)
        )  # (B,L,L), G_init @ Wf @ X_seq^T

        L_mid = torch.tanh(
            G_init @ self.Wnode
            + F_aff @ X_seq @ self.Wseq
        )  # (B,L,d)

        #    cos_r = cos(L_mid, X_seq), cos_x = cos(X_seq, X_seq)
        cos_r = (
                F.normalize(L_mid, p=2, dim=-1)
                @ F.normalize(G_init, p=2, dim=-1).transpose(1, 2)
        )
        cos_x = (
                F.normalize(G_init, p=2, dim=-1)
                @ F.normalize(G_init, p=2, dim=-1).transpose(1, 2)
        )
        W = torch.sigmoid(cos_r - cos_x)
        pad2 = mask.unsqueeze(1) | mask.unsqueeze(2)
        return W.masked_fill(pad2, 0.0)

    def graph_encode(self,
                     X: torch.Tensor,
                     W: torch.Tensor
                     ) -> torch.Tensor:
        """
        Graph Encoding via one‐layer GCN with residual:
          A = normalize(W)
          E = A @ X + X        # raw graph embedding G_init
          G = LayerNorm(E)     # final graph embedding
        """
        deg = W.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        A   = W / torch.sqrt(deg * deg.transpose(1, 2))

        E_item = A @ X + X       # (B, L, d)
        G_final = F.layer_norm(E_item, E_item.shape[-1:])

        return G_final

    def forward(self, X_seq, mask):
        B, L, d = X_seq.shape

        W0 = torch.ones((B, L, L), device=X_seq.device)
        G_init = self.graph_encode(X_seq, W0)  # GraphEncoder on seq

        W = self.structure_denoise(X_seq, G_init, mask)

        G_final = self.graph_encode(X_seq, W)

        P_seq = self.proj(X_seq)

        return G_final, P_seq, W, G_init

