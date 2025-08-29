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
        # 1) 用序列和当前图嵌入算亲和
        F_aff = torch.tanh(
            G_init @ self.Wf @ X_seq.transpose(1, 2)
        )  # (B,L,L), G_init @ Wf @ X_seq^T

        # 2) 生成中间融合特征 L_mid
        L_mid = torch.tanh(
            G_init @ self.Wnode
            + F_aff @ X_seq @ self.Wseq
        )  # (B,L,d)

        # 3) 用序列作为参考，计算最终图边权
        #    cos_r = cos(L_mid, X_seq), cos_x = cos(X_seq, X_seq)
        # 用 G_init 而非 X_seq 作为参考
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

        # 1) 初始图嵌入：可以用全连1权，或已有图卷积结果
        W0 = torch.ones((B, L, L), device=X_seq.device)
        G_init = self.graph_encode(X_seq, W0)  # GraphEncoder on seq

        # 2) 结构去噪：用 G_init 作为主角，X_seq 作为参考
        W = self.structure_denoise(X_seq, G_init, mask)

        # 3) 最终图嵌入
        G_final = self.graph_encode(X_seq, W)

        # 4) 序列投影仅作参考
        P_seq = self.proj(X_seq)

        return G_final, P_seq, W, G_init

# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# #
# # class GraphAdapter(nn.Module):
# #     """
# #     GraphAdapter 实现 LOOM4SR 中的结构去噪和图编码。
# #     本版本仅支持“基于共现阈值”的稀疏图。
# #     """
# #
# #     def __init__(self,
# #                  emb_dim: int,
# #                  cooc_thresh: float = 0.6):
# #         super().__init__()
# #         # 内部去噪参数
# #         self.Wf    = nn.Parameter(torch.empty(emb_dim, emb_dim))
# #         self.Wnode = nn.Parameter(torch.empty(emb_dim, emb_dim))
# #         self.Wseq  = nn.Parameter(torch.empty(emb_dim, emb_dim))
# #         # 序列投影（用于 KL 对齐）
# #         self.proj  = nn.Linear(emb_dim, emb_dim)
# #         # 共现阈值
# #         self.cooc_thresh = cooc_thresh
# #
# #         # 参数初始化
# #         for w in (self.Wf, self.Wnode, self.Wseq):
# #             nn.init.xavier_uniform_(w)
# #
# #     def build_initial_graph(self,
# #                             X_seq: torch.Tensor,
# #                             mask: torch.BoolTensor
# #                            ) -> torch.Tensor:
# #         """
# #         基于序列嵌入两两余弦相似度 > cooc_thresh 构建初始邻接矩阵 W0。
# #         mask: (B, L) bool，True 表示 padding，需要在 (B,L,L) 上屏蔽。
# #         返回 W0: (B, L, L) float，padding 位置为 0。
# #         """
# #         B, L, _ = X_seq.shape
# #         # 归一化序列嵌入
# #         Xn = F.normalize(X_seq, dim=-1)                 # (B, L, d)
# #         # 计算余弦相似度
# #         cos_sim = Xn @ Xn.transpose(1, 2)               # (B, L, L)
# #         # 阈值化
# #         W0 = (cos_sim > self.cooc_thresh).float()       # (B, L, L)
# #
# #         # 屏蔽 padding
# #         pad_mask = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B, L, L)
# #         W0 = W0.masked_fill(pad_mask, 0.0)
# #         return W0
# #
# #     def structure_denoise(self,
# #                           X_seq: torch.Tensor,
# #                           G_init: torch.Tensor,
# #                           mask: torch.BoolTensor
# #                          ) -> torch.Tensor:
# #         # 1) 亲和度 F_aff
# #         F_aff = torch.tanh(
# #             G_init @ self.Wf @ X_seq.transpose(1, 2)
# #         )  # (B,L,L)
# #         # 2) 中间融合 L_mid
# #         L_mid = torch.tanh(
# #             G_init @ self.Wnode
# #             + F_aff @ X_seq @ self.Wseq
# #         )  # (B,L,d)
# #         # 3) 计算稀疏图 W
# #         cos_r = (
# #             F.normalize(L_mid, p=2, dim=-1)
# #             @ F.normalize(G_init, p=2, dim=-1).transpose(1, 2)
# #         )
# #         cos_x = (
# #             F.normalize(G_init, p=2, dim=-1)
# #             @ F.normalize(G_init, p=2, dim=-1).transpose(1, 2)
# #         )
# #         W = torch.sigmoid(cos_r - cos_x)  # (B,L,L)
# #         pad2 = mask.unsqueeze(1) | mask.unsqueeze(2)
# #         return W.masked_fill(pad2, 0.0)
# #
# #     def graph_encode(self,
# #                      X: torch.Tensor,
# #                      W: torch.Tensor
# #                     ) -> torch.Tensor:
# #         """
# #         一层 GCN + 残差 + LayerNorm。
# #         A = W / sqrt(D_i * D_j)
# #         E = A @ X + X
# #         G = LayerNorm(E)
# #         """
# #         deg = W.sum(dim=-1, keepdim=True).clamp_min(1e-6)
# #         A   = W / torch.sqrt(deg * deg.transpose(1, 2))
# #         E   = A @ X + X
# #         G   = F.layer_norm(E, E.shape[-1:])
# #         return G
# #
# #     def forward(self,
# #                 X_seq: torch.Tensor,
# #                 mask: torch.BoolTensor
# #                ):
# #         """
# #         输入：
# #           X_seq: (B,L,d) 序列嵌入
# #           mask:  (B,L) bool，True 表示 padding
# #         输出：
# #           G_final: (B,L,d) 最终图增强嵌入
# #           P_seq:   (B,L,d) 序列投影用于 KL 对齐
# #           W:       (B,L,L) 结构去噪后边权
# #           G_init:  (B,L,d) 初始图编码结果
# #         """
# #         # 1) 构建初始稀疏图
# #         W0     = self.build_initial_graph(X_seq, mask)
# #         G_init = self.graph_encode(X_seq, W0)
# #
# #         # 2) 结构去噪
# #         W      = self.structure_denoise(X_seq, G_init, mask)
# #
# #         # 3) 最终图编码
# #         G_final= self.graph_encode(X_seq, W)
# #
# #         # 4) 序列投影
# #         P_seq  = self.proj(X_seq)
# #
# #         return G_final, P_seq, W, G_init
#
# # model/sequential/GraphAdapter.py
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# class GraphAdapter(nn.Module):
#     """
#     GraphAdapter 实现属性相似度稀疏图 + 结构去噪 + 图编码。
#     初始图只在属性嵌入两两余弦 > attr_thresh 时连边。
#     """
#
#     def __init__(self,
#                  emb_dim: int,
#                  attr_thresh: float = 0.7):
#         super().__init__()
#         # 1) 结构去噪参数
#         self.Wf    = nn.Parameter(torch.empty(emb_dim, emb_dim))
#         self.Wnode = nn.Parameter(torch.empty(emb_dim, emb_dim))
#         self.Wseq  = nn.Parameter(torch.empty(emb_dim, emb_dim))
#         # 2) 序列投影（用于 KL 对齐）
#         self.proj  = nn.Linear(emb_dim, emb_dim)
#         # 3) 属性相似度阈值
#         self.attr_thresh = attr_thresh
#
#         # 权重初始化
#         for w in (self.Wf, self.Wnode, self.Wseq):
#             nn.init.xavier_uniform_(w)
#
#     def build_initial_graph(self,
#                             X_seq: torch.Tensor,
#                             mask:  torch.BoolTensor,
#                             X_attr: torch.Tensor
#                            ) -> torch.Tensor:
#         """
#         基于属性相似度构建初始图 W0：
#         X_attr: (B, L, d_attr)
#         mask:   (B, L) bool，True 表示 padding
#         返回 W0 (B, L, L)
#         """
#         # 计算属性余弦相似度
#         A = F.normalize(X_attr, dim=-1) @ F.normalize(X_attr, dim=-1).transpose(1,2)  # (B,L,L)
#         W0 = (A > self.attr_thresh).float()
#
#         # 屏蔽 padding
#         pad = mask.unsqueeze(1) | mask.unsqueeze(2)  # (B,L,L)
#         W0 = W0.masked_fill(pad, 0.0)
#         return W0
#
#     def structure_denoise(self,
#                           X_seq: torch.Tensor,
#                           G_init: torch.Tensor,
#                           mask:   torch.BoolTensor
#                          ) -> torch.Tensor:
#         """
#         Inner Semantic Structure Denoising
#         """
#         # 1) 亲和度 F_aff
#         F_aff = torch.tanh(G_init @ self.Wf @ X_seq.transpose(1,2))  # (B,L,L)
#         # 2) 中间融合 L_mid
#         L_mid = torch.tanh(G_init @ self.Wnode + F_aff @ X_seq @ self.Wseq)  # (B,L,d)
#         # 3) 计算新边权
#         cos_r = F.normalize(L_mid, dim=-1) @ F.normalize(G_init, dim=-1).transpose(1,2)
#         cos_x = F.normalize(G_init, dim=-1) @ F.normalize(G_init, dim=-1).transpose(1,2)
#         W = torch.sigmoid(cos_r - cos_x)
#         # 屏蔽 padding
#         pad2 = mask.unsqueeze(1) | mask.unsqueeze(2)
#         return W.masked_fill(pad2, 0.0)
#
#     def graph_encode(self,
#                      X: torch.Tensor,
#                      W: torch.Tensor
#                     ) -> torch.Tensor:
#         """
#         Graph Encoding via one‐layer GCN + residual + LayerNorm:
#           A = W / sqrt(deg_i * deg_j)
#           E = A @ X + X
#           G = LayerNorm(E)
#         """
#         deg = W.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B,L,1)
#         A   = W / torch.sqrt(deg * deg.transpose(1,2))    # (B,L,L)
#         E   = A @ X + X                                   # (B,L,d)
#         G   = F.layer_norm(E, E.shape[-1:])
#         return G
#
#     def forward(self,
#                 X_seq: torch.Tensor,
#                 mask:   torch.BoolTensor,
#                 X_attr: torch.Tensor
#                ):
#         """
#         输入：
#           X_seq:  (B,L,d) 序列嵌入
#           mask:   (B,L) bool，True 表示 padding
#           X_attr: (B,L,d) 属性嵌入
#         输出：
#           G_final: (B,L,d)
#           P_seq:   (B,L,d)
#           W:       (B,L,L)
#           G_init:  (B,L,d)
#         """
#         # 1) 初始属性相似度图
#         W0     = self.build_initial_graph(X_seq, mask, X_attr)
#         G_init = self.graph_encode(X_seq, W0)
#
#         # 2) 结构去噪
#         W      = self.structure_denoise(X_seq, G_init, mask)
#
#         # 3) 最终图编码
#         G_final= self.graph_encode(X_seq, W)
#
#         # 4) 序列投影
#         P_seq  = self.proj(X_seq)
#
#         return G_final, P_seq, W, G_init
#
