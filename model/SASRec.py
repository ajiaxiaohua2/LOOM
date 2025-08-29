

#
# #
import torch
import torch.nn as nn
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.sampler import next_batch_sequence
from util.structure import PointWiseFeedForward
from util.loss_torch import l2_reg_loss


# Paper: Self-Attentive Sequential Recommendation
# Code Referred: https://github.com/pmixer/SASRec.pytorch/


class SASRec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(SASRec, self).__init__(conf, training_set, test_set)
        args = self.config['SASRec']
        block_num = int(args['n_blocks'])
        drop_rate = float(args['drop_rate'])
        head_num = int(args['n_heads'])
        self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)
        self.rec_loss = torch.nn.BCEWithLogitsLoss()

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            model.train()
            #self.fast_evaluation(epoch)
            for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
                seq, pos, y, neg_idx, _ = batch
                seq_emb = model.forward(seq, pos)
                rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                batch_loss = rec_loss+ l2_reg_loss(self.reg, model.item_emb)
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 50==0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', batch_loss.item())
            model.eval()
            self.fast_evaluation(epoch)

    def calculate_loss(self, seq_emb, y, neg,pos):
        y_emb = self.model.item_emb[y]
        neg_emb = self.model.item_emb[neg]
        pos_logits = (seq_emb * y_emb).sum(dim=-1)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1)
        pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
        indices = np.where(pos != 0)
        loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
        loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
        return loss

    def predict(self,seq, pos,seq_len):
        with torch.no_grad():
            seq_emb = self.model.forward(seq,pos)
            last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
            score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
        return score.cpu().numpy()

    def recommend(self, users, k=10, device='cuda'):
        """
        对一批用户产生 Top-K 推荐。
        users: list of user_id
        k: Top-K
        返回 dict { user_id: [item1, item2, …] }
        """
        self.model.eval()
        recs = {}
        # 假设 self.test_set 能提供用户最后一次交互的序列
        # 你需要在 load_data_set 时把 test_set._user_seq、test_set._user_pos、test_set._seq_len 准备好
        seqs = self.test_set._user_seq  # numpy array [n_users, max_len]
        poses = self.test_set._user_pos  # numpy array [n_users, max_len]
        seq_lens = self.test_set._seq_len  # list of true lengths

        with torch.no_grad():
            # 转成 tensor
            seq_t = torch.LongTensor(seqs).to(device)
            pos_t = torch.LongTensor(poses).to(device)
            # 得到所有用户对所有 item 的分数矩阵 [n_users, item_num]
            scores = self.predict(seq_t, pos_t, seq_lens)
            # 对每行取 Top-K
            topk_idx = np.argsort(scores, axis=1)[:, ::-1][:, :k]

        for idx, u in enumerate(users):
            recs[u] = topk_idx[idx].tolist()
        return recs


class SASRec_Model(nn.Module):
    def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
        super(SASRec_Model, self).__init__()
        self.data = data
        self.emb_size = emb_size
        self.block_num = n_blocks
        self.head_num = n_heads
        self.drop_rate = drop_rate
        self.max_len = max_len
        self._init_model()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num+1, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len+1, self.emb_size)))
        self.attention_layer_norms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layer_norms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()
        self.emb_dropout = torch.nn.Dropout(self.drop_rate)
        self.last_layer_norm = torch.nn.LayerNorm(self.emb_size, eps=1e-8)

        for n in range(self.block_num):
            self.attention_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
            new_attn_layer =  torch.nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate)
            self.attention_layers.append(new_attn_layer)
            self.forward_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
            new_fwd_layer = PointWiseFeedForward(self.emb_size, self.drop_rate)
            self.forward_layers.append(new_fwd_layer)

    def forward(self, seq, pos):
        seq_emb = self.item_emb[seq]
        seq_emb *= self.emb_size ** 0.5
        pos_emb = self.pos_emb[pos]
        seq_emb += pos_emb
        seq_emb = self.emb_dropout(seq_emb)
        timeline_mask = torch.BoolTensor(seq == 0).cuda()
        seq_emb *= ~timeline_mask.unsqueeze(-1)
        tl = seq_emb.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
        for i in range(len(self.attention_layers)):
            seq_emb = torch.transpose(seq_emb, 0, 1)
            #attention_input = seq_emb
            normalized_emb = self.attention_layer_norms[i](seq_emb)
            mha_outputs, _ = self.attention_layers[i](normalized_emb, seq_emb, seq_emb, attn_mask=attention_mask)
            seq_emb = normalized_emb + mha_outputs
            seq_emb = torch.transpose(seq_emb, 0, 1)
            seq_emb = self.forward_layer_norms[i](seq_emb)
            seq_emb = self.forward_layers[i](seq_emb)
            seq_emb *=  ~timeline_mask.unsqueeze(-1)
        seq_emb = self.last_layer_norm(seq_emb)
        return seq_emb
#
# # # # # # #
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# import numpy as np
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from util.structure import PointWiseFeedForward
# from util.loss_torch import l2_reg_loss
# from model.sequential.GraphAdapter import GraphAdapter
#
#
# # Paper: Self-Attentive Sequential Recommendation
# # Code Referred: https://github.com/pmixer/SASRec.pytorch/
#
# class SASRec(SequentialRecommender):
#     def __init__(self, conf, training_set, test_set):
#         super(SASRec, self).__init__(conf, training_set, test_set)
#         args = self.config['SASRec']
#         block_num = int(args['n_blocks'])
#         drop_rate = float(args['drop_rate'])
#         head_num = int(args['n_heads'])
#         self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)
#         self.rec_loss = torch.nn.BCEWithLogitsLoss()
#         self.graph_adapter = GraphAdapter(self.emb_size).cuda()
#         self.beta = float(self.config['SASRec'].get('beta', 0.1))
#
#     def train(self):
#         model = self.model.cuda()
#         # optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
#         optimizer = torch.optim.Adam(
#             list(model.parameters()) + list(self.graph_adapter.parameters()),
#             lr = self.lRate
#         )
#         for epoch in range(self.maxEpoch):
#             model.train()
#             #self.fast_evaluation(epoch)
#             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
#                 seq, pos, y, neg_idx, _ = batch
#                 seq_emb = model.forward(seq, pos)
#                 # rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
#                 # reg_loss = l2_reg_loss(self.reg, model.item_emb)
#
#                 # —— 调用 Adapter 得到图增强表示 ——
#                 mask = torch.BoolTensor(seq == 0).to(seq_emb.device)
#                 G, P, W, G_init = self.graph_adapter(seq_emb, mask)
#                 kl_loss = F.kl_div(
#                     F.log_softmax(G, dim=-1),
#                     F.softmax(P, dim=-1),
#                     reduction='batchmean'
#                 )
#                 # #   # —— 对比学习 (InfoNCE) ——
#                 # #   # 1) 先 L2 归一化
#                 # # z1 = F.normalize(G, dim=-1)  # 图增强表示
#                 # # z2 = F.normalize(P, dim=-1)  # 序列预测表示
#                 # #
#                 # #   # 2) 拉平成 (batch*seq_len, dim)
#                 # # b, L, d = z1.size()
#                 # # z1_flat = z1.view(-1, d)  # [N, d], N=b*L
#                 # # z2_flat = z2.view(-1, d)  # [N, d]
#                 # #
#                 # # # 3) 计算相似度矩阵 / 温度系数
#                 # # tau = float(self.config['SASRec'].get('tau', 0.1))
#                 # # logits = torch.matmul(z1_flat, z2_flat.t()) / tau  # [N, N]
#                 # #
#                 # #   # 4) 构造标签：i 与 i 为正，其他都是负
#                 # # labels = torch.arange(b * L, device=logits.device)
#                 # #
#                 # #   # 5) 交叉熵即 InfoNCE
#                 # # contrastive_loss = F.cross_entropy(logits, labels)
#                 #
#                 # # —— Pairwise L2 距离 loss ——
#                 # b, L, d = G.size()
#                 # G_flat = G.view(-1, d)  # [N, d], N = b*L
#                 # P_flat = P.view(-1, d)
#                 # pairwise = torch.nn.PairwiseDistance(p=2)
#                 # pairwise_loss = pairwise(G_flat, P_flat).mean()
#
#                 # 4) 推荐损失：用 融合后 的 H = seq_emb + G
#                 H = seq_emb + G
#                 rec_loss = self.calculate_loss(H, y, neg_idx, pos)
#
#                 # 5) 正则
#                 reg_loss = l2_reg_loss(self.reg, model.item_emb)
#
#                   # —— 最终 loss = rec + reg + β * kl ——
#                 loss = rec_loss + reg_loss + self.beta * kl_loss
#                 # loss = rec_loss + reg_loss + self.beta * contrastive_loss
#                 # loss = rec_loss + reg_loss + self.beta * pairwise_loss
#                 # batch_loss = rec_loss+ l2_reg_loss(self.reg, model.item_emb)
#                 # Backward and optimize
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 # if n % 50==0:
#                 #     print('training:', epoch + 1, 'batch', n, 'rec_loss:', loss.item())
#
#                 if n % 50 == 0:
#                     print(
#                         f"Epoch {epoch + 1}, Batch {n} | "
#                         f"Total Loss={loss.item():.4f} | "
#                         f"Rec={rec_loss:.4f} | "
#                         f"KL={kl_loss:.4f} | "
#                         f"Reg={reg_loss:.4f}"
#                     )
#             model.eval()
#             self.fast_evaluation(epoch)
#
#     # def train(self):
#     #     model = self.model.cuda()
#     #     optimizer = torch.optim.Adam(
#     #         list(model.parameters()) + list(self.graph_adapter.parameters()),
#     #         lr=self.lRate
#     #     )
#     #     for epoch in range(self.maxEpoch):
#     #         model.train()
#     #         for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)):
#     #             seq, pos, y, neg_idx, _ = batch
#     #             seq_emb = model.forward(seq, pos)
#     #
#     #             # —— Adapter 图-序列表示 ——
#     #             mask = torch.BoolTensor(seq == 0).to(seq_emb.device)
#     #             G, P, W, G_init = self.graph_adapter(seq_emb, mask)
#     #
#     #             # —— 对称双向 KL ——
#     #             logG = F.log_softmax(G, dim=-1)
#     #             probP = F.softmax(P, dim=-1)
#     #             kl_gp = F.kl_div(logG, probP, reduction='batchmean')
#     #
#     #             logP = F.log_softmax(P, dim=-1)
#     #             probG = F.softmax(G, dim=-1)
#     #             kl_pg = F.kl_div(logP, probG, reduction='batchmean')
#     #
#     #             kl_loss = 0.5 * (kl_gp + kl_pg)
#     #
#     #             # —— 推荐损失：使用图增强表示 G ——
#     #             H = seq_emb + G
#     #             rec_loss = self.calculate_loss(H, y, neg_idx, pos)
#     #
#     #             # —— 正则 ——
#     #             reg_loss = l2_reg_loss(self.reg, model.item_emb)
#     #
#     #             # —— 总损失 ——
#     #             loss = rec_loss + reg_loss + self.beta * kl_loss
#     #
#     #             optimizer.zero_grad()
#     #             loss.backward()
#     #             optimizer.step()
#     #
#     #             if n % 50 == 0:
#     #                 print(
#     #                     f"Epoch {epoch+1}, Batch {n} | Total={loss.item():.4f} | Rec={rec_loss:.4f} | KL={kl_loss:.4f} | Reg={reg_loss:.4f}"
#     #                 )
#     #
#     #         model.eval()
#     #         self.fast_evaluation(epoch)
#
#     def calculate_loss(self, seq_emb, y, neg,pos):
#         y_emb = self.model.item_emb[y]
#         neg_emb = self.model.item_emb[neg]
#         pos_logits = (seq_emb * y_emb).sum(dim=-1)
#         neg_logits = (seq_emb * neg_emb).sum(dim=-1)
#         pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
#         indices = np.where(pos != 0)
#         loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
#         loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
#         return loss
#
#     def predict(self,seq, pos,seq_len):
#         with torch.no_grad():
#             seq_emb = self.model.forward(seq,pos)
#             last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#             score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
#         return score.cpu().numpy()
#
#     def recommend(self, users, k=10, device='cuda'):
#         """
#         对一批用户产生 Top-K 推荐。
#         users: list of user_id
#         k: Top-K
#         返回 dict { user_id: [item1, item2, …] }
#         """
#         self.model.eval()
#         recs = {}
#         # 假设 self.test_set 能提供用户最后一次交互的序列
#         # 你需要在 load_data_set 时把 test_set._user_seq、test_set._user_pos、test_set._seq_len 准备好
#         seqs = self.test_set._user_seq  # numpy array [n_users, max_len]
#         poses = self.test_set._user_pos  # numpy array [n_users, max_len]
#         seq_lens = self.test_set._seq_len  # list of true lengths
#
#         with torch.no_grad():
#             # 转成 tensor
#             seq_t = torch.LongTensor(seqs).to(device)
#             pos_t = torch.LongTensor(poses).to(device)
#             # 得到所有用户对所有 item 的分数矩阵 [n_users, item_num]
#             scores = self.predict(seq_t, pos_t, seq_lens)
#             # 对每行取 Top-K
#             topk_idx = np.argsort(scores, axis=1)[:, ::-1][:, :k]
#
#         for idx, u in enumerate(users):
#             recs[u] = topk_idx[idx].tolist()
#         return recs
#
#
#
# class SASRec_Model(nn.Module):
#     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
#         super(SASRec_Model, self).__init__()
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
#         self.attention_layer_norms = torch.nn.ModuleList()
#         self.attention_layers = torch.nn.ModuleList()
#         self.forward_layer_norms = torch.nn.ModuleList()
#         self.forward_layers = torch.nn.ModuleList()
#         self.emb_dropout = torch.nn.Dropout(self.drop_rate)
#         self.last_layer_norm = torch.nn.LayerNorm(self.emb_size, eps=1e-8)
#
#         for n in range(self.block_num):
#             self.attention_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
#             new_attn_layer =  torch.nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate)
#             self.attention_layers.append(new_attn_layer)
#             self.forward_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
#             new_fwd_layer = PointWiseFeedForward(self.emb_size, self.drop_rate)
#             self.forward_layers.append(new_fwd_layer)
#
#     def forward(self, seq, pos):
#         seq_emb = self.item_emb[seq]
#         seq_emb *= self.emb_size ** 0.5
#         pos_emb = self.pos_emb[pos]
#         seq_emb += pos_emb
#         seq_emb = self.emb_dropout(seq_emb)
#         timeline_mask = torch.BoolTensor(seq == 0).cuda()
#         seq_emb *= ~timeline_mask.unsqueeze(-1)
#         tl = seq_emb.shape[1]
#         attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
#         for i in range(len(self.attention_layers)):
#             seq_emb = torch.transpose(seq_emb, 0, 1)
#             #attention_input = seq_emb
#             normalized_emb = self.attention_layer_norms[i](seq_emb)
#             mha_outputs, _ = self.attention_layers[i](normalized_emb, seq_emb, seq_emb, attn_mask=attention_mask)
#             seq_emb = normalized_emb + mha_outputs
#             seq_emb = torch.transpose(seq_emb, 0, 1)
#             seq_emb = self.forward_layer_norms[i](seq_emb)
#             seq_emb = self.forward_layers[i](seq_emb)
#             seq_emb *=  ~timeline_mask.unsqueeze(-1)
#         seq_emb = self.last_layer_norm(seq_emb)
#         return seq_emb
# # #
# #
# #
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# # import numpy as np
# # from base.seq_recommender import SequentialRecommender
# # from util.sampler import next_batch_sequence
# # from util.structure import PointWiseFeedForward
# # from util.loss_torch import l2_reg_loss
# # from model.sequential.GraphAdapter import GraphAdapter
# #
# #
# # # Paper: Self-Attentive Sequential Recommendation
# # # Code Referred: https://github.com/pmixer/SASRec.pytorch/
# #
# # class SASRec(SequentialRecommender):
# #     def __init__(self, conf, training_set, test_set):
# #         super(SASRec, self).__init__(conf, training_set, test_set)
# #         args = self.config['SASRec']
# #         block_num = int(args['n_blocks'])
# #         drop_rate = float(args['drop_rate'])
# #         head_num = int(args['n_heads'])
# #         self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)
# #         self.rec_loss = torch.nn.BCEWithLogitsLoss()
# #         # self.graph_adapter = GraphAdapter(self.emb_size).cuda()
# #         # 基于共现阈值 0.6 的稀疏图
# #         self.graph_adapter = GraphAdapter(
# #             emb_dim = self.emb_size,
# #             cooc_thresh = 0.6
# #         ).cuda()
# #         self.beta = float(self.config['SASRec'].get('beta', 0.1))
# #
# #     def train(self):
# #         model = self.model.cuda()
# #         # optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
# #         optimizer = torch.optim.Adam(
# #             list(model.parameters()) + list(self.graph_adapter.parameters()),
# #             lr = self.lRate
# #         )
# #         for epoch in range(self.maxEpoch):
# #             model.train()
# #             #self.fast_evaluation(epoch)
# #             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
# #                 seq, pos, y, neg_idx, _ = batch
# #                 seq_emb = model.forward(seq, pos)
# #                 # rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
# #                 # reg_loss = l2_reg_loss(self.reg, model.item_emb)
# #
# #                 # —— 调用 Adapter 得到图增强表示 ——
# #                 mask = torch.BoolTensor(seq == 0).to(seq_emb.device)
# #                 G, P, W, G_init = self.graph_adapter(seq_emb, mask)
# #                 kl_loss = F.kl_div(
# #                     F.log_softmax(G, dim=-1),
# #                     F.softmax(P, dim=-1),
# #                     reduction='batchmean'
# #                 )
# #                 # 4) 推荐损失：用 融合后 的 H = seq_emb + G
# #                 H = seq_emb + G
# #                 rec_loss = self.calculate_loss(H, y, neg_idx, pos)
# #
# #                 # 5) 正则
# #                 reg_loss = l2_reg_loss(self.reg, model.item_emb)
# #
# #                   # —— 最终 loss = rec + reg + β * kl ——
# #                 loss = rec_loss + reg_loss + self.beta * kl_loss
# #
# #                 optimizer.zero_grad()
# #                 loss.backward()
# #                 optimizer.step()
# #                 # if n % 50==0:
# #                 #     print('training:', epoch + 1, 'batch', n, 'rec_loss:', loss.item())
# #
# #                 if n % 50 == 0:
# #                     print(
# #                         f"Epoch {epoch + 1}, Batch {n} | "
# #                         f"Total Loss={loss.item():.4f} | "
# #                         f"Rec={rec_loss:.4f} | "
# #                         f"KL={kl_loss:.4f} | "
# #                         f"Reg={reg_loss:.4f}"
# #                     )
# #             model.eval()
# #             self.fast_evaluation(epoch)
# #
# #     def calculate_loss(self, seq_emb, y, neg,pos):
# #         y_emb = self.model.item_emb[y]
# #         neg_emb = self.model.item_emb[neg]
# #         pos_logits = (seq_emb * y_emb).sum(dim=-1)
# #         neg_logits = (seq_emb * neg_emb).sum(dim=-1)
# #         pos_labels, neg_labels = torch.ones(pos_logits.shape).cuda(), torch.zeros(neg_logits.shape).cuda()
# #         indices = np.where(pos != 0)
# #         loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
# #         loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
# #         return loss
# #
# #     def predict(self,seq, pos,seq_len):
# #         with torch.no_grad():
# #             seq_emb = self.model.forward(seq,pos)
# #             last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
# #             score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
# #         return score.cpu().numpy()
# #
# #     def recommend(self, users, k=10, device='cuda'):
# #         """
# #         对一批用户产生 Top-K 推荐。
# #         users: list of user_id
# #         k: Top-K
# #         返回 dict { user_id: [item1, item2, …] }
# #         """
# #         self.model.eval()
# #         recs = {}
# #         # 假设 self.test_set 能提供用户最后一次交互的序列
# #         # 你需要在 load_data_set 时把 test_set._user_seq、test_set._user_pos、test_set._seq_len 准备好
# #         seqs = self.test_set._user_seq  # numpy array [n_users, max_len]
# #         poses = self.test_set._user_pos  # numpy array [n_users, max_len]
# #         seq_lens = self.test_set._seq_len  # list of true lengths
# #
# #         with torch.no_grad():
# #             # 转成 tensor
# #             seq_t = torch.LongTensor(seqs).to(device)
# #             pos_t = torch.LongTensor(poses).to(device)
# #             # 得到所有用户对所有 item 的分数矩阵 [n_users, item_num]
# #             scores = self.predict(seq_t, pos_t, seq_lens)
# #             # 对每行取 Top-K
# #             topk_idx = np.argsort(scores, axis=1)[:, ::-1][:, :k]
# #
# #         for idx, u in enumerate(users):
# #             recs[u] = topk_idx[idx].tolist()
# #         return recs
# #
# #
# #
# # class SASRec_Model(nn.Module):
# #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
# #         super(SASRec_Model, self).__init__()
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
# #         self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num+1, self.emb_size)))
# #         self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len+1, self.emb_size)))
# #         self.attention_layer_norms = torch.nn.ModuleList()
# #         self.attention_layers = torch.nn.ModuleList()
# #         self.forward_layer_norms = torch.nn.ModuleList()
# #         self.forward_layers = torch.nn.ModuleList()
# #         self.emb_dropout = torch.nn.Dropout(self.drop_rate)
# #         self.last_layer_norm = torch.nn.LayerNorm(self.emb_size, eps=1e-8)
# #
# #         for n in range(self.block_num):
# #             self.attention_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
# #             new_attn_layer =  torch.nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate)
# #             self.attention_layers.append(new_attn_layer)
# #             self.forward_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
# #             new_fwd_layer = PointWiseFeedForward(self.emb_size, self.drop_rate)
# #             self.forward_layers.append(new_fwd_layer)
# #
# #     def forward(self, seq, pos):
# #         seq_emb = self.item_emb[seq]
# #         seq_emb *= self.emb_size ** 0.5
# #         pos_emb = self.pos_emb[pos]
# #         seq_emb += pos_emb
# #         seq_emb = self.emb_dropout(seq_emb)
# #         timeline_mask = torch.BoolTensor(seq == 0).cuda()
# #         seq_emb *= ~timeline_mask.unsqueeze(-1)
# #         tl = seq_emb.shape[1]
# #         attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
# #         for i in range(len(self.attention_layers)):
# #             seq_emb = torch.transpose(seq_emb, 0, 1)
# #             #attention_input = seq_emb
# #             normalized_emb = self.attention_layer_norms[i](seq_emb)
# #             mha_outputs, _ = self.attention_layers[i](normalized_emb, seq_emb, seq_emb, attn_mask=attention_mask)
# #             seq_emb = normalized_emb + mha_outputs
# #             seq_emb = torch.transpose(seq_emb, 0, 1)
# #             seq_emb = self.forward_layer_norms[i](seq_emb)
# #             seq_emb = self.forward_layers[i](seq_emb)
# #             seq_emb *=  ~timeline_mask.unsqueeze(-1)
# #         seq_emb = self.last_layer_norm(seq_emb)
# #         return seq_emb
# #
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# #
# # from base.seq_recommender import SequentialRecommender
# # from util.sampler import next_batch_sequence
# # from util.structure import PointWiseFeedForward
# # from util.loss_torch import l2_reg_loss
# # from model.sequential.GraphAdapter import GraphAdapter
# #
# #
# # class SASRec_Model(nn.Module):
# #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
# #         super(SASRec_Model, self).__init__()
# #         self.data      = data
# #         self.emb_size  = emb_size
# #         self.max_len   = max_len
# #         self.block_num = n_blocks
# #         self.head_num  = n_heads
# #         self.drop_rate = drop_rate
# #
# #         self._init_model()
# #
# #     def _init_model(self):
# #         initializer = nn.init.xavier_uniform_
# #
# #         # —— 新增：属性嵌入矩阵（用于构建属性相似度初始图） —— #
# #         self.attr_emb = nn.Parameter(
# #             initializer(torch.empty(self.data.item_num + 1, self.emb_size))
# #         )
# #
# #         # 原有：item 嵌入 & 位置嵌入
# #         self.item_emb = nn.Parameter(
# #             initializer(torch.empty(self.data.item_num + 1, self.emb_size))
# #         )
# #         self.pos_emb  = nn.Parameter(
# #             initializer(torch.empty(self.max_len + 1,    self.emb_size))
# #         )
# #
# #         # Transformer 层：MultiheadAttention + 前馈
# #         self.attention_layer_norms = nn.ModuleList()
# #         self.attention_layers      = nn.ModuleList()
# #         self.forward_layer_norms   = nn.ModuleList()
# #         self.forward_layers        = nn.ModuleList()
# #
# #         self.emb_dropout    = nn.Dropout(self.drop_rate)
# #         self.last_layer_norm = nn.LayerNorm(self.emb_size, eps=1e-8)
# #
# #         for _ in range(self.block_num):
# #             self.attention_layer_norms.append(
# #                 nn.LayerNorm(self.emb_size, eps=1e-8)
# #             )
# #             self.attention_layers.append(
# #                 nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate)
# #             )
# #             self.forward_layer_norms.append(
# #                 nn.LayerNorm(self.emb_size, eps=1e-8)
# #             )
# #             self.forward_layers.append(
# #                 PointWiseFeedForward(self.emb_size, self.drop_rate)
# #             )
# #
# #     def forward(self, seq, pos):
# #         # 1) 基本 Embedding
# #         seq_emb = self.item_emb[seq] * (self.emb_size ** 0.5)
# #         pos_emb = self.pos_emb[pos]
# #         seq_emb = self.emb_dropout(seq_emb + pos_emb)
# #
# #         # mask 掉 padding
# #         mask = (seq == 0).to(seq_emb.device)
# #         seq_emb = seq_emb.masked_fill(mask.unsqueeze(-1), 0)
# #
# #         # 准备 attention mask（上三角）
# #         tl = seq_emb.size(1)
# #         attn_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=seq_emb.device))
# #
# #         # 2) 多层 Self-Attention + 前馈
# #         for ln1, attn, ln2, fwd in zip(
# #             self.attention_layer_norms,
# #             self.attention_layers,
# #             self.forward_layer_norms,
# #             self.forward_layers
# #         ):
# #             x = seq_emb.transpose(0, 1)
# #             x = ln1(x)
# #             attn_out, _ = attn(x, x, x, attn_mask=attn_mask)
# #             x = x + attn_out
# #             x = x.transpose(0, 1)
# #
# #             x = ln2(x)
# #             x = fwd(x)
# #             x = x.masked_fill(mask.unsqueeze(-1), 0)
# #             seq_emb = x
# #
# #         # 3) 最后一层 LayerNorm
# #         return self.last_layer_norm(seq_emb)
# #
# #
# #
# # class SASRec(SequentialRecommender):
# #     def __init__(self, conf, training_set, test_set):
# #         super(SASRec, self).__init__(conf, training_set, test_set)
# #         args      = self.config['SASRec']
# #         block_num = int(args['n_blocks'])
# #         drop_rate = float(args['drop_rate'])
# #         head_num  = int(args['n_heads'])
# #
# #         # 核心模型
# #         self.model    = SASRec_Model(self.data, self.emb_size, self.max_len,
# #                                      block_num, head_num, drop_rate)
# #         # 推荐损失
# #         self.rec_loss = torch.nn.BCEWithLogitsLoss()
# #
# #         # —— 用“基于属性相似度”的 GraphAdapter —— #
# #         # attr_thresh 可以调节属性相似度阈值
# #         self.graph_adapter = GraphAdapter(
# #             emb_dim=self.emb_size,
# #             attr_thresh=0.7
# #         ).cuda()
# #
# #         # KL 对齐系数
# #         self.beta = float(self.config['SASRec'].get('beta', 0.1))
# #
# #     def train(self):
# #         model = self.model.cuda()
# #         # 确定 device
# #         device = next(model.parameters()).device
# #
# #         optimizer = torch.optim.Adam(
# #             list(model.parameters()) +
# #             list(self.graph_adapter.parameters()),
# #             lr=self.lRate
# #         )
# #
# #         for epoch in range(self.maxEpoch):
# #             model.train()
# #             for n, batch in enumerate(
# #                     next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)
# #             ):
# #                 # 1) 从 sampler 拿到的是 numpy，需要转成 Tensor 并移到 GPU
# #                 seq, pos, y, neg_idx, _ = batch
# #                 seq = torch.LongTensor(seq).to(device)
# #                 pos = torch.LongTensor(pos).to(device)
# #                 y = torch.LongTensor(y).to(device)
# #                 neg_idx = torch.LongTensor(neg_idx).to(device)
# #
# #                 # 2) 基础序列表示
# #                 seq_emb = model.forward(seq, pos)  # (B, L, d)
# #                 mask = (seq == 0)  # (B, L) bool
# #
# #                 # 3) **属性相似度图**：根据 seq 拿属性向量
# #                 #    attr_emb 定义在 SASRec_Model._init_model 中
# #                 X_attr = model.attr_emb[seq]  # (B, L, d)
# #
# #                 # 4) 调用 GraphAdapter，注意传入 X_attr
# #                 G, P, W, G_init = self.graph_adapter(seq_emb, mask, X_attr)
# #
# #                 # 5) KL 对齐损失
# #                 kl_loss = F.kl_div(
# #                     F.log_softmax(G, dim=-1),
# #                     F.softmax(P, dim=-1),
# #                     reduction='batchmean'
# #                 )
# #
# #                 # 6) 推荐损失 + 正则
# #                 H = seq_emb + G
# #                 rec_loss = self.calculate_loss(H, y, neg_idx, pos)
# #                 reg_loss = l2_reg_loss(self.reg, model.item_emb)
# #
# #                 loss = rec_loss + reg_loss + self.beta * kl_loss
# #
# #                 optimizer.zero_grad()
# #                 loss.backward()
# #                 optimizer.step()
# #
# #                 if n % 50 == 0:
# #                     print(
# #                         f"Epoch {epoch + 1}, Batch {n} | "
# #                         f"Total={loss.item():.4f} | "
# #                         f"Rec={rec_loss:.4f} | "
# #                         f"KL={kl_loss:.4f} | "
# #                         f"Reg={reg_loss:.4f}"
# #                     )
# #
# #             model.eval()
# #             self.fast_evaluation(epoch)
# #
# #     def calculate_loss(self, seq_emb, y, neg, pos):
# #         """
# #         计算正负样本的 BCE 损失，只在非 padding 位置（pos != 0）上累加。
# #         """
# #         # 从 item 嵌入矩阵取出正负样本向量
# #         y_emb   = self.model.item_emb[y]    # (B, L, d)
# #         neg_emb = self.model.item_emb[neg]  # (B, L, d)
# #
# #         # 点积得 logits
# #         pos_logits = (seq_emb * y_emb).sum(dim=-1)  # (B, L)
# #         neg_logits = (seq_emb * neg_emb).sum(dim=-1)  # (B, L)
# #
# #         # 构造全 1 / 全 0 的标签张量
# #         pos_labels = torch.ones_like(pos_logits)
# #         neg_labels = torch.zeros_like(neg_logits)
# #
# #         # 只保留那些 pos != 0 的位置
# #         mask = (pos != 0)  # BoolTensor (B, L)
# #
# #         # 根据 mask 提取有效位置
# #         pos_logits_m = pos_logits[mask]
# #         neg_logits_m = neg_logits[mask]
# #         pos_labels_m = pos_labels[mask]
# #         neg_labels_m = neg_labels[mask]
# #
# #         # 计算 BCE 损失并相加
# #         loss = self.rec_loss(pos_logits_m, pos_labels_m)
# #         loss = loss + self.rec_loss(neg_logits_m, neg_labels_m)
# #         return loss
# #
# #     def predict(self, seq, pos, seq_len):
# #         """
# #         输入可能是 numpy 数组；本函数内部会转成 torch.Tensor 并移到与模型相同的 device。
# #         返回：numpy 的打分矩阵 [batch, item_num+1]
# #         """
# #         device = next(self.model.parameters()).device
# #
# #         # 1) np -> torch，并放到正确的 device
# #         seq_t = torch.as_tensor(seq, dtype=torch.long, device=device)
# #         pos_t = torch.as_tensor(pos, dtype=torch.long, device=device)
# #
# #         # 2) 前向得到每个位置的embedding
# #         with torch.no_grad():
# #             seq_emb = self.model.forward(seq_t, pos_t)  # (B, L, d)
# #
# #             # 3) 取每个序列最后一个有效位置的向量
# #             # seq_len 可能是 list/np，转成张量；确保最小为1再减1
# #             lengths = torch.as_tensor(seq_len, dtype=torch.long, device=device)
# #             last_idx = (lengths - 1).clamp(min=0)  # (B,)
# #
# #             batch_idx = torch.arange(seq_emb.size(0), device=device)
# #             last_item_embeddings = seq_emb[batch_idx, last_idx, :]  # (B, d)
# #
# #             # 4) 与全体 item embedding 点积得到分数
# #             scores = last_item_embeddings @ self.model.item_emb.transpose(0, 1)  # (B, item_num+1)
# #
# #         return scores.detach().cpu().numpy()
# #
#     def recommend(self, users, k=10, device='cuda'):
#         self.model.eval()
#         recs = {}
#         seqs     = self.test_set._user_seq
#         poses    = self.test_set._user_pos
#         seq_lens = self.test_set._seq_len
#
#         with torch.no_grad():
#             seq_t = torch.LongTensor(seqs).to(device)
#             pos_t = torch.LongTensor(poses).to(device)
#             scores = self.predict(seq_t, pos_t, seq_lens)
#             topk_idx = np.argsort(scores, axis=1)[:, ::-1][:, :k]
#
#         for idx, u in enumerate(users):
#             recs[u] = topk_idx[idx].tolist()
#         return recs
#
#
#
# # #超图
# # # model/sequential/SASRec.py
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import numpy as np
# #
# # from base.seq_recommender import SequentialRecommender
# # from util.sampler import next_batch_sequence
# # from util.structure import PointWiseFeedForward
# # from util.loss_torch import l2_reg_loss
# # from model.sequential.SetAdapter import SetAdapter
# #
# #
# # class SASRec(SequentialRecommender):
# #     """
# #     SASRec + HypergraphAdapter（单向KL: 序列->超图）
# #     """
# #     def __init__(self, conf, training_set, test_set):
# #         super(SASRec, self).__init__(conf, training_set, test_set)
# #
# #         args = self.config['SASRec']
# #         block_num = int(args.get('n_blocks', 2))
# #         drop_rate = float(args.get('drop_rate', 0.2))
# #         head_num  = int(args.get('n_heads', 2))
# #
# #         # SASRec backbone
# #         self.model = SASRec_Model(
# #             self.data, self.emb_size, self.max_len,
# #             n_blocks=block_num, n_heads=head_num, drop_rate=drop_rate
# #         )
# #
# #         # # 超图适配器（可从配置读取超参）
# #         # m_edges = int(args.get('m_edges', 32))
# #         # tau     = float(args.get('tau', 0.25))
# #         # gamma   = float(args.get('gamma', 1.0))
# #         # top_k   = int(args.get('top_k', 4))  # 0 表示不稀疏
# #
# #         # self.graph_adapter = HypergraphAdapter(
# #         #     emb_dim=self.emb_size,
# #         #     m_edges=m_edges, tau=tau, gamma=gamma, top_k=top_k
# #         # )
# #         self.graph_adapter = SetAdapter(
# #             emb_dim=self.emb_size,
# #             n_seeds=16,  # 可调 8/16/32
# #             n_heads=2,  # 1/2 都行，2 更稳
# #             drop_rate=0.1,
# #             top_k=0  # 想稀疏就设 4/8
# #         ).to(self.device)
# #
# #         # 损失
# #         self.rec_loss = torch.nn.BCEWithLogitsLoss()
# #         self.beta = float(args.get('beta', 0.01))  # KL 系数
# #
# #     def train(self):
# #         model = self.model.to(self.device)
# #         adapter = self.graph_adapter.to(self.device)
# #
# #         optimizer = torch.optim.Adam(
# #             list(model.parameters()) + list(adapter.parameters()),
# #             lr=self.lRate
# #         )
# #
# #         for epoch in range(self.maxEpoch):
# #             model.train(); adapter.train()
# #             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size, max_len=self.max_len)):
# #                 # batch: seq, pos, y, neg_idx, _
# #                 seq, pos, y, neg_idx, _ = batch
# #                 seq_t  = torch.as_tensor(seq, device=self.device, dtype=torch.long)
# #                 pos_t  = torch.as_tensor(pos, device=self.device, dtype=torch.long)
# #                 y_t    = torch.as_tensor(y,   device=self.device, dtype=torch.long)
# #                 neg_t  = torch.as_tensor(neg_idx, device=self.device, dtype=torch.long)
# #
# #                 # SASRec 编码
# #                 seq_emb = model.forward(seq_t, pos_t)  # (B,L,d)
# #
# #                 # —— 超图适配器 ——（mask=True 表示 padding）
# #                 mask = torch.as_tensor(seq_t == 0, device=self.device, dtype=torch.bool)
# #                 G, P, H_hyper, G_init = adapter(seq_emb, mask)  # G_final, P_seq, H, G_init
# #
# #                 # 单向 KL： KL(P_seq || G_final)
# #                 logG  = F.log_softmax(G, dim=-1)
# #                 probP = F.softmax(P, dim=-1)
# #                 kl_loss = F.kl_div(logG, probP, reduction='batchmean')  # KL(probP || probG)
# #
# #                 # 推荐损失（图增强）
# #                 H_total = seq_emb + G
# #                 rec_loss = self.calculate_loss(H_total, y_t, neg_t, pos_t)
# #
# #                 # 正则
# #                 reg_loss = l2_reg_loss(self.reg, model.item_emb)
# #
# #                 # 总损失
# #                 loss = rec_loss + reg_loss + self.beta * kl_loss
# #
# #                 optimizer.zero_grad()
# #                 loss.backward()
# #                 optimizer.step()
# #
# #                 if n % 50 == 0:
# #                     print(
# #                         f"Epoch {epoch+1}, Batch {n} | "
# #                         f"Total={loss.item():.4f} | Rec={rec_loss.item():.4f} | "
# #                         f"KL={kl_loss.item():.4f} | Reg={reg_loss.item():.4f}"
# #                     )
# #
# #             model.eval(); adapter.eval()
# #             self.fast_evaluation(epoch)
# #
# #     def calculate_loss(self, seq_emb, y, neg, pos):
# #         """
# #         seq_emb: (B,L,d) —— 我们用它与正/负样本嵌入做逐位二分类
# #         y:   正样本 item ids, (B,L)
# #         neg: 负样本 item ids, (B,L)
# #         pos: 位置索引（padding为0），用于筛选有效位
# #         """
# #         y_emb   = self.model.item_emb[y]     # (B,L,d)
# #         neg_emb = self.model.item_emb[neg]   # (B,L,d)
# #
# #         pos_logits = (seq_emb * y_emb).sum(dim=-1)    # (B,L)
# #         neg_logits = (seq_emb * neg_emb).sum(dim=-1)  # (B,L)
# #
# #         device = seq_emb.device
# #         pos_labels = torch.ones_like(pos_logits, device=device)
# #         neg_labels = torch.zeros_like(neg_logits, device=device)
# #
# #         # 只对非 padding 的位置计算损失
# #         indices = np.where(pos.cpu().numpy() != 0)
# #         loss = self.rec_loss(pos_logits[indices], pos_labels[indices])
# #         loss += self.rec_loss(neg_logits[indices], neg_labels[indices])
# #         return loss
# #
# #     @property
# #     def device(self):
# #         # 统一设备
# #         return next(self.model.parameters()).device if any(True for _ in self.model.parameters()) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# #
# #     def predict(self, seq, pos, seq_len):
# #         """
# #         返回每个样本对所有 item 的分数 (B, item_num)
# #         使用最后一个有效位置的 H_total = seq_emb + G_final
# #         """
# #         self.model.eval(); self.graph_adapter.eval()
# #         with torch.no_grad():
# #             seq_t = torch.as_tensor(seq, device=self.device, dtype=torch.long)
# #             pos_t = torch.as_tensor(pos, device=self.device, dtype=torch.long)
# #
# #             seq_emb = self.model.forward(seq_t, pos_t)   # (B,L,d)
# #
# #             mask = torch.as_tensor(seq_t == 0, device=self.device, dtype=torch.bool)
# #             G, P, H_hyper, G_init = self.graph_adapter(seq_emb, mask)
# #             H_total = seq_emb + G
# #
# #             # 取每个样本最后一个有效位置的表示
# #             last_item_embeddings = [H_total[i, last-1, :].view(1, -1) for i, last in enumerate(seq_len)]
# #             Q = torch.cat(last_item_embeddings, dim=0)   # (B,d)
# #
# #             score = torch.matmul(Q, self.model.item_emb.transpose(0, 1))  # (B, item_num+1)
# #         return score[:, :self.data.item_num].detach().cpu().numpy()
# #
# #     def recommend(self, users, k=10):
# #         """
# #         对一批用户产生 Top-K 推荐。
# #         需要 test_set 提供：
# #           - _user_seq: (n_users, max_len)
# #           - _user_pos: (n_users, max_len)
# #           - _seq_len:  list[int]
# #         """
# #         self.model.eval(); self.graph_adapter.eval()
# #         recs = {}
# #         seqs = self.test_set._user_seq
# #         poses = self.test_set._user_pos
# #         seq_lens = self.test_set._seq_len
# #
# #         with torch.no_grad():
# #             scores = self.predict(seqs, poses, seq_lens)  # (n_users, item_num)
# #             topk_idx = np.argsort(scores, axis=1)[:, ::-1][:, :k]
# #
# #         for idx, u in enumerate(users):
# #             recs[u] = topk_idx[idx].tolist()
# #         return recs
# #
# #
# # class SASRec_Model(nn.Module):
# #     """
# #     标准 SASRec 编码器（与原版等价；仅修正为设备自适配）
# #     """
# #     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
# #         super(SASRec_Model, self).__init__()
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
# #         self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 1, self.emb_size)))
# #         self.pos_emb  = nn.Parameter(initializer(torch.empty(self.max_len + 1, self.emb_size)))
# #
# #         self.attention_layer_norms = torch.nn.ModuleList()
# #         self.attention_layers = torch.nn.ModuleList()
# #         self.forward_layer_norms = torch.nn.ModuleList()
# #         self.forward_layers = torch.nn.ModuleList()
# #         self.emb_dropout = torch.nn.Dropout(self.drop_rate)
# #         self.last_layer_norm = torch.nn.LayerNorm(self.emb_size, eps=1e-8)
# #
# #         for _ in range(self.block_num):
# #             self.attention_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.attention_layers.append(
# #                 torch.nn.MultiheadAttention(self.emb_size, self.head_num, dropout=self.drop_rate, batch_first=False)
# #             )
# #             self.forward_layer_norms.append(torch.nn.LayerNorm(self.emb_size, eps=1e-8))
# #             self.forward_layers.append(PointWiseFeedForward(self.emb_size, self.drop_rate))
# #
# #     def forward(self, seq, pos):
# #         """
# #         seq, pos: (B, L)
# #         返回: (B, L, d)
# #         """
# #         device = seq.device
# #         seq_emb = self.item_emb[seq]  # (B,L,d)
# #         seq_emb = seq_emb * (self.emb_size ** 0.5)
# #
# #         pos_emb = self.pos_emb[pos]   # (B,L,d)
# #         seq_emb = seq_emb + pos_emb
# #         seq_emb = self.emb_dropout(seq_emb)
# #
# #         # 时间线 mask：True 表示 padding
# #         timeline_mask = (seq == 0)  # (B,L)
# #         seq_emb = seq_emb.masked_fill(timeline_mask.unsqueeze(-1), 0.0)
# #
# #         tl = seq_emb.shape[1]
# #         # 注意力因果 mask：True 表示禁止注意
# #         attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=device))
# #
# #         x = seq_emb  # (B,L,d)
# #         for i in range(len(self.attention_layers)):
# #             # MHA 期望 (L,B,d)
# #             x = torch.transpose(x, 0, 1)                  # (L,B,d)
# #             normalized = self.attention_layer_norms[i](x) # LN on last dim (d)
# #             mha_out, _ = self.attention_layers[i](
# #                 normalized, x, x, attn_mask=attention_mask
# #             )  # (L,B,d)
# #             x = normalized + mha_out
# #             x = torch.transpose(x, 0, 1)                  # (B,L,d)
# #
# #             x = self.forward_layer_norms[i](x)
# #             x = self.forward_layers[i](x)
# #             x = x.masked_fill(timeline_mask.unsqueeze(-1), 0.0)
# #
# #         x = self.last_layer_norm(x)
# #         return x