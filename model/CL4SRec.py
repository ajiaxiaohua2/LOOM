# import torch
# import torch.nn as nn
# import numpy as np
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from model.sequential.SASRec import SASRec_Model
# from util.loss_torch import l2_reg_loss,InfoNCE,batch_softmax_loss
# from data.augmentor import SequenceAugmentor
# from model.sequential.GraphAdapter import GraphAdapter
#
#
#
# # Paper: Contrastive Learning for Sequential Recommendation, ICDE'22
#
# class CL4SRec(SequentialRecommender):
#     def __init__(self, conf, training_set, test_set):
#         super(CL4SRec, self).__init__(conf, training_set, test_set)
#         args = self.config['CL4SRec']
#         block_num = int(args['n_blocks'])
#         drop_rate = float(args['drop_rate'])
#         head_num = int(args['n_heads'])
#         self.aug_type = int(args['aug_type'])
#         self.aug_rate = float(args['aug_rate'])
#         self.cl_rate = float(args['cl_rate'])
#         self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)
#         initializer = nn.init.xavier_uniform_
#         self.model.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 2, self.emb_size)))
#         self.rec_loss = torch.nn.BCEWithLogitsLoss()
#
#     def train(self):
#         model = self.model.cuda()
#         optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
#         for epoch in range(self.maxEpoch):
#             model.train()
#             #self.fast_evaluation(epoch)
#             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
#                 seq, pos, y, neg_idx, seq_len = batch
#                 seq_emb = model.forward(seq, pos)
#                 if self.aug_type == 0: #crop
#                     aug_seq1, aug_pos1, aug_len1 = SequenceAugmentor.item_crop(seq, seq_len,self.aug_rate)
#                     aug_seq2, aug_pos2, aug_len2 = SequenceAugmentor.item_crop(seq, seq_len, self.aug_rate)
#                     aug_emb1 = model.forward(aug_seq1, aug_pos1)
#                     aug_emb2 = model.forward(aug_seq2, aug_pos2)
#                     cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len1)]
#                     cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len2)]
#                 elif self.aug_type == 1: #reorder
#                     aug_seq1 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
#                     aug_seq2 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
#                     aug_emb1 = model.forward(aug_seq1, pos)
#                     aug_emb2 = model.forward(aug_seq2, pos)
#                     cl_emb1 = [aug_emb1[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#                     cl_emb2 = [aug_emb2[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#                 else : # item mask
#                     aug_seq1 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
#                     aug_seq2 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
#                     aug_emb1 = model.forward(aug_seq1, pos)
#                     aug_emb2 = model.forward(aug_seq2, pos)
#                     cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
#                     cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
#                 cl_loss = self.cl_rate * InfoNCE(torch.cat(cl_emb1, 0), torch.cat(cl_emb2, 0), 1,True)
#                 rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
#                 batch_loss = rec_loss+ l2_reg_loss(self.reg, model.item_emb)+cl_loss
#                 # Backward and optimize
#                 optimizer.zero_grad()
#                 batch_loss.backward()
#                 optimizer.step()
#                 if n % 50==0:
#                     print('training:', epoch + 1, 'batch', n, 'batch_loss:', batch_loss.item(), 'rec_loss:', rec_loss.item())
#             model.eval()
#             self.fast_evaluation(epoch)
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
#
#     def predict(self,seq, pos,seq_len):
#         with torch.no_grad():
#             seq_emb = self.model.forward(seq,pos)
#             last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#             score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
#         return score.cpu().numpy()

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.sampler import next_batch_sequence
from model.sequential.GraphAdapter import GraphAdapter
from model.sequential.SASRec import SASRec_Model
from util.loss_torch import l2_reg_loss, InfoNCE
from data.augmentor import SequenceAugmentor

class CL4SRec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(CL4SRec, self).__init__(conf, training_set, test_set)
        args = self.config['CL4SRec']
        block_num  = int(args['n_blocks'])
        drop_rate  = float(args['drop_rate'])
        head_num   = int(args['n_heads'])
        self.aug_type = int(args['aug_type'])
        self.aug_rate = float(args['aug_rate'])
        self.cl_rate  = float(args['cl_rate'])
        self.beta = float(args.get('beta', 0.1))

        # base sequential model
        self.model = SASRec_Model(
            self.data, self.emb_size, self.max_len,
            block_num, head_num, drop_rate
        )
        # enlarge item_emb to accommodate mask token if needed
        initializer = nn.init.xavier_uniform_
        self.model.item_emb = nn.Parameter(
            initializer(torch.empty(self.data.item_num + 2, self.emb_size))
        )
        self.rec_loss = nn.BCEWithLogitsLoss()
        # graph adapter for structure enhancement
        self.graph_adapter = GraphAdapter(self.emb_size).cuda()

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(self.graph_adapter.parameters()),
            lr=self.lRate
        )

        for epoch in range(self.maxEpoch):
            model.train()
            for n, batch in enumerate(next_batch_sequence(
                self.data, self.batch_size, max_len=self.max_len
            )):
                seq, pos, y, neg_idx, seq_len = batch
                seq_emb = model.forward(seq, pos)

                # contrastive learning branch
                if self.aug_type == 0:  # crop
                    aug_seq1, aug_pos1, len1 = SequenceAugmentor.item_crop(
                        seq, seq_len, self.aug_rate
                    )
                    aug_seq2, aug_pos2, len2 = SequenceAugmentor.item_crop(
                        seq, seq_len, self.aug_rate
                    )
                elif self.aug_type == 1:  # reorder
                    aug_seq1 = SequenceAugmentor.item_reorder(
                        seq, seq_len, self.aug_rate
                    )
                    aug_seq2 = SequenceAugmentor.item_reorder(
                        seq, seq_len, self.aug_rate
                    )
                    aug_pos1 = aug_pos2 = pos
                    len1 = len2 = seq_len
                else:  # mask
                    aug_seq1 = SequenceAugmentor.item_mask(
                        seq, seq_len, self.aug_rate, self.data.item_num + 1
                    )
                    aug_seq2 = SequenceAugmentor.item_mask(
                        seq, seq_len, self.aug_rate, self.data.item_num + 1
                    )
                    aug_pos1 = aug_pos2 = pos
                    len1 = len2 = seq_len

                aug_emb1 = model.forward(aug_seq1, aug_pos1)
                aug_emb2 = model.forward(aug_seq2, aug_pos2)
                cl_emb1 = [
                    aug_emb1[i, last - 1, :].view(-1, self.emb_size)
                    for i, last in enumerate(len1)
                ]
                cl_emb2 = [
                    aug_emb2[i, last - 1, :].view(-1, self.emb_size)
                    for i, last in enumerate(len2)
                ]
                cl_loss = self.cl_rate * InfoNCE(
                    torch.cat(cl_emb1, 0),
                    torch.cat(cl_emb2, 0),
                    1  # temperature
                )

                # # recommendation loss
                # rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
                # reg_loss = l2_reg_loss(self.reg, model.item_emb)

                # 3) GraphAdapter + KL 对齐
                mask = torch.BoolTensor(seq == 0).to(seq_emb.device)
                G, P, W, G_init = self.graph_adapter(seq_emb, mask)
                kl_loss = F.kl_div(
                    F.log_softmax(G, dim=-1),
                    F.softmax(P, dim=-1),
                    reduction='batchmean'
                )

                # 4) 推荐损失：用 融合后 的 H = seq_emb + G
                H = seq_emb + G
                rec_loss = self.calculate_loss(H, y, neg_idx, pos)

                # 5) 正则
                reg_loss = l2_reg_loss(self.reg, model.item_emb)


                # total loss
                loss = rec_loss + reg_loss + cl_loss + self.beta * kl_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if n % 50 == 0:
                    print(
                        f"Epoch {epoch+1}, Batch {n} | "
                        f"Loss={loss.item():.4f} | "
                        f"Rec={rec_loss.item():.4f} | "
                        f"CL={cl_loss:.4f} | "
                        f"KL={kl_loss:.4f} | "
                        f"Reg={reg_loss:.4f}"
                    )

            model.eval()
            self.fast_evaluation(epoch)

    def calculate_loss(self, seq_emb, y, neg, pos):
        y_emb   = self.model.item_emb[y]
        neg_emb = self.model.item_emb[neg]
        pos_logits = (seq_emb * y_emb).sum(dim=-1)
        neg_logits = (seq_emb * neg_emb).sum(dim=-1)
        pos_labels = torch.ones_like(pos_logits)
        neg_labels = torch.zeros_like(neg_logits)
        idx = np.where(pos != 0)
        loss = self.rec_loss(pos_logits[idx], pos_labels[idx])
        loss += self.rec_loss(neg_logits[idx], neg_labels[idx])
        return loss

    def predict(self, seq, pos, seq_len):
        with torch.no_grad():
            seq_emb = self.model.forward(seq, pos)
            last_embs = [
                seq_emb[i, last - 1, :].view(-1, self.emb_size)
                for i, last in enumerate(seq_len)
            ]
            scores = torch.matmul(
                torch.cat(last_embs, 0),
                self.model.item_emb.transpose(0, 1)
            )
        return scores.cpu().numpy()

# import torch
# import torch.nn as nn
# import numpy as np
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from model.sequential.SASRec import SASRec_Model
# from util.loss_torch import l2_reg_loss,InfoNCE,batch_softmax_loss
# from data.augmentor import SequenceAugmentor
#

# Paper: Contrastive Learning for Sequential Recommendation, ICDE'22

# class CL4SRec(SequentialRecommender):
#     def __init__(self, conf, training_set, test_set):
#         super(CL4SRec, self).__init__(conf, training_set, test_set)
#         args = self.config['CL4SRec']
#         block_num = int(args['n_blocks'])
#         drop_rate = float(args['drop_rate'])
#         head_num = int(args['n_heads'])
#         self.aug_type = int(args['aug_type'])
#         self.aug_rate = float(args['aug_rate'])
#         self.cl_rate = float(args['cl_rate'])
#         self.model = SASRec_Model(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)
#         initializer = nn.init.xavier_uniform_
#         self.model.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 2, self.emb_size)))
#         self.rec_loss = torch.nn.BCEWithLogitsLoss()
#
#     def train(self):
#         model = self.model.cuda()
#         optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
#         for epoch in range(self.maxEpoch):
#             model.train()
#             #self.fast_evaluation(epoch)
#             for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
#                 seq, pos, y, neg_idx, seq_len = batch
#                 seq_emb = model.forward(seq, pos)
#                 if self.aug_type == 0: #crop
#                     aug_seq1, aug_pos1, aug_len1 = SequenceAugmentor.item_crop(seq, seq_len,self.aug_rate)
#                     aug_seq2, aug_pos2, aug_len2 = SequenceAugmentor.item_crop(seq, seq_len, self.aug_rate)
#                     aug_emb1 = model.forward(aug_seq1, aug_pos1)
#                     aug_emb2 = model.forward(aug_seq2, aug_pos2)
#                     cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len1)]
#                     cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(aug_len2)]
#                 elif self.aug_type == 1: #reorder
#                     aug_seq1 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
#                     aug_seq2 = SequenceAugmentor.item_reorder(seq, seq_len, self.aug_rate)
#                     aug_emb1 = model.forward(aug_seq1, pos)
#                     aug_emb2 = model.forward(aug_seq2, pos)
#                     cl_emb1 = [aug_emb1[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#                     cl_emb2 = [aug_emb2[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
#                 else : # item mask
#                     aug_seq1 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
#                     aug_seq2 = SequenceAugmentor.item_mask(seq, seq_len, self.aug_rate,self.data.item_num+1)
#                     aug_emb1 = model.forward(aug_seq1, pos)
#                     aug_emb2 = model.forward(aug_seq2, pos)
#                     cl_emb1 = [aug_emb1[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
#                     cl_emb2 = [aug_emb2[i, last - 1, :].view(-1, self.emb_size) for i, last in enumerate(seq_len)]
#                 cl_loss = self.cl_rate * InfoNCE(torch.cat(cl_emb1, 0), torch.cat(cl_emb2, 0), 1,True)
#                 rec_loss = self.calculate_loss(seq_emb, y, neg_idx, pos)
#                 batch_loss = rec_loss+ l2_reg_loss(self.reg, model.item_emb)+cl_loss
#                 # Backward and optimize
#                 optimizer.zero_grad()
#                 batch_loss.backward()
#                 optimizer.step()
#                 if n % 50==0:
#                     print('training:', epoch + 1, 'batch', n, 'batch_loss:', batch_loss.item(), 'rec_loss:', rec_loss.item())
#             model.eval()
#             self.fast_evaluation(epoch)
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