# import random
# from math import floor
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# from base.seq_recommender import SequentialRecommender
# from util.sampler import next_batch_sequence
# from util.structure import PointWiseFeedForward
# from model.sequential.GraphAdapter import GraphAdapter
#
# def cosine_matrix(a, b):
#     a_norm = F.normalize(a, p=2, dim=-1)
#     b_norm = F.normalize(b, p=2, dim=-1)
#     return torch.matmul(a_norm, b_norm.transpose(-1, -2))
#
# class BERT_Encoder(nn.Module):
#     def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
#         super().__init__()
#         self.emb_size = emb_size
#         # item and position embeddings
#         self.item_emb = nn.Parameter(torch.empty(data.item_num + 2, emb_size))
#         self.pos_emb  = nn.Parameter(torch.empty(max_len + 2, emb_size))
#         nn.init.xavier_uniform_(self.item_emb)
#         nn.init.xavier_uniform_(self.pos_emb)
#
#         # transformer blocks
#         self.attn_norms = nn.ModuleList()
#         self.attn_layers = nn.ModuleList()
#         self.ffn_norms  = nn.ModuleList()
#         self.ffn_layers = nn.ModuleList()
#         self.emb_dropout = nn.Dropout(drop_rate)
#
#         for _ in range(n_blocks):
#             self.attn_norms.append(nn.LayerNorm(emb_size, eps=1e-8))
#             self.attn_layers.append(nn.MultiheadAttention(emb_size, n_heads, dropout=drop_rate))
#             self.ffn_norms.append(nn.LayerNorm(emb_size, eps=1e-8))
#             self.ffn_layers.append(PointWiseFeedForward(emb_size, drop_rate, 'gelu'))
#
#         self.final_norm = nn.LayerNorm(emb_size, eps=1e-8)
#
#     def forward(self, seq, pos):
#         emb = self.item_emb[seq] * (self.emb_size ** 0.5) + self.pos_emb[pos]
#         emb = self.emb_dropout(emb)
#         pad_mask = (seq == 0)
#         for ln1, attn, ln2, ffn in zip(
#             self.attn_norms, self.attn_layers,
#             self.ffn_norms, self.ffn_layers
#         ):
#             x = emb.transpose(0, 1)
#             x_norm = ln1(x)
#             attn_out, _ = attn(x_norm, x_norm, x_norm, key_padding_mask=pad_mask)
#             x = x + attn_out
#             x = x.transpose(0, 1)
#             y = ln2(x)
#             ffn_out = ffn(y)
#             emb = x + ffn_out
#             emb = emb.masked_fill(pad_mask.unsqueeze(-1), 0.0)
#         return self.final_norm(emb)
#
# class BERT4Rec(SequentialRecommender):
#     def __init__(self, conf, training_set, test_set):
#         super().__init__(conf, training_set, test_set)
#         cfg = self.config['BERT4Rec']
#         d         = self.emb_size
#         n_blocks  = int(cfg['n_blocks'])
#         n_heads   = int(cfg['n_heads'])
#         drop_rate = float(cfg['drop_rate'])
#         self.mask_rate  = float(cfg.get('mask_rate', 0.2))
#         self.mask_id    = self.data.item_num + 1
#         self.beta       = float(cfg.get('beta', 0.1))
#         self.lambda_w   = float(cfg.get('lambda_reg', 1e-4))
#         # modules
#         self.encoder       = BERT_Encoder(self.data, d, self.max_len, n_blocks, n_heads, drop_rate)
#         self.graph_adapter = GraphAdapter(d)
#
#     def item_mask_for_bert(self, seq, seq_len):
#         aug = seq.copy()
#         mask = np.zeros_like(aug, dtype=bool)
#         labels = []
#         for i, L in enumerate(seq_len):
#             k = max(floor(L * self.mask_rate), 1)
#             idxs = random.sample(range(L), k)
#             mask[i, idxs] = True
#             labels.extend(aug[i, idxs].tolist())
#             aug[i, idxs] = self.mask_id
#         return aug, mask, torch.tensor(labels, dtype=torch.long)
#
#     def calculate_loss(self, seq_emb, mask, labels):
#         emb = seq_emb[mask].view(-1, self.emb_size)
#         logits = emb @ self.encoder.item_emb.t()
#         return F.cross_entropy(logits, labels.to(logits.device), reduction='mean')
#
#     def train(self):
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.encoder.to(device)
#         self.graph_adapter.to(device)
#         optimizer = torch.optim.AdamW(
#             list(self.encoder.parameters()) + list(self.graph_adapter.parameters()),
#             lr=self.lRate, weight_decay=1e-5
#         )
#         for ep in range(self.maxEpoch):
#             self.encoder.train()
#             for n, batch in enumerate(next_batch_sequence(
#                 self.data, self.batch_size, max_len=self.max_len
#             )):
#                 seq_np, pos_np, _, _, seq_len = batch
#                 aug_np, mask_np, labels = self.item_mask_for_bert(seq_np, seq_len)
#                 seq    = torch.tensor(seq_np, dtype=torch.long, device=device)
#                 aug    = torch.tensor(aug_np, dtype=torch.long, device=device)
#                 pos    = torch.tensor(pos_np, dtype=torch.long, device=device)
#                 mask   = torch.tensor(mask_np, dtype=torch.bool, device=device)
#                 labels = labels.to(device)
#                 optimizer.zero_grad()
#                 # 1) BERT encoding
#                 s_orig = self.encoder(seq, pos)
#                 s_aug  = self.encoder(aug, pos)
#                 # 2) GraphAdapter
#                 pad_mask = (seq == 0)
#                 G, _, _, _ = self.graph_adapter(s_orig, pad_mask)
#                 # 3) Unidirectional KL: KL(softmax(G)||softmax(s_orig))
#                 logG     = F.log_softmax(G, dim=-1)
#                 seq_prob = F.softmax(s_orig, dim=-1)
#                 kl_loss  = F.kl_div(logG, seq_prob, reduction='batchmean')
#                 # 4) Fusion & MLM loss
#                 H = s_aug + G
#                 rec_loss = self.calculate_loss(H, mask, labels)
#                 # 5) L2 reg
#                 reg_loss = self.lambda_w * (self.encoder.item_emb.norm(p=2) ** 2)
#                 loss = rec_loss + self.beta * kl_loss + reg_loss
#                 loss.backward()
#                 nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
#                 optimizer.step()
#                 if n % 50 == 0:
#                     print(f"[Epoch {ep+1} Batch {n}] rec={rec_loss:.4f} kl={kl_loss:.4f} reg={reg_loss:.4f}")
#             self.encoder.eval()
#             self.fast_evaluation(ep)
#
#     def predict(self, seq, pos, seq_len, user_ids=None):
#         device = next(self.encoder.parameters()).device
#         seq_tensor = torch.tensor(seq.copy(), dtype=torch.long, device=device)
#         pos_tensor = torch.tensor(pos.copy(), dtype=torch.long, device=device)
#         # mask last for evaluation
#         for i, L in enumerate(seq_len):
#             if L == self.max_len:
#                 # clone to avoid in-place overlap
#                 row_seq = seq_tensor[i, :L].clone()
#                 row_pos = pos_tensor[i, :L].clone()
#                 seq_tensor[i, :L-1] = row_seq[1:]
#                 pos_tensor[i, :L-1] = row_pos[1:]
#                 seq_tensor[i, L-1] = self.mask_id
#                 pos_tensor[i, L-1] = L
#             else:
#                 seq_tensor[i, L] = self.mask_id
#                 pos_tensor[i, L] = L+1
#         emb      = self.encoder(seq_tensor, pos_tensor)
#         last_idx = torch.tensor([l-1 for l in seq_len], device=device)
#         h_last   = emb[torch.arange(len(seq_len), device=device), last_idx]
#         scores   = h_last @ self.encoder.item_emb.t()
#         return scores.detach().cpu().numpy()
#
#
#
#
# # # #
# # # #
# # # #
# # # #
# # # #
# # # # #
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from base.seq_recommender import SequentialRecommender
from util.sampler import next_batch_sequence
from util.loss_torch import l2_reg_loss
from util.structure import PointWiseFeedForward
from math import floor
import random


# Paper: BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer, CIKM'19

class BERT4Rec(SequentialRecommender):
    def __init__(self, conf, training_set, test_set):
        super(BERT4Rec, self).__init__(conf, training_set, test_set)
        args =self.config['BERT4Rec']
        block_num = int(args['n_blocks'])
        drop_rate = float(args['drop_rate'])
        head_num = int(args['n_heads'])
        self.aug_rate = float(args['mask_rate'])
        self.model = BERT_Encoder(self.data, self.emb_size, self.max_len, block_num,head_num,drop_rate)

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            model.train()
            #self.fast_evaluation(epoch)
            for n, batch in enumerate(next_batch_sequence(self.data, self.batch_size,max_len=self.max_len)):
                seq, pos, y, neg_idx, seq_len = batch
                aug_seq, masked, labels = self.item_mask_for_bert(seq, seq_len, self.aug_rate, self.data.item_num+1)
                seq_emb = model.forward(aug_seq, pos)
                # item mask
                rec_loss = self.calculate_loss(seq_emb,masked,labels)
                batch_loss = rec_loss+ l2_reg_loss(self.reg, model.item_emb)
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 50==0:
                    print('training:', epoch + 1, 'batch', n, 'batch_loss:', batch_loss.item(), 'rec_loss:', rec_loss.item())
            model.eval()
            self.fast_evaluation(epoch)

    def item_mask_for_bert(self,seq,seq_len, mask_ratio, mask_idx):
        augmented_seq = seq.copy()
        masked = np.zeros_like(augmented_seq)
        labels = []
        for i, s in enumerate(seq):
            to_be_masked = random.sample(range(seq_len[i]), max(floor(seq_len[i]*mask_ratio),1))
            masked[i, to_be_masked] = 1
            labels += list(augmented_seq[i, to_be_masked])
            augmented_seq[i, to_be_masked] = mask_idx
        return augmented_seq, masked, np.array(labels)

    def calculate_loss(self, seq_emb, masked, labels):
        seq_emb = seq_emb[masked>0].view(-1, self.emb_size)
        logits = torch.mm(seq_emb, self.model.item_emb.t())
        loss = F.cross_entropy(logits, torch.tensor(labels).to(torch.int64).cuda())/labels.shape[0]
        return loss

    def predict(self,seq, pos,seq_len):
        with torch.no_grad():
            for i,length in enumerate(seq_len):
                if length == self.max_len:
                    seq[i,:length-1] = seq[i,1:]
                    pos[i,:length-1] = pos[i,1:]
                    pos[i, length-1] = length
                    seq[i, length-1] = self.data.item_num+1
                else:
                    pos[i, length] = length+1
                    seq[i,length] = self.data.item_num+1
            seq_emb = self.model.forward(seq,pos)
            last_item_embeddings = [seq_emb[i,last-1,:].view(-1,self.emb_size) for i,last in enumerate(seq_len)]
            score = torch.matmul(torch.cat(last_item_embeddings,0), self.model.item_emb.transpose(0, 1))
        return score.cpu().numpy()

class BERT_Encoder(nn.Module):
    def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
        super(BERT_Encoder, self).__init__()
        self.data = data
        self.emb_size = emb_size
        self.block_num = n_blocks
        self.head_num = n_heads
        self.drop_rate = drop_rate
        self.max_len = max_len
        self._init_model()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num+2, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len+2, self.emb_size)))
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
            new_fwd_layer = PointWiseFeedForward(self.emb_size, self.drop_rate,'gelu')
            self.forward_layers.append(new_fwd_layer)

    def forward(self, seq, pos):
        seq_emb = self.item_emb[seq]
        seq_emb *= self.emb_size ** 0.5
        pos_emb = self.pos_emb[pos]
        seq_emb += pos_emb
        seq_emb = self.emb_dropout(seq_emb)
        timeline_mask = torch.BoolTensor(seq == 0).cuda()
        seq_emb *= ~timeline_mask.unsqueeze(-1)
        # tl = seq_emb.shape[1]
        # attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool).cuda())
        for i in range(len(self.attention_layers)):
            seq_emb = torch.transpose(seq_emb, 0, 1)
            normalized_emb = self.attention_layer_norms[i](seq_emb)
            mha_outputs, _ = self.attention_layers[i](normalized_emb, seq_emb, seq_emb, attn_mask=None)
            seq_emb = normalized_emb + mha_outputs
            seq_emb = torch.transpose(seq_emb, 0, 1)
            seq_emb = self.forward_layer_norms[i](seq_emb)
            seq_emb = self.forward_layers[i](seq_emb)
            seq_emb *= ~timeline_mask.unsqueeze(-1)
        seq_emb = self.last_layer_norm(seq_emb)
        return seq_emb


