

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from random import shuffle

from base.seq_recommender import SequentialRecommender
from util.loss_torch import l2_reg_loss
from util.structure import PointWiseFeedForward
from model.sequential.GraphAdapter import GraphAdapter

def negSamp(temLabel, sampSize, user, items, item_num, item_freq_list):
    pool = np.arange(item_num)
    pw = item_freq_list
    neg = np.random.choice(pool, sampSize, replace=True, p=pw)
    bad = np.isin(neg, items)
    while bad.any():
        neg[bad] = np.random.choice(pool, bad.sum(), replace=True, p=pw)
        bad = np.isin(neg, items)
    return neg

def next_batch_sequence(data, batch_size, max_len=50):
    training_data = data.original_seq
    shuffle(training_data)
    ptr, N = 0, len(training_data)
    while ptr < N:
        end = min(ptr + batch_size, N)
        B = end - ptr
        users = []
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        seq_len = []
        for i in range(B):
            u, hist = training_data[ptr + i]
            users.append(u)
            L = min(len(hist) - 1, max_len)
            seq[i, :L] = hist[-L-1:-1]
            pos[i, :L] = np.arange(1, L + 1)
            seq_len.append(L)
        ptr = end
        yield users, seq, pos, np.array(seq_len, dtype=int)

def next_batch_sequence_for_test(data, batch_size, max_len=50):
    sequences = data.original_seq
    ptr, N = 0, len(sequences)
    while ptr < N:
        end = min(ptr + batch_size, N)
        B = end - ptr
        users = []
        seq = np.zeros((B, max_len), dtype=int)
        pos = np.zeros((B, max_len), dtype=int)
        seq_len = []
        for i in range(B):
            u, hist = sequences[ptr + i]
            users.append(u)
            L = min(len(hist), max_len)
            seq[i, :L] = hist[-L:]
            pos[i, :L] = np.arange(1, L + 1)
            seq_len.append(L)
        ptr = end
        yield users, seq, pos, np.array(seq_len, dtype=int)

class FENRecModel(nn.Module):
    """
    Transformer encoder adapted from SASRec for FENRec
    """
    def __init__(self, data, emb_size, max_len, n_blocks, n_heads, drop_rate):
        super().__init__()
        self.data = data
        self.emb_size = emb_size
        self.block_num = n_blocks
        self.head_num = n_heads
        self.drop_rate = drop_rate
        self.max_len = max_len
        self._init_model()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        self.item_emb = nn.Parameter(initializer(torch.empty(self.data.item_num + 1, self.emb_size)))
        self.pos_emb = nn.Parameter(initializer(torch.empty(self.max_len + 1, self.emb_size)))
        self.attn_ln = nn.ModuleList()
        self.attn = nn.ModuleList()
        self.ffn_ln = nn.ModuleList()
        self.ffn = nn.ModuleList()
        self.dropout = nn.Dropout(self.drop_rate)
        self.final_ln = nn.LayerNorm(self.emb_size, eps=1e-8)

        for _ in range(self.block_num):
            self.attn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
            self.attn.append(nn.MultiheadAttention(self.emb_size, self.head_num, self.drop_rate))
            self.ffn_ln.append(nn.LayerNorm(self.emb_size, eps=1e-8))
            self.ffn.append(PointWiseFeedForward(self.emb_size, self.drop_rate))

    def forward(self, seq, pos):
        # embedding + position + dropout
        emb = self.item_emb[seq] * (self.emb_size ** 0.5)
        emb = emb + self.pos_emb[pos]
        emb = self.dropout(emb)

        # mask padding
        mask = (seq == 0)
        emb = emb * (~mask.unsqueeze(-1))

        # causal mask for autoregressive
        L = emb.size(1)
        attn_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=emb.device))

        x = emb
        for ln1, mha, ln2, ffn in zip(self.attn_ln, self.attn, self.ffn_ln, self.ffn):
            h = ln1(x.transpose(0, 1))
            out, _ = mha(h, h, h, attn_mask=attn_mask, key_padding_mask=mask)
            x = (h + out).transpose(0, 1)
            x = ln2(x)
            x = ffn(x)
            x = x * (~mask.unsqueeze(-1))

        return self.final_ln(x)

class FENRec(SequentialRecommender):
    """
    FENRec: Future-aware with Enduring Negatives + GraphAdapter Enhancement
    """
    def __init__(self, conf, training_set, test_set):
        super().__init__(conf, training_set, test_set)
        args = self.config['FENRec']
        # 超参数
        self.gamma = float(args['gamma'])
        self.lam = float(args['lambda'])
        self.mu = float(args['mu'])
        self.m = float(args['m'])
        self.tau1 = float(args['tau1'])
        self.tau2 = float(args['tau2'])
        self.alpha = float(args['alpha'])
        self.beta = float(args.get('beta', 0.1))
        self.warmup_epochs = int(args['warmup_epochs'])
        blocks = int(args['n_blocks'])
        heads = int(args['n_heads'])
        rate = float(args['drop_rate'])

        self.model = FENRecModel(self.data, self.emb_size, self.max_len, blocks, heads, rate).cuda()
        self.graph_adapter = GraphAdapter(self.emb_size).cuda()

    def train(self):
        model = self.model
        graph_adapter = self.graph_adapter
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(graph_adapter.parameters()),
            lr=self.lRate
        )

        for epoch in range(self.maxEpoch):
            model.train()
            use_end = epoch >= self.warmup_epochs

            for n, (users, seq_np, pos_np, seq_len) in enumerate(
                    next_batch_sequence(self.data, self.batch_size, self.max_len)):

                seq = torch.LongTensor(seq_np).cuda()
                pos = torch.LongTensor(pos_np).cuda()
                labels = self._time_dependent_soft_labels(users, seq_len).cuda()

                emb1 = model(seq, pos)
                emb2 = model(seq, pos)
                idx = torch.arange(seq.size(0), device=seq.device)
                h1 = emb1[idx, seq_len - 1]
                h2 = emb2[idx, seq_len - 1]

                pad_mask = (seq == 0)
                G, P, _, _ = graph_adapter(emb1, pad_mask)
                kl_loss = F.kl_div(
                    F.log_softmax(G, dim=-1),
                    F.softmax(P, dim=-1),
                    reduction='batchmean'
                )

                H = emb1 + G
                H_last = H[idx, seq_len - 1]
                rec_logits = torch.matmul(H_last, model.item_emb.T)
                loss_rec = self._rec_loss(rec_logits, labels)

                loss_cl = self._contrastive_loss(h1, h2, use_end)

                reg_loss = l2_reg_loss(self.reg, model.item_emb)

                loss = loss_rec + self.alpha * loss_cl + self.beta * kl_loss + reg_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if n % 50 == 0:
                    print(f"Epoch {epoch+1} Batch {n} | Rec={loss_rec:.4f} | CL={loss_cl:.4f} | "
                          f"KL={kl_loss:.4f} | Reg={reg_loss:.4f}")

            model.eval()
            self.fast_evaluation(epoch)

    def predict(self, seq, pos, seq_len):
        if not isinstance(seq, torch.Tensor):
            seq = torch.LongTensor(seq).to(next(self.model.parameters()).device)
        if not isinstance(pos, torch.Tensor):
            pos = torch.LongTensor(pos).to(next(self.model.parameters()).device)

        with torch.no_grad():
            emb = self.model(seq, pos)
            pad_mask = (seq == 0)
            G, _, _, _ = self.graph_adapter(emb, pad_mask)
            H = emb + G
            idx = torch.arange(H.size(0), device=H.device)
            last_embs = [H[i, l - 1] for i, l in enumerate(seq_len)]
            scores = torch.matmul(torch.stack(last_embs), self.model.item_emb.T)

        return scores.cpu().numpy()

    def _time_dependent_soft_labels(self, users, seq_lens):
        B = len(users)
        num_items = self.data.item_num + 1
        soft = torch.zeros(B, num_items)
        for i, u in enumerate(users):
            full_seq = self.data.training_data[u]
            t = seq_lens[i]
            future = full_seq[t:t + 3]
            if not future:
                continue
            weights = [self.gamma ** j for j in range(len(future))]
            norm = sum(weights)
            for j, item in enumerate(future):
                idx = self.data.item[item]
                soft[i, idx] = weights[j] / norm
        return soft

    def _contrastive_loss(self, h_anchor, h_pos, use_enduring):
        B, D = h_anchor.shape
        h_tilde = F.normalize(h_anchor, p=2, dim=1)
        h_pos_tilde = F.normalize(h_pos, p=2, dim=1)
        sim_pos = (h_tilde * h_pos_tilde).sum(dim=1) / self.tau1

        raw = h_anchor
        mask_eye = ~torch.eye(B, dtype=torch.bool, device=raw.device)
        raw_neg = raw.unsqueeze(1).expand(B, B, D)[mask_eye].view(B, B - 1, D)
        neg_tilde = F.normalize(raw_neg, p=2, dim=2)
        sim_neg = (h_tilde.unsqueeze(1) * neg_tilde).sum(dim=2) / self.tau1

        if use_enduring:
            raw_neg_norm = raw_neg.norm(p=2, dim=2)
            m = self.lam * h_tilde.unsqueeze(1) + (1 - self.lam) * neg_tilde
            m_normed = F.normalize(m, p=2, dim=2)
            h_prime = m_normed * raw_neg_norm.unsqueeze(2)
            sim_neg = (h_tilde.unsqueeze(1) * h_prime).sum(dim=2) / self.tau1

        s_pos = torch.tanh(sim_pos / self.tau2)
        s_neg = torch.tanh(sim_neg / self.tau2)
        num = torch.exp(sim_pos * s_pos)
        denom = num + self.mu * torch.exp(sim_neg * (s_neg + self.m)).sum(dim=1)
        return -torch.log(num / denom).mean()

    def _rec_loss(self, logits, soft_labels):
        logp = F.log_softmax(logits, dim=-1)
        return - (soft_labels * logp).sum(dim=1).mean()