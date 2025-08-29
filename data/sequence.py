import numpy as np
from data.data import Data
from collections import defaultdict, Counter
import torch
import torch.nn.functional as F

def negSamp(temLabel, sampSize, user, items, item_num, item_freq_list):
    """
    从 [0, item_num) 中按概率 item_freq_list 采 sampSize 个负样本，
    并确保不在 items 中。
    """
    pool = np.arange(item_num)
    pw = item_freq_list
    neg = np.random.choice(pool, sampSize, replace=True, p=pw)
    bad = np.isin(neg, items)
    while bad.any():
        neg[bad] = np.random.choice(pool, bad.sum(), replace=True, p=pw)
        bad = np.isin(neg, items)
    return neg

class Sequence(Data):
    def __init__(self, conf, training, test):
        super(Sequence, self).__init__(conf, training, test)
        self.item = {}
        self.id2item = {}
        self.seq = {}
        self.id2seq = {}
        self.test_set = defaultdict(dict)
        self.test_set_item = set()
        self.original_seq = self.__generate_set()
        self.raw_seq_num = len(self.seq)
        self.item_num = len(self.item)

        # 1) 构建 user -> 历史序列 映射，方便快速 lookup
        #    original_seq 中每个元素 (u, items)，这里直接转成 dict
        self.original_seq_map = {u: items for u, items in self.original_seq}

        # 2) 计算 max_time，供时间 embedding 使用
        #    如果 training_data 中带有时间戳 (item, ts) 的话，就提取所有 ts；
        #    否则 fallback 到“用户数”或“序列总条目数”这样的值
        all_times = []
        # 下面示例：如果 self.training_data[u] = [(item, timestamp), ...]
        for u, interactions in self.training_data.items():
            # 如果你的 training_data[u] 只是 [item1, item2, ...]，
            # 那里就没有时间戳，直接跳过。
            if len(interactions) and isinstance(interactions[0], tuple):
                all_times.extend([t for (_, t) in interactions])

        if all_times:
            self.max_time = max(all_times) + 1
        else:
            # 没有时间戳时，fallback 到 original_seq 条目总数
            self.max_time = len(self.original_seq)

        # # —— 生成短期图邻接矩阵列表 adjs ——
        # T = int(conf['SelfGNN']['num_intervals'])
        # n_users = len(self.seq)
        # n_items = self.item_num + 1
        # rows, cols = [], []
        # for user, items in self.original_seq:
        #     u_idx = self.seq[user]
        #     for v in items:
        #         rows.append(u_idx)
        #         cols.append(v)
        # if rows:
        #     indices = torch.LongTensor([rows, cols])
        #     values = torch.ones(len(rows))
        #     adj = torch.sparse_coo_tensor(indices, values, (n_users, n_items))
        # else:
        #     adj = torch.sparse_coo_tensor(
        #         torch.empty((2, 0), dtype=torch.long),
        #         torch.empty((0,)),
        #         (n_users, n_items)
        #     )
        # self.adjs = [adj.coalesce() for _ in range(T)]
        # 计算全局项目出现频率用于负采样
        counts = np.zeros(self.item_num + 1, dtype=np.float32)
        for _, hist in self.original_seq:
            for item in hist:
                counts[item] += 1
        total = counts.sum()
        if total > 0:
            self.item_freq_list = counts / total
        else:
            self.item_freq_list = np.ones(self.item_num + 1, dtype=np.float32) / (self.item_num + 1)

    def __generate_set(self):
        original_sequences = []
        seq_index = len(self.seq)
        item_index = len(self.item) + 1  # 0 as placeholder

        for seq in self.training_data:
            seq_data = self.training_data[seq]
            if len(seq_data) < 2:
                continue

            if seq not in self.seq:
                self.seq[seq] = seq_index
                self.id2seq[seq_index] = seq
                seq_index += 1

            for item in seq_data:
                if item not in self.item:
                    self.item[item] = item_index
                    self.id2item[item_index] = item
                    item_index += 1

            original_sequences.append((seq, [self.item[item] for item in seq_data]))

        for seq in self.test_data:
            if seq in self.seq:
                first_item = self.test_data[seq][0]
                self.test_set[seq][first_item] = 1
                self.test_set_item.add(first_item)

        return original_sequences

    def get_item_id(self, i):
        return self.item.get(i)

    def get_seq_id(self, i):
        return self.seq.get(i)

    @staticmethod
    def group_users_by_activity(interactions, thresholds):
        """
        按历史交互次数给用户分组。
        interactions: Iterable of (user_id, item_id, timestamp) tuples
        thresholds: List of两阈值，如 [10,50]
        返回：dict { user_id: group_name }
        """
        user_counts = Counter([u for u, _, _ in interactions])
        groups = {}
        t1, t2 = thresholds
        for u, cnt in user_counts.items():
            if cnt <= t1:
                groups[u] = 'low'
            elif cnt <= t2:
                groups[u] = 'mid'
            else:
                groups[u] = 'high'
        return groups

    def get_noise_negatives(self, users, seq_lens, noise_size):
        """
        为每个用户按全局频率采 noise_size 个噪声负例。
        返回一个 numpy 数组，shape = [B, noise_size]。
        """
        B = len(users)
        negs = np.zeros((B, noise_size), dtype=np.int64)
        for i, u in enumerate(users):
            # training_data[u] 是完整的正序列
            hist = self.training_data[u][:-1]  # 去掉最后一个正例
            negs[i] = negSamp(
                temLabel=None,
                sampSize=noise_size,
                user=u,
                items=hist,
                item_num=self.item_num + 1,
                item_freq_list=self.item_freq_list
            )
        return negs

    def get_hard_negatives(self, users, seq_lens, hard_size,
                           model_item_embeddings, user_reprs):
        """
        在 noise_negatives 中为每个用户挑 top-hard_size 最难负例。
        - model_item_embeddings: tensor of shape [V, H]
        - user_reprs:         tensor of shape [B, H]，即 batch 中每个用户最后时刻的向量
        返回 LongTensor，shape = [B, hard_size]
        """
        # 先拿到噪声
        noise = self.get_noise_negatives(users, seq_lens, hard_size * 2)
        # 转为 tensor 并提取它们的 embedding
        noise_tensor = torch.LongTensor(noise).to(user_reprs.device)  # [B, 2*hard_size]
        neg_emb = model_item_embeddings(noise_tensor)  # [B, 2*hard_size, H]

        # 计算余弦相似度，取最难的 top-K
        # user_reprs: [B, H] -> [B, 1, H]
        anchor = user_reprs.unsqueeze(1)
        sim = F.cosine_similarity(anchor, neg_emb, dim=-1)  # [B, 2*hard_size]
        _, idx = sim.topk(hard_size, dim=1, largest=True)  # [B, hard_size]

        # gather 硬负例 id
        hard = noise_tensor.gather(1, idx)  # [B, hard_size]
        return hard.cpu().numpy()
