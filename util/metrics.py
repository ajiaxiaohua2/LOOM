# 文件：util/metrics.py
from collections import Counter

def get_tail_items(interactions, tail_threshold):
    """
    找出在训练集中出现次数 ≤ tail_threshold 的物品ID集合，
    用于评价覆盖率（Coverage of long-tail）。
    interactions: Iterable of (user_id, item_id, timestamp)
    tail_threshold: 交互次数上限
    返回：Set of tail item_id
    """
    item_counts = Counter([i for _, i, _ in interactions])
    return {item for item, cnt in item_counts.items() if cnt <= tail_threshold}