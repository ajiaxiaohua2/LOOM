from collections import Counter

def get_tail_items(interactions, tail_threshold):
    item_counts = Counter([i for _, i, _ in interactions])
    return {item for item, cnt in item_counts.items() if cnt <= tail_threshold}