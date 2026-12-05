"""Ranking metrics. `ranked` is a list of item ids, `relevant` is a set of item ids."""
import math


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def hit_rate_at_k(ranked, relevant, k):
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def ndcg_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(pos + 2) for pos, it in enumerate(ranked[:k]) if it in relevant)
    ideal = sum(1.0 / math.log2(pos + 2) for pos in range(min(len(relevant), k)))
    return dcg / ideal
