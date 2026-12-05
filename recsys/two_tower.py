"""Two tower retrieval model in PyTorch.

One network embeds users, another embeds items, and the score is their dot product.
Training uses in-batch sampled softmax with the logQ popularity correction
(Yi et al., "Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations", 2019).

It returns (user_vectors, item_vectors) just like fit_als, so the HNSW index,
the feature code and the ranker work with it unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse


class UserTower(nn.Module):
    def __init__(self, n_users: int, dim: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(n_users, hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        nn.init.normal_(self.embedding.weight, std=0.05)

    def forward(self, user_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(self.embedding(user_ids)), dim=-1)


class ItemTower(nn.Module):
    """Item id embedding plus a projection of the item's genres.

    The genre path lets items with few interactions borrow strength from similar items.
    """

    def __init__(self, n_items: int, n_genres: int, dim: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(n_items, hidden)
        self.genre_proj = nn.Linear(n_genres, hidden, bias=False)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        nn.init.normal_(self.embedding.weight, std=0.05)

    def forward(self, item_ids: torch.Tensor, genres: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(self.embedding(item_ids) + self.genre_proj(genres)), dim=-1)


def sampled_softmax_loss(user_vecs, item_vecs, item_ids, log_q, temperature):
    """Every other item in the batch acts as a negative for each (user, item) pair.

    Popular items show up as negatives more often than they should, which would push
    them down unfairly. Subtracting log(sampling probability) removes that bias.
    If the same item appears twice in a batch, the copy is masked so a true positive
    is never used as a negative.
    """
    logits = user_vecs @ item_vecs.T / temperature - log_q[item_ids][None, :]
    not_self = ~torch.eye(len(item_ids), dtype=torch.bool, device=item_ids.device)
    duplicate = (item_ids[:, None] == item_ids[None, :]) & not_self
    logits = logits.masked_fill(duplicate, float("-inf"))
    labels = torch.arange(len(item_ids), device=logits.device)
    return F.cross_entropy(logits, labels)


def fit_two_tower(R: sparse.csr_matrix, item_genres: np.ndarray, factors: int = 64, hidden: int = 128,
                  epochs: int = 15, batch_size: int = 2048, lr: float = 1e-3, weight_decay: float = 1e-6,
                  temperature: float = 0.07, seed: int = 0, verbose: bool = True):
    """R is a binary users x items matrix. Returns (user_vectors, item_vectors) as float32, unit length."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_users, n_items = R.shape

    coo = R.tocoo()
    users = torch.from_numpy(coo.row.astype(np.int64))
    items = torch.from_numpy(coo.col.astype(np.int64))
    genres = torch.from_numpy(np.asarray(item_genres, dtype=np.float32)).to(device)

    counts = np.bincount(coo.col, minlength=n_items).astype(np.float64)
    log_q = torch.from_numpy(np.log((counts + 1.0) / (counts.sum() + n_items)).astype(np.float32)).to(device)

    user_tower = UserTower(n_users, factors, hidden).to(device)
    item_tower = ItemTower(n_items, genres.shape[1], factors, hidden).to(device)
    params = list(user_tower.parameters()) + list(item_tower.parameters())
    optimiser = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    generator = torch.Generator().manual_seed(seed)
    n = len(users)
    for epoch in range(epochs):
        user_tower.train()
        item_tower.train()
        order = torch.randperm(n, generator=generator)
        total, batches = 0.0, 0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:
                continue
            u = users[idx].to(device)
            i = items[idx].to(device)
            loss = sampled_softmax_loss(user_tower(u), item_tower(i, genres[i]), i, log_q, temperature)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item()
            batches += 1
        if verbose:
            print(f"  two tower epoch {epoch + 1:2d}/{epochs} loss={total / max(batches, 1):.4f}")

    user_tower.eval()
    item_tower.eval()
    with torch.no_grad():
        U = user_tower(torch.arange(n_users, device=device)).cpu().numpy()
        V = item_tower(torch.arange(n_items, device=device), genres).cpu().numpy()
    return U.astype(np.float32), V.astype(np.float32)
