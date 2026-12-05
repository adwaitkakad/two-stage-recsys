"""Implicit-feedback ALS (Hu, Koren, Volinsky, 2008), written with NumPy only."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _solve_side(R: sparse.csr_matrix, Y: np.ndarray, reg: float, alpha: float) -> np.ndarray:
    """Recomputes one side's factors with the other side (Y) held fixed.

    For a row with observed set S the closed form is
        x = (YtY + alpha * Ys^T Ys + reg * I)^-1 * (1 + alpha) * sum(Ys)
    YtY is shared by every row, so each row only pays for its own observed items.
    """
    k = Y.shape[1]
    YtY = Y.T @ Y + reg * np.eye(k, dtype=Y.dtype)
    X = np.zeros((R.shape[0], k), dtype=Y.dtype)
    indptr, indices = R.indptr, R.indices
    for row in range(R.shape[0]):
        cols = indices[indptr[row]:indptr[row + 1]]
        if len(cols) == 0:
            continue
        Ys = Y[cols]
        A = YtY + alpha * (Ys.T @ Ys)
        b = (1.0 + alpha) * Ys.sum(axis=0)
        X[row] = np.linalg.solve(A, b)
    return X


def fit_als(R: sparse.csr_matrix, factors: int = 64, reg: float = 0.05, alpha: float = 20.0,
            iters: int = 12, seed: int = 0):
    """R is a binary users x items matrix. Returns (user_factors, item_factors) as float32."""
    rng = np.random.default_rng(seed)
    R = R.tocsr()
    Rt = R.T.tocsr()
    U = (0.01 * rng.normal(size=(R.shape[0], factors))).astype(np.float64)
    V = (0.01 * rng.normal(size=(R.shape[1], factors))).astype(np.float64)
    for _ in range(iters):
        U = _solve_side(R, V, reg, alpha)
        V = _solve_side(Rt, U, reg, alpha)
    return U.astype(np.float32), V.astype(np.float32)


def implicit_loss(R: sparse.csr_matrix, U: np.ndarray, V: np.ndarray, reg: float, alpha: float) -> float:
    """Full weighted squared loss. Dense, so use it on small matrices only (tests)."""
    P = np.asarray(R.todense(), dtype=np.float64)
    C = 1.0 + alpha * P
    err = P - U.astype(np.float64) @ V.astype(np.float64).T
    return float((C * err * err).sum() + reg * ((U ** 2).sum() + (V ** 2).sum()))
