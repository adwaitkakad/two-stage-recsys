"""Python wrapper for the C++ HNSW index, plus maximum inner product search on top of it."""
from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

_CPP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cpp")
_LIB_PATH = os.path.join(_CPP_DIR, "libhnsw.so")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    src = os.path.join(_CPP_DIR, "hnsw.cpp")
    if not os.path.exists(_LIB_PATH) or os.path.getmtime(_LIB_PATH) < os.path.getmtime(src):
        subprocess.check_call(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17",
                               "-o", _LIB_PATH, src])
    lib = ctypes.CDLL(_LIB_PATH)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.hnsw_create.restype = ctypes.c_void_p
    lib.hnsw_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    lib.hnsw_free.argtypes = [ctypes.c_void_p]
    lib.hnsw_size.restype = ctypes.c_int
    lib.hnsw_size.argtypes = [ctypes.c_void_p]
    lib.hnsw_add_batch.argtypes = [ctypes.c_void_p, fp, ip, ctypes.c_int, ctypes.c_int]
    lib.hnsw_search_batch.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ip, fp]
    _lib = lib
    return lib


def _fptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _iptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


class HNSWIndex:
    """Approximate nearest neighbours under squared L2 distance."""

    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200, max_elements: int = 100_000,
                 seed: int = 42):
        self._lib = _load()
        self.dim = dim
        self._ptr = self._lib.hnsw_create(dim, M, ef_construction, max_elements, seed)

    def __len__(self):
        return self._lib.hnsw_size(self._ptr)

    def add(self, vectors: np.ndarray, labels: np.ndarray | None = None):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if labels is None:
            labels = np.arange(len(self), len(self) + len(vectors))
        labels = np.ascontiguousarray(labels, dtype=np.int32)
        self._lib.hnsw_add_batch(self._ptr, _fptr(vectors), _iptr(labels), len(vectors), self.dim)

    def search(self, queries: np.ndarray, k: int, ef: int = 64):
        """Returns (labels [n, k], squared distances [n, k]). Missing slots have label -1."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        labels = np.empty((len(queries), k), dtype=np.int32)
        dists = np.empty((len(queries), k), dtype=np.float32)
        self._lib.hnsw_search_batch(self._ptr, _fptr(queries), len(queries), self.dim, k, ef,
                                    _iptr(labels), _fptr(dists))
        return labels, dists

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.hnsw_free(self._ptr)
            self._ptr = None


class MipsIndex:
    """Maximum inner product search using an L2 index.

    ALS scores are inner products, which are not a distance. Appending one extra
    coordinate sqrt(max_norm^2 - |v|^2) to every item makes all items the same length,
    and then the nearest L2 neighbour of [q, 0] is the item with the largest q.v
    (Bachrach et al., 2014).
    """

    def __init__(self, item_vectors: np.ndarray, M: int = 16, ef_construction: int = 200, seed: int = 42):
        v = np.asarray(item_vectors, dtype=np.float32)
        sq = (v * v).sum(axis=1)
        extra = np.sqrt(np.maximum(sq.max() - sq, 0.0))[:, None]
        self.index = HNSWIndex(v.shape[1] + 1, M=M, ef_construction=ef_construction,
                               max_elements=len(v), seed=seed)
        self.index.add(np.hstack([v, extra]))

    def search(self, queries: np.ndarray, k: int, ef: int = 64) -> np.ndarray:
        q = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        q = np.hstack([q, np.zeros((len(q), 1), dtype=np.float32)])
        return self.index.search(q, k, ef)[0]
