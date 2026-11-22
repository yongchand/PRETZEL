#!/usr/bin/env python3
"""
fplib.py -- count-based ECFP4 fingerprints, stored compactly, compared by MinMax Tanimoto.

Why this file exists
--------------------
The novelty analysis compares a few hundred benchmark peptides against every molecule in
the PDB.  That is a small query set against a very large reference set, so the reference
side dictates the design:

* **Storage.**  A folded count fingerprint is mostly zeros for a small ligand and mostly
  non-zero for a 300-residue protein, so the reference matrix is kept in CSR form
  (``indptr`` / ``indices`` / ``data``) rather than dense.  At the default 2048 bits the
  bit index fits in ``uint16`` and the per-bit count fits in ``uint16``, so one non-zero
  costs four bytes.

* **The metric.**  Count fingerprints need MinMax Tanimoto, not the bit-vector Tanimoto::

      S(a, b) = sum_i min(a_i, b_i) / sum_i max(a_i, b_i)

  Writing ``T(x)`` for the total count of ``x``, ``sum(max) = T(a) + T(b) - sum(min)``, so
  only ``sum(min)`` has to be computed per pair -- and ``sum(min)`` only involves bits
  where *both* are non-zero.  Walking the reference CSR and gathering the query's dense
  vector is therefore the whole kernel: one ``np.minimum`` plus one ``np.add.reduceat``.

* **The pruning bound.**  ``sum(min) <= min(T(a), T(b))`` and ``sum(max) >= max(T(a), T(b))``,
  so::

      S(a, b) <= min(T(a), T(b)) / max(T(a), T(b))

  This is *exact*, not a heuristic: a molecule whose total count is ten times the query's
  can never score above 0.1, whatever its chemistry.  :func:`top_k` sorts the reference
  once by total count, which makes ``{b : bound(a, b) >= t}`` a contiguous slice, and then
  only widens that slice until the bound at its edge drops below the k-th best score found
  so far.  The answer is identical to a full scan; only the work is smaller.

  The same bound is worth keeping in mind when reading the results: MinMax Tanimoto
  already discounts a size mismatch, so a size filter on the reference set changes the
  *nearest neighbour* far less than one might expect.  It changes the *distribution*
  a lot, which is why the t-SNE figure is drawn both ways.

Everything here is numpy + RDKit.  No scipy, no sklearn -- those are only needed by the
plotting script, so the archive-scale steps can run in a bare environment.
"""
from __future__ import annotations

import gzip
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_RADIUS = 2  # ECFP4 == Morgan radius 2
DEFAULT_NBITS = 2048


# --------------------------------------------------------------------------------------
# fingerprints
# --------------------------------------------------------------------------------------


def morgan_generator(radius: int = DEFAULT_RADIUS, nbits: int = DEFAULT_NBITS):
    """A count-fingerprint generator.  Imported lazily so fplib is usable without RDKit."""
    from rdkit.Chem import rdFingerprintGenerator as rfg

    return rfg.GetMorganGenerator(radius=radius, fpSize=nbits)


def count_fingerprint(mol, generator, nbits: int) -> Tuple[np.ndarray, np.ndarray]:
    """``mol`` -> (bit indices, counts), both sorted by bit index, both non-empty or empty.

    Counts are clipped to 65535 so they fit ``uint16``.  Nothing in the PDB comes close --
    the largest single chain folds to a few thousand per bit -- but a silent wrap would be
    an invisible correctness bug, so it is a clip and not a cast.
    """
    vec = generator.GetCountFingerprintAsNumPy(mol)  # uint32, length nbits
    idx = np.nonzero(vec)[0]
    if idx.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    cnt = vec[idx]
    if cnt.max() > 65535:
        cnt = np.minimum(cnt, 65535)
    return idx.astype(np.int64), cnt.astype(np.int64)


# --------------------------------------------------------------------------------------
# the CSR matrix
# --------------------------------------------------------------------------------------


@dataclass
class CountFPMatrix:
    """Count fingerprints for many molecules, one per row, in CSR layout.

    ``total[i]`` is the sum of row ``i``'s counts.  It is stored rather than recomputed
    because every similarity and every pruning decision needs it.
    """

    indptr: np.ndarray  # int64, length n + 1
    indices: np.ndarray  # uint16 (nbits <= 65536) or int32
    data: np.ndarray  # uint16
    total: np.ndarray  # int64, length n
    nbits: int

    @property
    def n(self) -> int:
        return int(self.indptr.size - 1)

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    def row(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        a, b = int(self.indptr[i]), int(self.indptr[i + 1])
        return self.indices[a:b], self.data[a:b]

    def dense_row(self, i: int) -> np.ndarray:
        """One row as a dense ``int32`` vector -- the form the MinMax kernel gathers from."""
        out = np.zeros(self.nbits, np.int32)
        idx, dat = self.row(i)
        out[idx] = dat
        return out

    def gather(self, rows: Sequence[int]) -> "CountFPMatrix":
        """A new matrix holding ``rows``, in that order.

        Vectorised rather than row-by-row: :meth:`sorted_by_total` gathers the entire
        reference set, and a Python loop over a few hundred thousand rows is minutes.
        """
        rows = np.asarray(rows, dtype=np.int64)
        starts = self.indptr[rows]
        lengths = (self.indptr[rows + 1] - starts).astype(np.int64)
        indptr = np.zeros(rows.size + 1, np.int64)
        np.cumsum(lengths, out=indptr[1:])
        # for each output position, which input position it comes from
        take = np.arange(int(indptr[-1]), dtype=np.int64)
        take += np.repeat(starts - indptr[:-1], lengths)
        return CountFPMatrix(
            indptr=indptr,
            indices=self.indices[take],
            data=self.data[take],
            total=self.total[rows],
            nbits=self.nbits,
        )

    def sorted_by_total(self) -> Tuple["CountFPMatrix", np.ndarray]:
        """Reorder rows by ascending total count; returns the new matrix and the row order.

        This is what turns the pruning bound into a contiguous slice -- see the module
        docstring.
        """
        order = np.argsort(self.total, kind="stable")
        return self.gather(order), order

    def save(self, path: str) -> None:
        np.savez(
            path,
            indptr=self.indptr,
            indices=self.indices,
            data=self.data,
            total=self.total,
            nbits=np.array([self.nbits], np.int64),
        )

    @staticmethod
    def load(path: str) -> "CountFPMatrix":
        with np.load(path) as z:
            return CountFPMatrix(
                indptr=z["indptr"],
                indices=z["indices"],
                data=z["data"],
                total=z["total"],
                nbits=int(z["nbits"][0]),
            )


class CountFPBuilder:
    """Accumulate rows, then :meth:`finish` into a :class:`CountFPMatrix`."""

    def __init__(self, nbits: int = DEFAULT_NBITS):
        self.nbits = nbits
        self._idx: List[np.ndarray] = []
        self._dat: List[np.ndarray] = []
        self._len: List[int] = []

    def add(self, idx: np.ndarray, cnt: np.ndarray) -> None:
        self._idx.append(idx)
        self._dat.append(cnt)
        self._len.append(int(idx.size))

    def __len__(self) -> int:
        return len(self._len)

    def finish(self) -> CountFPMatrix:
        n = len(self._len)
        indptr = np.zeros(n + 1, np.int64)
        np.cumsum(np.asarray(self._len, np.int64), out=indptr[1:])
        idx_dtype = np.uint16 if self.nbits <= 65536 else np.int32
        indices = (
            np.concatenate(self._idx).astype(idx_dtype)
            if n
            else np.empty(0, idx_dtype)
        )
        data = (
            np.minimum(np.concatenate(self._dat), 65535).astype(np.uint16)
            if n
            else np.empty(0, np.uint16)
        )
        if n and int(np.min(np.diff(indptr))) <= 0:
            raise ValueError("empty fingerprints are not storable: the MinMax kernel's "
                             "np.add.reduceat misreads a zero-length row")
        total = (
            np.add.reduceat(data.astype(np.int64), indptr[:-1])
            if n
            else np.zeros(0, np.int64)
        )
        return CountFPMatrix(indptr, indices, data, total, self.nbits)


# --------------------------------------------------------------------------------------
# MinMax Tanimoto
# --------------------------------------------------------------------------------------


def minmax_block(
    mat: CountFPMatrix, a: int, b: int, qdense: np.ndarray, tq: int
) -> np.ndarray:
    """MinMax Tanimoto of one query against rows ``[a, b)`` of ``mat``.

    ``qdense`` is the query as a dense ``int32`` vector of length ``mat.nbits``; ``tq`` is
    its total count.  Rows must be non-empty (:class:`CountFPBuilder` callers drop empty
    fingerprints), because ``np.add.reduceat`` misreads a zero-length segment.
    """
    if b <= a:
        return np.empty(0, np.float32)
    s, e = int(mat.indptr[a]), int(mat.indptr[b])
    if e == s:
        return np.zeros(b - a, np.float32)
    gathered = qdense[mat.indices[s:e]]
    vals = np.minimum(mat.data[s:e], gathered)  # int32: uint16 vs int32 promotes
    summin = np.add.reduceat(vals, mat.indptr[a:b] - s).astype(np.float64)
    summax = tq + mat.total[a:b] - summin
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(summax > 0, summin / summax, 0.0)
    return sims.astype(np.float32)


def minmax_all(
    mat: CountFPMatrix, qdense: np.ndarray, tq: int, chunk_rows: int = 20000
) -> np.ndarray:
    """MinMax Tanimoto of one query against every row, in bounded-memory chunks."""
    out = np.empty(mat.n, np.float32)
    for a in range(0, mat.n, chunk_rows):
        b = min(a + chunk_rows, mat.n)
        out[a:b] = minmax_block(mat, a, b, qdense, tq)
    return out


@dataclass
class SearchResult:
    rows: np.ndarray  # int64, reference row ids, best first
    sims: np.ndarray  # float32, matching similarities
    scanned: int  # how many reference rows the pruned search actually scored


def top_k(
    mat: CountFPMatrix,
    qdense: np.ndarray,
    tq: int,
    k: int = 5,
    allowed: Optional[np.ndarray] = None,
    seed_ratio: float = 0.5,
    chunk_rows: int = 20000,
) -> SearchResult:
    """Exact top-``k`` MinMax neighbours of one query, using the total-count bound.

    ``mat`` **must** be sorted by ascending ``total`` (see
    :meth:`CountFPMatrix.sorted_by_total`), which is what makes the qualifying set a
    contiguous slice.  ``allowed`` is an optional boolean mask over rows -- masked-out rows
    are scored but never returned, which costs a little work and keeps the code honest
    about the bound (the bound is a property of the metric, not of the filter).

    The search starts on the window where the bound is at least ``seed_ratio``, then
    widens to whatever the k-th best score so far allows.  Since that score only rises,
    the window only has to be widened, never revisited.
    """
    if mat.n == 0:
        return SearchResult(np.empty(0, np.int64), np.empty(0, np.float32), 0)
    if tq <= 0:
        return SearchResult(np.empty(0, np.int64), np.empty(0, np.float32), 0)

    tot = mat.total
    best_rows: List[int] = []
    best_sims: List[float] = []
    scanned = 0

    def kth() -> float:
        if len(best_sims) < k:
            return 0.0
        return float(best_sims[k - 1])

    def evaluate(a: int, b: int) -> None:
        nonlocal scanned, best_rows, best_sims
        if b <= a:
            return
        scanned += b - a
        for c0 in range(a, b, chunk_rows):
            c1 = min(c0 + chunk_rows, b)
            sims = minmax_block(mat, c0, c1, qdense, tq)
            if allowed is not None:
                sims = np.where(allowed[c0:c1], sims, -1.0)
            m = min(k, sims.size)
            part = np.argpartition(-sims, m - 1)[:m] if sims.size > m else np.arange(sims.size)
            for j in part:
                if sims[j] < 0:
                    continue
                best_rows.append(c0 + int(j))
                best_sims.append(float(sims[j]))
            if len(best_rows) > 4 * k:
                order = np.argsort(-np.asarray(best_sims), kind="stable")[:k]
                best_rows = [best_rows[i] for i in order]
                best_sims = [best_sims[i] for i in order]

    def window(thr: float) -> Tuple[int, int]:
        if thr <= 0.0:
            return 0, mat.n
        lo = np.searchsorted(tot, tq * thr, side="left")
        hi = np.searchsorted(tot, tq / thr, side="right")
        return int(lo), int(hi)

    a, b = window(seed_ratio)
    evaluate(a, b)
    order = np.argsort(-np.asarray(best_sims), kind="stable")[:k] if best_sims else []
    best_rows = [best_rows[i] for i in order]
    best_sims = [best_sims[i] for i in order]

    while True:
        na, nb = window(kth())
        if na >= a and nb <= b:
            break
        if na < a:
            evaluate(na, a)
        if nb > b:
            evaluate(b, nb)
        a, b = min(a, na), max(b, nb)
        order = np.argsort(-np.asarray(best_sims), kind="stable")[:k] if best_sims else []
        best_rows = [best_rows[i] for i in order]
        best_sims = [best_sims[i] for i in order]

    order = np.argsort(-np.asarray(best_sims), kind="stable")[:k] if best_sims else []
    rows = np.asarray([best_rows[i] for i in order], np.int64)
    sims = np.asarray([best_sims[i] for i in order], np.float32)
    return SearchResult(rows, sims, scanned)


# --------------------------------------------------------------------------------------
# small shared utilities
# --------------------------------------------------------------------------------------


def open_maybe_gzip(path: str, mode: str = "rt"):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8" if "t" in mode else None)
    return open(path, mode, encoding="utf-8" if "t" in mode else None)




