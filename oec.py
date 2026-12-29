"""Ordered Evidence Calibration (OEC) for short, non-repeating item histories."""

from numbers import Integral

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

__all__ = ["OEC"]
_WIDTH = 10


def _histories(rows, n):
    """Canonical left padding makes equivalent histories share a fold."""
    rows = list(rows)
    if not rows:
        raise ValueError("Provide at least one history.")
    h = np.full((len(rows), _WIDTH), n, dtype=np.int64)
    for i, row in enumerate(rows):
        ids = np.asarray(row)
        if ids.ndim != 1 or not 1 <= ids.size <= _WIDTH or ids.dtype.kind not in "iu":
            raise ValueError(f"History {i} must contain 1 to {_WIDTH} integer IDs.")
        if np.any(ids < 0) or np.any(ids > n):
            raise ValueError(f"Item ID out of range in history {i}.")
        h[i, -ids.size:] = ids
    if np.any(h[:, -1] == n) or np.any((h[:, 1:] == n) & (h[:, :-1] != n)):
        raise ValueError("Each row needs an item. Padding is allowed only on the left.")
    ordered = np.sort(h, axis=1)
    if np.any((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] < n)):
        raise ValueError("Repeated items within a history are not supported.")
    return h


def _csr(rows, cols, values, shape):
    return csr_matrix((np.asarray(values, dtype=np.float32), (rows, cols)), shape=shape)


def _map(matrix, func):
    out = matrix.copy()
    out.data = func(out.data).astype(np.float32)
    out.eliminate_zeros()
    return out


def _phi(matrix):
    return _map(matrix, lambda x: x * np.log1p(x))


def _log(matrix):
    return _map(matrix, np.log1p)


def _top(scores, k, positive=False):
    """Descending score, ascending ID, including ties across the cutoff."""
    k = min(k, scores.shape[1])
    ids = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    best = np.take_along_axis(scores, ids, axis=1)
    cutoff = best.min(axis=1, keepdims=True)
    partial = (scores == cutoff).sum(1) > (best == cutoff).sum(1)
    for i in np.flatnonzero(partial):
        above = np.flatnonzero(scores[i] > cutoff[i])
        tied = np.flatnonzero(scores[i] == cutoff[i])
        ids[i] = np.r_[above, tied[:k - len(above)]]
    values = np.take_along_axis(scores, ids, axis=1)
    ids = np.take_along_axis(ids, np.lexsort((ids, -values)), axis=1)
    if positive:
        ids[np.take_along_axis(scores, ids, axis=1) <= 0] = -1
    return ids.astype(np.int32)


class _Index:
    """Sparse statistics over training histories with the observed endpoint appended."""

    def __init__(self, histories, targets, n, c):
        self.n = n
        records = np.column_stack((histories, targets))
        row, col = np.nonzero(records < n)
        items = records[row, col]
        freq = np.bincount(items, minlength=n).astype(np.float32)
        self.rate = np.log1p(freq)
        self.terminal = np.log1p(np.bincount(targets, minlength=n).astype(np.float32))
        self.shrink = c * np.median(freq[freq > 0])

        # An event identifies one occurrence (record, position), even when
        # different training records contain the same destination item.
        events = np.arange(records.size).reshape(records.shape)
        edges = []
        for g in range(1, records.shape[1]):
            left, right = records[:, :-g], records[:, g:]
            valid = (left < n) & (right < n)
            edges.append((left[valid], right[valid], events[:, g:][valid],
                          np.full(valid.sum(), g)))
        src, dst, event, gap = map(np.concatenate, zip(*edges))
        self.destination = _csr(events[row, col], items, np.ones(len(row)), (records.size, n))
        self.evidence = _csr(src, event, 1 / np.sqrt(gap), (n, records.size))

        shape = (n, n)
        self.count = _csr(src, dst, np.ones(len(gap)), shape)
        self.inverse = _csr(src, dst, 1 / gap, shape)
        self.root = _csr(src, dst, 1 / np.sqrt(gap), shape)
        self.log_root = _log(self.root)
        adj = gap == 1
        self.adjacent = _csr(src[adj], dst[adj], np.ones(adj.sum()), shape)
        self.endpoint = _csr(histories[:, -1], targets, np.ones(len(targets)), shape)
        self.normalized = self.inverse.multiply((1 / (freq + self.shrink))[:, None]).tocsr()
        self.rare = self.root.multiply((self.shrink / (freq + self.shrink))[:, None]).tocsr()
        step = self.adjacent.multiply((1 / (freq + 1))[:, None]).tocsr()
        self.bridge = self.adjacent @ step
        self.bridge.setdiag(0)
        self.bridge.eliminate_zeros()
        self.aligned = [
            _csr(src, dst, 1 / (1 + abs(gap - d)), shape) for d in range(1, _WIDTH + 1)
        ]

    def features(self, h):
        shape = (len(h), self.n)
        rows, cols = np.nonzero(h < self.n)
        source = h[rows, cols]
        age = h.shape[1] - cols
        weights = _csr(rows, source, 1 / age, shape)
        unweighted = _csr(rows, source, np.ones(len(age)), shape)
        squared = _csr(rows, source, 1 / (age * age), shape)
        last = _csr(np.arange(len(h)), h[:, -1], np.ones(len(h)), shape)

        ordered = weights @ self.count
        total = weights @ self.root
        normalized = (weights @ self.normalized) * self.shrink
        reverse = weights @ self.root.T
        bridge = weights @ self.bridge
        aligned = csr_matrix(shape, dtype=np.float32)
        edge_cost = csr_matrix(shape, dtype=np.float32)
        for d, kernel in enumerate(self.aligned, 1):
            r = np.flatnonzero(h[:, -d] < self.n)
            if not len(r):
                continue
            ids = h[r, -d]
            aligned += _csr(r, ids, np.full(len(r), 1 / d), shape) @ kernel
            selector = _csr(r, ids, np.ones(len(r)), shape)
            edge_cost += _phi((selector @ self.evidence) * (1 / d)) @ self.destination

        # Nonlinear aggregation before collapsing occurrences into candidate IDs.
        z = weights @ self.evidence
        event_cost = _phi(z) @ self.destination
        sum_squares = z.multiply(z) @ self.destination
        within = _map(event_cost - edge_cost, lambda x: np.where(x > 1e-6, x, 0))
        across = _map(_phi(total) - event_cost, lambda x: np.where(x > 1e-6, x, 0))
        effective = total.multiply(total).multiply(_map(sum_squares, lambda x: 1 / np.maximum(x, 1e-9)))
        # log1p(K_eff - 1) gives log K_eff, with zero for unsupported items.
        log_eff = _log(_map(effective, lambda x: np.maximum(0, x - 1)))

        columns = (
            _log(ordered), _log(total), _log(weights @ self.inverse),
            _log(unweighted @ self.root), _log(squared @ self.root),
            _log(weights @ self.adjacent), _log(last @ self.endpoint),
            _log(aligned), _log(weights @ self.log_root), _log(normalized),
            _log(weights @ self.rare), self.rate, self.terminal,
            _log(reverse), _log(bridge), _log(within), _log(across), log_eff,
        )
        return columns, (ordered, normalized, reverse, bridge)


def _shortlist(retrievers):
    """Union of four positive-score lists. Keep the first copy of each ID."""
    pool = np.hstack([
        _top(matrix.toarray(), limit, positive=True)
        for matrix, limit in zip(retrievers, (48, 32, 16, 24))
    ])
    pool.sort(axis=1)
    keep = pool >= 0
    keep[:, 1:] &= pool[:, 1:] != pool[:, :-1]
    return pool, keep


def _gather(features, pool):
    rows = np.arange(len(pool))[:, None]
    ids = np.maximum(pool, 0)
    values = [
        x[ids] if isinstance(x, np.ndarray) else x[rows, ids].toarray()
        for x in features
    ]
    return np.stack(values, axis=-1)


def _calibrate(features, keep, labels, rho):
    # Center logits on the true endpoint for conditional negative log likelihood.
    x = features.astype(np.float64)
    x -= x[np.arange(len(labels)), labels, None, :]
    x[~keep] = 0

    def objective(w):
        logits = x @ w
        logits[~keep] = -np.inf
        loss = logsumexp(logits, axis=1)
        p = np.exp(logits - loss[:, None])
        grad = np.einsum("ij,ijk->k", p, x) / len(x) + rho * w
        return loss.mean() + 0.5 * rho * (w @ w), grad

    result = minimize(
        objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
        options={"maxiter": 240, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Calibration failed: {result.message}")
    return result.x


class OEC:
    """Fit an 18-weight ranker with grouped three-fold cross-fitting.

    Item IDs start at zero. A history has 1 to 10 distinct items, oldest
    first. Optional left padding uses n_items, outside the real catalog.
    """

    feature_names = (
        "count", "root", "inverse", "flat", "sharp", "adjacent", "endpoint",
        "aligned", "concave", "normalized", "rare", "frequency", "terminal",
        "reverse", "bridge", "within", "across", "effective_support",
    )

    def __init__(self, *, seed=2026, rho=1e-3, c=5, batch_size=128):
        if not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not np.isfinite([rho, c]).all() or rho <= 0 or c <= 0:
            raise ValueError("rho and c must be positive finite numbers.")
        self.seed = seed
        self.rho = rho
        self.c = c
        self.batch_size = batch_size

    def _batches(self, length):
        for i in range(0, length, self.batch_size):
            yield slice(i, i + self.batch_size)

    def _examples(self, h, y, n):
        groups, inverse = np.unique(h, axis=0, return_inverse=True)
        if len(groups) < 3:
            raise ValueError("Three-fold calibration needs at least three distinct histories.")
        split = np.random.default_rng(self.seed).permutation(len(groups)) % 3
        folds = split[inverse.reshape(-1)]
        for fold in range(3):
            train = folds != fold
            index = _Index(h[train], y[train], n, self.c)
            held, targets = h[~train], y[~train]
            for sl in self._batches(len(held)):
                features, retrievers = index.features(held[sl])
                pool, keep = _shortlist(retrievers)
                match = (pool == targets[sl, None]) & keep
                hit = match.any(axis=1)
                if hit.any():
                    # Never insert a missed endpoint into the retrieved list.
                    yield _gather(features, pool)[hit], keep[hit], match[hit].argmax(axis=1)
            del index

    def fit(self, histories, targets, n_items):
        """Learn from training rows only and build the full inference index."""
        if not isinstance(n_items, Integral) or n_items < 2:
            raise ValueError("n_items must be an integer of at least two.")
        n = int(n_items)
        h = _histories(histories, n)
        y = np.asarray(targets)
        if y.shape != (len(h),) or y.dtype.kind not in "iu":
            raise ValueError("Expected one integer target per history.")
        if np.any(y < 0) or np.any(y >= n) or np.any(h == y[:, None]):
            raise ValueError("Targets must be valid catalog IDs absent from their histories.")
        y = y.astype(np.int64, copy=False)
        batches = list(self._examples(h, y, n))
        if not batches:
            raise ValueError("No held-out target was retrieved. Supply more overlapping records.")
        x, keep, labels = map(np.concatenate, zip(*batches))
        del batches
        if not np.any(keep.sum(axis=1) > 1):
            raise ValueError("No retrieved target had a competing candidate.")
        coef = _calibrate(x, keep, labels, self.rho)
        del x, keep
        self._index = _Index(h, y, n, self.c)
        self.coef_ = coef
        self.n_calibration_ = len(labels)
        self.n_items_ = n
        return self

    def _scores(self, h):
        features, _ = self._index.features(h)
        w = self.coef_
        background = w[11] * self._index.rate + w[12] * self._index.terminal
        scores = np.tile(background, (len(h), 1)).astype(np.float32)
        for weight, column in zip(w, features):
            if isinstance(column, np.ndarray) or weight == 0:
                continue
            entries = column.tocoo(copy=False)
            scores[entries.row, entries.col] += weight * entries.data
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite candidate score.")
        return scores

    def recommend(self, histories, k=20, *, exclude_seen=False):
        """Return a (queries, k) array of item IDs ranked over the full catalog."""
        if not hasattr(self, "_index"):
            raise RuntimeError("Call fit before recommend.")
        h = _histories(histories, self.n_items_)
        available = self.n_items_ - ((h < self.n_items_).sum(1).max() if exclude_seen else 0)
        if not isinstance(k, Integral) or not 1 <= k <= available:
            raise ValueError(f"k must be an integer between 1 and {available} for this batch.")
        output = []
        for sl in self._batches(len(h)):
            query = h[sl]
            scores = self._scores(query)
            if exclude_seen:
                rows, cols = np.nonzero(query < self.n_items_)
                scores[rows, query[rows, cols]] = -np.inf
            output.append(_top(scores, k))
        return np.vstack(output)
