"""Joint entity and exact-fingerprint holdout without weakening constraints."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .dataset import AuditError, missing_values

SEARCH_ATTEMPTS = 64


def connected_components(groups: pd.Series, fingerprints: np.ndarray) -> np.ndarray:
    """Return dense component IDs for the transitive union of both relations."""
    n = len(groups)
    if n != len(fingerprints) or not n or missing_values(groups).any():
        raise AuditError('Joint holdout requires a nonmissing group ID for every row.')
    parent = list(range(n))
    size = [1] * n

    def find(row: int) -> int:
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    group_first: dict[str, int] = {}
    fingerprint_first: dict[int, int] = {}
    for row, (group, fingerprint) in enumerate(zip(groups.astype(str), fingerprints)):
        union(row, group_first.setdefault(group, row))
        union(row, fingerprint_first.setdefault(int(fingerprint), row))

    dense: dict[int, int] = {}
    return np.fromiter(
        (dense.setdefault(find(row), len(dense)) for row in range(n)),
        dtype=np.int64, count=n,
    )


def joint_holdout(
    groups: pd.Series, fingerprints: np.ndarray, labels: pd.Series, *,
    seed: int, test_fraction: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Search bounded seeded component prefixes for class-complete partitions.

    Component construction is independent of labels. The search uses labels only
    for class coverage, never model scores. It is heuristic, not an exhaustive
    feasibility solver or a uniformly random sample of valid partitions.
    """
    components = connected_components(groups, fingerprints)
    count = int(components.max()) + 1
    if count < 2:
        raise AuditError('Joint holdout is infeasible: all rows form one connected component.')
    class_ids, classes = pd.factorize(labels, sort=True)
    per_class = np.zeros((count, len(classes)), dtype=np.int64)
    np.add.at(per_class, (components, class_ids), 1)
    if (np.count_nonzero(per_class, axis=0) < 2).any():
        raise AuditError('Joint holdout is infeasible: a target class is confined to one connected component.')

    sizes = per_class.sum(axis=1)
    totals = per_class.sum(axis=0)
    target_rows = len(labels) * test_fraction
    rng = np.random.default_rng(seed)
    best_distance = float('inf')
    best_test: np.ndarray | None = None
    attempted = 0
    for _ in range(SEARCH_ATTEMPTS):
        attempted += 1
        order = rng.permutation(count)
        cumulative = np.cumsum(per_class[order], axis=0)[:-1]
        valid = np.flatnonzero(((cumulative > 0) & (cumulative < totals)).all(axis=1))
        if not valid.size:
            continue
        distances = np.abs(cumulative[valid].sum(axis=1) - target_rows)
        pos = int(np.argmin(distances))
        distance = float(distances[pos])
        if distance < best_distance:
            best_distance = distance
            best_test = order[:int(valid[pos]) + 1].copy()
        # No integer row count can improve on the nearest integer target.
        if best_distance <= abs(round(target_rows) - target_rows):
            break
    if best_test is None:
        raise AuditError(
            'Joint holdout found no class-complete partition in its bounded search. '
            'Try another seed or review the connected components; feasibility is not proven.'
        )

    mask = np.zeros(count, dtype=bool)
    mask[best_test] = True
    test = np.flatnonzero(mask[components])
    train = np.flatnonzero(~mask[components])
    return train, test, {
        'method': 'joint-components-v1',
        'enforced_constraints': ['group', 'exact_fingerprint'],
        'component_count': count,
        'largest_component_rows': int(sizes.max()),
        'train_components': count - len(best_test),
        'test_components': len(best_test),
        'actual_test_fraction': len(test) / len(labels),
        'requested_test_fraction': test_fraction,
        'search_attempts': attempted,
        'search_limit': SEARCH_ATTEMPTS,
    }
