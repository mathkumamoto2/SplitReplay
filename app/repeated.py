"""Descriptive split variability, not independent confidence intervals."""
from __future__ import annotations

from collections.abc import Callable
from statistics import mean, stdev
from typing import Any

from .dataset import AuditError

METRICS = ('accuracy', 'balanced_accuracy', 'macro_f1')


def _scores(result: dict[str, Any]) -> dict[str, Any]:
    return {
        **{metric: result[metric] for metric in METRICS},
        'train_rows': result['train_rows'],
        'test_rows': result['test_rows'],
        'train_class_count': len(result['train_classes']),
        'test_class_count': len(result['test_classes']),
    }


def _distribution(values: list[float]) -> dict[str, float | None]:
    return {
        'mean': mean(values),
        'sample_sd': stdev(values) if len(values) > 1 else None,
        'min': min(values),
        'max': max(values),
    }


def repeated_holdouts(
    *, seed: int, repeats: int, class_count: int, fixed_original: bool,
    original: dict[str, Any], alternative: dict[str, Any],
    evaluate: Callable[[int], tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    runs = [{'seed': seed, 'original': _scores(original), 'alternative': _scores(alternative)}]
    skipped = []
    for offset in range(1, repeats):
        next_seed = (seed + offset) % (2**32)
        try:
            a, b = evaluate(next_seed)
        except AuditError:
            # Exception messages may contain sensitive dataset values.
            skipped.append({'seed': next_seed, 'reason': 'invalid_partition_or_training'})
            continue
        runs.append({'seed': next_seed, 'original': _scores(a), 'alternative': _scores(b)})
    return {
        'requested': repeats, 'completed': len(runs), 'skipped': skipped,
        'class_count': class_count, 'fixed_original': fixed_original,
        'runs': runs,
        'summary': {
            side: {key: _distribution([run[side][key] for run in runs]) for key in METRICS}
            for side in ('original', 'alternative')
        },
    }
