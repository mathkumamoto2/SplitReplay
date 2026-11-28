"""Bounded, reproducible classification split audits. No external data transfer."""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .dataset import AuditError, MAX_BYTES, load_csv, missing_values, validate_shape

from .evaluation import MODEL_SEED, evaluate_split
from .partition import joint_holdout
from .repeated import repeated_holdouts

SEED = MODEL_SEED


def demo_data() -> pd.DataFrame:
    # Labels are assigned at the participant level. Nearby windows from the same
    # participant share a fingerprint, making a random row split optimistic.
    rng = np.random.default_rng(807)
    rows = []
    labels = np.tile([0, 1], 24)
    rng.shuffle(labels)
    for g, label in enumerate(labels):
        center = rng.normal(0, 4, 6)
        for j in range(28):
            v = center + rng.normal(0, .22, 6)
            rows.append([f'S{g+1:03}', *v, int(label)])
    df = pd.DataFrame(rows, columns=['subject_id', 'delta', 'theta', 'alpha', 'beta', 'gamma', 'entropy', 'label'])
    df = pd.concat([df, df.sample(60, random_state=19)], ignore_index=True)
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


def _numeric_column(column: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(column):
        return True
    present = column.dropna()
    return bool(len(present) and pd.to_numeric(present, errors='coerce').notna().all())


def schema(df: pd.DataFrame) -> dict[str, Any]:
    return {'rows': len(df), 'columns': [{'name': str(c), 'kind': 'Numeric' if _numeric_column(df[c]) else 'Categorical', 'missing': int(df[c].isna().sum()), 'unique': int(df[c].nunique())} for c in df.columns]}


def _fingerprints(features: pd.DataFrame) -> np.ndarray:
    """Assign exact equivalence IDs under the documented audit normalization.

    Encode each column independently before comparing rows. Decimal preserves
    CSV numeric precision; dictionary equality resolves hash collisions instead
    of treating a fixed-width hash as proof of equality.
    """
    codes = np.empty(features.shape, dtype=np.int32)
    for position, (_, column) in enumerate(features.items()):
        numeric = _numeric_column(column)
        missing = missing_values(column).to_numpy()
        vocabulary: dict[Decimal | str | None, int] = {}
        for row, (value, absent) in enumerate(zip(column, missing)):
            key: Decimal | str | None
            if absent:
                key = None
            elif numeric:
                number = Decimal(int(value)) if isinstance(value, (bool, np.bool_)) else Decimal(str(value))
                key = number if number.is_finite() else None
            else:
                key = str(value)
            codes[row, position] = vocabulary.setdefault(key, len(vocabulary))

    # Each row is a vector of exact per-column IDs. Bytes are an internal
    # equality key, not an exported digest or a privacy-preserving identifier.
    patterns: dict[bytes, int] = {}
    return np.fromiter(
        (patterns.setdefault(row.tobytes(), len(patterns)) for row in codes),
        dtype=np.int64, count=len(features),
    )


def _evidence(train: np.ndarray, test: np.ndarray, hashes: np.ndarray, group: pd.Series | None, timestamps: pd.Series | None) -> dict[str, Any]:
    common = set(hashes[train]).intersection(hashes[test])
    matching = np.isin(hashes[test], list(common))
    result = {'duplicate_patterns': len(common), 'duplicate_test_rows': int(matching.sum()), 'duplicate_examples': [int(i)+1 for i in np.sort(test[matching])[:8]], 'group_overlap': None, 'group_examples': [], 'group_test_count': None, 'group_exposed_rows': None, 'time_violations': None}
    if group is not None:
        train_groups = set(group.iloc[train]); test_groups = set(group.iloc[test]); overlap = train_groups & test_groups
        result.update(group_overlap=len(overlap), group_examples=sorted(overlap)[:8], group_test_count=len(test_groups), group_exposed_rows=int(group.iloc[test].isin(overlap).sum()))
    if timestamps is not None:
        result['time_violations'] = int((timestamps.iloc[test] <= timestamps.iloc[train].max()).sum())
    return result


def _target_candidates(x: pd.DataFrame, y: pd.Series) -> list[dict[str, Any]]:
    suspects = []
    # Descriptive only: a low-cardinality feature that almost determines the
    # label warrants review, but could be legitimate. Never auto-remove it.
    for name in x.columns:
        values = x[name].dropna()
        unique = values.nunique()
        if not 2 <= unique <= min(20, len(x)//10) or len(values) < .9*len(x):
            continue
        counts = pd.crosstab(values, y.loc[values.index])
        if counts.empty or counts.sum(axis=1).min() < 5:
            continue
        purity = float(counts.max(axis=1).sum()/counts.to_numpy().sum())
        baseline = float(y.value_counts(normalize=True).max())
        if purity >= .98 and purity - baseline >= .1:
            suspects.append({'column': name, 'purity': purity, 'categories': int(unique)})
    return suspects


def audit(df: pd.DataFrame, *, target: str, group: str = '', time: str = '', split: str = '', strategy: str = 'group', seed: int = SEED, test_fraction: float = .25, repeats: int = 1) -> dict[str, Any]:
    validate_shape(df)
    columns = [c for c in (target, group, time, split) if c]
    if not target or any(c not in df for c in columns) or len(set(columns)) != len(columns):
        raise AuditError('Select distinct, existing columns for each role.')
    if not .15 <= test_fraction <= .4 or not 0 <= seed <= 2**32-1 or strategy not in {'group','time','duplicate','joint'}:
        raise AuditError('Invalid split strategy, seed, or test fraction.')
    if type(repeats) is not int or repeats not in {1, 3, 5}:
        raise AuditError('Choose 1, 3, or 5 holdouts.')
    if repeats > 1 and strategy == 'time':
        raise AuditError('Repeated seeds do not change a chronological cutoff. Choose one holdout.')
    df = df.reset_index(drop=True)
    if missing_values(df[target]).any():
        raise AuditError('Target values must not be missing.')
    y = df[target].astype(str)
    if not 2 <= y.nunique() <= 20 or y.value_counts().min() < 2:
        raise AuditError('Classification only: select 2–20 classes with at least two rows each.')
    if group and missing_values(df[group]).any():
        raise AuditError('Group IDs must not be missing.')
    groups = df[group].astype(str) if group else None
    times = None
    if time:
        try:
            times = pd.to_datetime(df[time], utc=True, errors='raise')
        except (ValueError, TypeError, OverflowError) as exc:
            raise AuditError('Timestamps must be valid, preferably ISO 8601.') from exc
        if times.isna().any():
            raise AuditError('Timestamps must not be missing.')
    raw_features = df.drop(columns=columns).copy()
    # Global fingerprints are descriptive audit evidence, not model input.
    x = raw_features.copy()
    for c in x.columns:
        if _numeric_column(x[c]):
            x[c] = pd.to_numeric(x[c], errors='coerce')
    x = x.replace([np.inf, -np.inf], np.nan)
    for c in x.select_dtypes(exclude='number').columns:
        x[c] = x[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    if not len(x.columns) or not x.notna().any().any():
        raise AuditError('At least one nonempty model feature is required.')
    hashes = _fingerprints(raw_features)
    indices = np.arange(len(df))
    def select_splits(seed: int):
        partition = None
        if split:
            s = df[split].astype(str).str.strip().str.lower()
            if not s.isin(['train','test']).all():
                raise AuditError('Existing split column must contain only train/test.')
            train, test = indices[s == 'train'], indices[s == 'test']
            if min(len(train),len(test)) == 0:
                raise AuditError('Both train and test partitions are required.')
            baseline_name = 'Existing split'
        else:
            train, test = train_test_split(indices, test_size=test_fraction, random_state=seed, stratify=y)
            baseline_name = 'Random row split'
        if strategy == 'time':
            if times is None or times.nunique() < 2:
                raise AuditError('Time holdout requires at least two unique timestamps.')
            unique_times = pd.Series(times.unique()).sort_values().reset_index(drop=True)
            boundary = unique_times.iloc[max(1, min(len(unique_times)-1, math.floor(len(unique_times)*(1-test_fraction))))]
            safe_train, safe_test = indices[times < boundary], indices[times >= boundary]
            alternative_name = 'Chronological holdout'
        elif strategy == 'joint':
            if groups is None:
                raise AuditError('Joint holdout requires a group / entity ID.')
            safe_train, safe_test, partition = joint_holdout(
                groups, hashes, y, seed=seed, test_fraction=test_fraction,
            )
            alternative_name = 'Joint group + fingerprint holdout'
        else:
            units = groups if strategy == 'group' else hashes
            if units is None or len(set(units)) < 2:
                raise AuditError('Choose a group column with at least two distinct values, or duplicate holdout.')
            safe_train, safe_test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(x,y,groups=units))
            alternative_name = 'Group-held-out split' if strategy == 'group' else 'Fingerprint-held-out split'
        return train, test, safe_train, safe_test, baseline_name, alternative_name, partition

    try:
        train, test, safe_train, safe_test, baseline_name, alternative_name, partition = select_splits(seed)
        a = _evidence(train,test,hashes,groups,times)
        b = _evidence(safe_train,safe_test,hashes,groups,times)
        if strategy == 'joint' and (b['group_overlap'] or b['duplicate_patterns']):
            raise RuntimeError('Joint holdout invariant violated.')
        original = evaluate_split(raw_features, y, train, test, name=baseline_name)
        alternative = evaluate_split(raw_features, y, safe_train, safe_test, name=alternative_name)
    except AuditError:
        raise
    except ValueError as exc:
        raise AuditError('Cannot fit the selected split. Check class counts, feature values, and group sizes.') from exc
    if partition is not None:
        alternative['partition'] = partition

    def evaluate_repeat(next_seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            tr, te, safe_tr, safe_te, base_name, alt_name, _ = select_splits(next_seed)
            if strategy == 'joint':
                evidence = _evidence(safe_tr, safe_te, hashes, groups, times)
                if evidence['group_overlap'] or evidence['duplicate_patterns']:
                    raise RuntimeError('Joint holdout invariant violated.')
            baseline = original if split else evaluate_split(raw_features, y, tr, te, name=base_name)
            comparison = evaluate_split(raw_features, y, safe_tr, safe_te, name=alt_name)
            return baseline, comparison
        except ValueError as exc:
            raise AuditError('Invalid repeated partition or training data.') from exc

    repeated = repeated_holdouts(
        seed=seed, repeats=repeats, class_count=int(y.nunique()), fixed_original=bool(split),
        original=original, alternative=alternative, evaluate=evaluate_repeat,
    ) if repeats > 1 else None
    candidates = _target_candidates(x,y)
    findings = []
    if groups is not None:
        findings.append({'id':'GRP-01','title':'Group overlap','severity':('critical' if strategy in {'group', 'joint'} else 'review') if a['group_overlap'] else 'clear','count':a['group_overlap'],'unit':'shared groups','description':'The same group occurs in both partitions. This compromises evaluation on unseen groups.','action':'Use GroupShuffleSplit or StratifiedGroupKFold with the entity identifier.','examples':a['group_examples'],'remaining':b['group_overlap']})
    findings.append({'id':'DUP-01','title':'Cross-split duplicate features','severity':'high' if a['duplicate_patterns'] else 'clear','count':a['duplicate_test_rows'],'unit':'matching test rows','description':'Equal feature patterns under audit normalization occur on both sides of the split. Repeated observations may inflate performance; confirm whether repetition is legitimate.','action':'Group identical feature fingerprints before splitting; review duplicates rather than deleting blindly.','examples':a['duplicate_examples'],'remaining':b['duplicate_test_rows']})
    if times is not None:
        findings.append({'id':'TIM-01','title':'Temporal overlap','severity':('high' if strategy=='time' else 'review') if a['time_violations'] else 'clear','count':a['time_violations'],'unit':'test rows at/before train end','description':'Test timestamps are not strictly after the training period. This matters when deployment predicts future observations.','action':'Use a chronological holdout; add an embargo if windows overlap across the boundary.','examples':[],'remaining':b['time_violations']})
    findings.append({'id':'TGT-01','title':'Target proxy candidates','severity':'review' if candidates else 'clear','count':len(candidates),'unit':'candidate features','description':'Low-cardinality features nearly determine the label. Association is not proof of leakage; check when each feature becomes available.','action':'Review feature provenance and prediction-time availability. Exclude only confirmed post-outcome features.','examples':[c['column'] for c in candidates],'remaining':None})
    return {'schema':schema(df),'config':{'target':target,'group':group,'time':time,'split':split,'strategy':strategy,'seed':seed,'test_fraction':test_fraction,'repeats':repeats},'model':'Random forest · 80 trees','original':{'name':baseline_name,**original,'evidence':a},'alternative':{'name':alternative_name,**alternative,'evidence':b},'findings':findings,'target_candidates':candidates,'fingerprint_method':'exact-normalized-v1','features':list(x.columns),**({'repeated': repeated} if repeated is not None else {}),'limitations':['The models use different test sets; a score gap is not a causal estimate of leakage.',*(['Repeated holdouts reuse observations and are not independent. Sample SD and range describe split variability, not confidence intervals. Failed additional seeds are excluded; successful runs may be selective. Model randomness is fixed. A supplied existing split stays fixed.'] if repeated is not None else ['A single split is exploratory. Repeat seeds or use grouped cross-validation for robust estimates.']),'Each pipeline infers feature types from training only; invalid numeric values become missing, and entirely unusable training columns are excluded. See preprocessing details for each split.','Target proxy screening is heuristic and does not cover all forms of target leakage.','The alternative split enforces its selected boundary (both entity and exact fingerprint for joint holdout); remaining overlaps are reported.',*(['Joint holdout searches bounded seeded component prefixes for class coverage and a test-row fraction near the request. It does not prove optimality, enforce time or near-duplicate boundaries, or guarantee the requested fraction.'] if partition is not None else []),'Exact fingerprints use dataset-wide audit normalization: numeric decimal equality, categorical text equality, and a shared missing token. They are not fitted model inputs and do not detect near duplicates or overlapping signal windows.']}
