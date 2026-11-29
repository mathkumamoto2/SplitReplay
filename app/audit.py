"""Bounded, reproducible classification split audits. No external data transfer."""
from __future__ import annotations

import io
import math
import csv
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLS = 80
SEED = 42

class AuditError(ValueError):
    """A user-correctable dataset or configuration error."""


def load_csv(content: bytes) -> pd.DataFrame:
    if not content or len(content) > MAX_BYTES:
        raise AuditError('Upload a CSV no larger than 8 MiB.')
    try:
        text = content.decode('utf-8-sig')
        reader = csv.reader(io.StringIO(text, newline=''), strict=True)
        header = next(reader)
        if not header or any(not c.strip() for c in header) or len(set(header)) != len(header):
            raise AuditError('Column names must be nonempty and unique.')
        if len(header) > MAX_COLS:
            raise AuditError(f'Use at most {MAX_COLS} columns.')
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise AuditError('Every CSV row must have the same number of fields as the header.')
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise AuditError(f'Use at most {MAX_ROWS:,} rows.')
        # Keep identifiers and labels as text (e.g. '001' is not '1').
        df = pd.DataFrame(rows, columns=header).replace('', np.nan)
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, StopIteration) as exc:
        raise AuditError('The file must be a valid UTF-8 CSV with a header.') from exc
    if len(df) > MAX_ROWS or len(df) < 40 or len(df.columns) < 2:
        raise AuditError('Use 40–20,000 rows and at least two columns.')
    return df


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


def _fingerprints(x: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(x, index=False).to_numpy()


def _evidence(train: np.ndarray, test: np.ndarray, hashes: np.ndarray, group: pd.Series | None, timestamps: pd.Series | None) -> dict[str, Any]:
    common = set(hashes[train]).intersection(hashes[test])
    matching = np.isin(hashes[test], list(common))
    result = {'duplicate_patterns': len(common), 'duplicate_test_rows': int(matching.sum()), 'duplicate_examples': [int(i)+1 for i in test[matching][:8]], 'group_overlap': None, 'group_examples': [], 'group_test_count': None, 'group_exposed_rows': None, 'time_violations': None}
    if group is not None:
        train_groups = set(group.iloc[train]); test_groups = set(group.iloc[test]); overlap = train_groups & test_groups
        result.update(group_overlap=len(overlap), group_examples=sorted(overlap)[:8], group_test_count=len(test_groups), group_exposed_rows=int(group.iloc[test].isin(overlap).sum()))
    if timestamps is not None:
        result['time_violations'] = int((timestamps.iloc[test] <= timestamps.iloc[train].max()).sum())
    return result


def _metrics(x: pd.DataFrame, y: pd.Series, train: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    if y.iloc[train].nunique() < 2 or y.iloc[test].nunique() < 2:
        raise AuditError('A split contains fewer than two classes. Choose a different seed, grouping, or test fraction.')
    nums = x.select_dtypes(include='number').columns.tolist()
    cats = [c for c in x.columns if c not in nums]
    transforms = []
    if nums:
        transforms.append(('numeric', SimpleImputer(strategy='median', keep_empty_features=True), nums))
    if cats:
        transforms.append(('categorical', make_pipeline(SimpleImputer(strategy='constant', fill_value='(missing)'), OneHotEncoder(handle_unknown='ignore', max_categories=64)), cats))
    pipeline = make_pipeline(ColumnTransformer(transforms), RandomForestClassifier(n_estimators=80, max_depth=14, random_state=SEED, n_jobs=1, class_weight='balanced_subsample'))
    pipeline.fit(x.iloc[train], y.iloc[train]); predictions = pipeline.predict(x.iloc[test])
    return {'accuracy': float(accuracy_score(y.iloc[test], predictions)), 'balanced_accuracy': float(balanced_accuracy_score(y.iloc[test], predictions)), 'macro_f1': float(f1_score(y.iloc[test], predictions, average='macro', zero_division=0)), 'train_rows': len(train), 'test_rows': len(test), 'test_classes': {str(k): int(v) for k,v in y.iloc[test].value_counts().items()}}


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


def audit(df: pd.DataFrame, *, target: str, group: str = '', time: str = '', split: str = '', strategy: str = 'group', seed: int = SEED, test_fraction: float = .25) -> dict[str, Any]:
    if not 40 <= len(df) <= MAX_ROWS or not 2 <= len(df.columns) <= MAX_COLS or not df.columns.is_unique:
        raise AuditError('Dataset dimensions or column names are invalid.')
    columns = [c for c in (target, group, time, split) if c]
    if not target or any(c not in df for c in columns) or len(set(columns)) != len(columns):
        raise AuditError('Select distinct, existing columns for each role.')
    if not .15 <= test_fraction <= .4 or not 0 <= seed <= 2**32-1 or strategy not in {'group','time','duplicate'}:
        raise AuditError('Invalid split strategy, seed, or test fraction.')
    df = df.reset_index(drop=True)
    if df[target].isna().any():
        raise AuditError('Target values must not be missing.')
    y = df[target].astype(str)
    if not 2 <= y.nunique() <= 20 or y.value_counts().min() < 2:
        raise AuditError('Classification only: select 2–20 classes with at least two rows each.')
    if group and df[group].isna().any():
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
    x = df.drop(columns=columns).copy()
    for c in x.columns:
        if _numeric_column(x[c]):
            x[c] = pd.to_numeric(x[c], errors='coerce')
    x = x.replace([np.inf, -np.inf], np.nan)
    for c in x.select_dtypes(exclude='number').columns:
        x[c] = x[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    if not len(x.columns) or not x.notna().any().any():
        raise AuditError('At least one nonempty model feature is required.')
    hashes = _fingerprints(x)
    indices = np.arange(len(df))
    try:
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
        else:
            units = groups if strategy == 'group' else hashes
            if units is None or len(set(units)) < 2:
                raise AuditError('Choose a group column with at least two distinct values, or duplicate holdout.')
            safe_train, safe_test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(x,y,groups=units))
            alternative_name = 'Group-held-out split' if strategy == 'group' else 'Fingerprint-held-out split'
        a = _evidence(train,test,hashes,groups,times)
        b = _evidence(safe_train,safe_test,hashes,groups,times)
        original = _metrics(x,y,train,test); alternative = _metrics(x,y,safe_train,safe_test)
    except AuditError:
        raise
    except ValueError as exc:
        raise AuditError('Cannot fit the selected split. Check class counts, feature values, and group sizes.') from exc
    candidates = _target_candidates(x,y)
    findings = []
    if groups is not None:
        findings.append({'id':'GRP-01','title':'Group overlap','severity':('critical' if strategy=='group' else 'review') if a['group_overlap'] else 'clear','count':a['group_overlap'],'unit':'shared groups','description':'The same group occurs in both partitions. This compromises evaluation on unseen groups.','action':'Use GroupShuffleSplit or StratifiedGroupKFold with the entity identifier.','examples':a['group_examples'],'remaining':b['group_overlap']})
    findings.append({'id':'DUP-01','title':'Cross-split duplicate features','severity':'high' if a['duplicate_patterns'] else 'clear','count':a['duplicate_test_rows'],'unit':'matching test rows','description':'Identical feature fingerprints occur on both sides of the split. Repeated observations may inflate performance; confirm whether repetition is legitimate.','action':'Group identical feature fingerprints before splitting; review duplicates rather than deleting blindly.','examples':a['duplicate_examples'],'remaining':b['duplicate_test_rows']})
    if times is not None:
        findings.append({'id':'TIM-01','title':'Temporal overlap','severity':('high' if strategy=='time' else 'review') if a['time_violations'] else 'clear','count':a['time_violations'],'unit':'test rows at/before train end','description':'Test timestamps are not strictly after the training period. This matters when deployment predicts future observations.','action':'Use a chronological holdout; add an embargo if windows overlap across the boundary.','examples':[],'remaining':b['time_violations']})
    findings.append({'id':'TGT-01','title':'Target proxy candidates','severity':'review' if candidates else 'clear','count':len(candidates),'unit':'candidate features','description':'Low-cardinality features nearly determine the label. Association is not proof of leakage; check when each feature becomes available.','action':'Review feature provenance and prediction-time availability. Exclude only confirmed post-outcome features.','examples':[c['column'] for c in candidates],'remaining':None})
    return {'schema':schema(df),'config':{'target':target,'group':group,'time':time,'split':split,'strategy':strategy,'seed':seed,'test_fraction':test_fraction},'model':'Random forest · 80 trees','original':{'name':baseline_name,**original,'evidence':a},'alternative':{'name':alternative_name,**alternative,'evidence':b},'findings':findings,'target_candidates':candidates,'features':list(x.columns),'limitations':['The models use different test sets; a score gap is not a causal estimate of leakage.','A single split is exploratory. Repeat seeds or use grouped cross-validation for robust estimates.','Target proxy screening is heuristic and does not cover all forms of target leakage.','The alternative split mitigates only its selected constraint; remaining overlaps are reported.','Exact fingerprints do not detect near duplicates or overlapping signal windows.']}
