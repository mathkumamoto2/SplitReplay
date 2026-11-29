"""Fit a fresh classification pipeline for each evaluation boundary."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .dataset import AuditError, missing_values

MODEL_SEED = 42
FLOAT32_MAX = float(np.finfo(np.float32).max)


def numeric_values(column: pd.Series) -> pd.Series:
    values = pd.to_numeric(column, errors='coerce').astype('float64')
    return values.where(np.isfinite(values) & (values.abs() <= FLOAT32_MAX))


@dataclass(frozen=True)
class FeaturePlan:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    excluded: tuple[str, ...]

    @classmethod
    def infer(cls, training: pd.DataFrame) -> FeaturePlan:
        numeric: list[str] = []
        categorical: list[str] = []
        excluded: list[str] = []
        for name, column in training.items():
            present = column[~missing_values(column)]
            if present.empty:
                excluded.append(name)
                continue
            is_numeric = pd.api.types.is_numeric_dtype(column) or pd.to_numeric(
                present, errors='coerce'
            ).notna().all()
            if is_numeric:
                (numeric if numeric_values(present).notna().any() else excluded).append(name)
            else:
                categorical.append(name)
        if not numeric and not categorical:
            raise AuditError('No usable features in the training partition.')
        return cls(tuple(numeric), tuple(categorical), tuple(excluded))

    def transform(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        transformed = pd.DataFrame(index=frame.index)
        invalid_numeric = 0
        for name in self.numeric:
            column = frame[name]
            values = numeric_values(column)
            invalid_numeric += int((values.isna() & ~missing_values(column)).sum())
            transformed[name] = values
        for name in self.categorical:
            column = frame[name]
            # Prefix valid values so that a literal missing-token label cannot
            # collide with the sentinel reserved for absent observations.
            transformed[name] = column.map(lambda value: 'v:' + str(value)).where(
                ~missing_values(column), 'm:'
            )
        return transformed, invalid_numeric

    def make_estimator(self):
        transforms = []
        if self.numeric:
            transforms.append(('numeric', SimpleImputer(strategy='median'), list(self.numeric)))
        if self.categorical:
            transforms.append((
                'categorical',
                OneHotEncoder(handle_unknown='ignore', max_categories=64),
                list(self.categorical),
            ))
        return make_pipeline(
            ColumnTransformer(transforms),
            RandomForestClassifier(
                n_estimators=80, max_depth=14, random_state=MODEL_SEED,
                n_jobs=1, class_weight='balanced_subsample',
            ),
        )


def _class_counts(labels: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in labels.value_counts().sort_index().items()}


def evaluate_split(
    features: pd.DataFrame,
    labels: pd.Series,
    train: np.ndarray,
    test: np.ndarray,
    *,
    name: str,
) -> dict[str, Any]:
    if np.intersect1d(train, test).size:
        raise AuditError('Training and test indices overlap.')
    y_train, y_test = labels.iloc[train], labels.iloc[test]
    classes = sorted(labels.unique())
    # A score averaged over different class sets is not a fair comparison.
    if set(y_train) != set(classes) or set(y_test) != set(classes):
        raise AuditError(
            f'{name}: every target class must occur in both partitions. '
            'Choose a different seed, grouping, or test fraction.'
        )
    plan = FeaturePlan.infer(features.iloc[train])
    x_train, train_invalid = plan.transform(features.iloc[train])
    x_test, test_invalid = plan.transform(features.iloc[test])
    estimator = plan.make_estimator()
    estimator.fit(x_train, y_train)
    predictions = estimator.predict(x_test)
    return {
        'accuracy': float(accuracy_score(y_test, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, predictions)),
        'macro_f1': float(f1_score(y_test, predictions, labels=classes, average='macro', zero_division=0)),
        'train_rows': len(train),
        'test_rows': len(test),
        'train_classes': _class_counts(y_train),
        'test_classes': _class_counts(y_test),
        'preprocessing': {
            'numeric_features': list(plan.numeric),
            'categorical_features': list(plan.categorical),
            'excluded_features': list(plan.excluded),
            'invalid_numeric_train_cells': train_invalid,
            'invalid_numeric_test_cells': test_invalid,
        },
    }
