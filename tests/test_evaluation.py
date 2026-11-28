import numpy as np
import pandas as pd
import pytest

from app.audit import audit, demo_data
from app.dataset import AuditError
from app.evaluation import FeaturePlan, evaluate_split


def test_feature_type_is_not_influenced_by_test_values():
    x = pd.DataFrame({'sensor': ['1', '2', '3', '4', 'unknown', '6', '7', '8'],
                      'future_only': [None] * 4 + ['yes'] * 4})
    y = pd.Series(['a', 'b'] * 4)
    result = evaluate_split(x, y, np.arange(4), np.arange(4, 8), name='Example')
    assert result['preprocessing'] == {
        'numeric_features': ['sensor'], 'categorical_features': [],
        'excluded_features': ['future_only'],
        'invalid_numeric_train_cells': 0, 'invalid_numeric_test_cells': 1,
    }
    assert result['train_classes'] == result['test_classes'] == {'a': 2, 'b': 2}


def test_numeric_overflow_and_infinity_are_reported():
    frame = pd.DataFrame({'x': ['1', '2', '3', '4']})
    plan = FeaturePlan.infer(frame)
    transformed, invalid = plan.transform(pd.DataFrame({'x': ['1e300', 'inf', 'bad', None, '5']}))
    assert invalid == 3
    assert transformed['x'].isna().sum() == 4
    assert transformed.iloc[-1]['x'] == 5


def test_categorical_missing_sentinel_cannot_collide():
    frame = pd.DataFrame({'site': ['m:', 'north', None, 'v:north']})
    plan = FeaturePlan.infer(frame)
    transformed, invalid = plan.transform(frame)
    assert transformed['site'].tolist() == ['v:m:', 'v:north', 'm:', 'v:v:north']
    assert invalid == 0


def test_missing_class_is_not_silently_ignored():
    x = pd.DataFrame({'x': range(8)})
    y = pd.Series(['a', 'b', 'c', 'c', 'a', 'b', 'a', 'b'])
    with pytest.raises(AuditError, match='every target class'):
        evaluate_split(x, y, np.arange(4), np.arange(4, 8), name='Comparison')


def test_overlapping_indices_are_rejected():
    x = pd.DataFrame({'x': range(8)})
    y = pd.Series(['a', 'b'] * 4)
    with pytest.raises(AuditError, match='indices overlap'):
        evaluate_split(x, y, np.arange(6), np.arange(4, 8), name='Invalid')


def test_report_has_complete_class_and_preprocessing_diagnostics():
    report = audit(demo_data(), target='label', group='subject_id')
    for key in ('original', 'alternative'):
        run = report[key]
        assert sum(run['train_classes'].values()) == run['train_rows']
        assert sum(run['test_classes'].values()) == run['test_rows']
        assert len(run['preprocessing']['numeric_features']) == 6
        assert not run['preprocessing']['excluded_features']
