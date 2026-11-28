"""Regression coverage for the joint constraint, not model-score optimization."""
import numpy as np
import pandas as pd
import pytest

from app.audit import audit
from app.dataset import AuditError
from app.partition import connected_components, joint_holdout


def test_transitive_group_and_fingerprint_links():
    groups = pd.Series(['001', '001', '1', '1', 'B', 'B', 'C'])
    fingerprints = np.array([10, 11, 11, 12, 12, 13, 99])
    ids = connected_components(groups, fingerprints)
    assert len(set(ids[:6])) == 1
    assert ids[6] != ids[0]
    np.testing.assert_array_equal(ids, connected_components(groups, fingerprints))


def test_joint_rejects_missing_entity():
    with pytest.raises(AuditError, match='nonmissing group ID'):
        connected_components(pd.Series(['A', ' ']), np.array([1, 2]))


def test_joint_rejects_giant_component():
    with pytest.raises(AuditError, match='one connected component'):
        joint_holdout(pd.Series(['A', 'A', 'B', 'B']), np.array([0, 1, 1, 2]),
                      pd.Series(['0', '1', '0', '1']), seed=42, test_fraction=.25)


def test_joint_rejects_class_isolated_in_component():
    with pytest.raises(AuditError, match='class is confined'):
        joint_holdout(pd.Series(['A', 'A', 'B', 'B']), np.arange(4),
                      pd.Series(['0', '0', '1', '1']), seed=42, test_fraction=.25)


def test_joint_bounded_search_does_not_relax_constraints():
    # Each class belongs to two components, but the three class-coverage
    # constraints form an odd cycle: no two-coloring can satisfy all three.
    with pytest.raises(AuditError, match='bounded search'):
        joint_holdout(pd.Series(['A', 'A', 'B', 'B', 'C', 'C']), np.arange(6),
                      pd.Series(['x', 'z', 'x', 'y', 'y', 'z']), seed=42, test_fraction=.25)


def test_joint_audit_reports_both_boundaries_and_class_support():
    groups = np.repeat(['001', '1', 'B', 'C', 'D', 'E'], 10)
    features = np.arange(60)
    features[10] = features[0]
    features[20] = features[11]
    frame = pd.DataFrame({'entity': groups, 'x': features, 'label': [0, 1] * 30})
    result = audit(frame, target='label', group='entity', strategy='joint')
    alternative = result['alternative']
    assert alternative['evidence']['group_overlap'] == 0
    assert alternative['evidence']['duplicate_patterns'] == 0
    assert set(alternative['train_classes']) == set(alternative['test_classes']) == {'0', '1'}
    details = alternative['partition']
    assert details['component_count'] == 4
    assert details['largest_component_rows'] == 30
    assert details['actual_test_fraction'] == alternative['test_rows'] / len(frame)
    assert details['train_components'] + details['test_components'] == 4
    assert result == audit(frame, target='label', group='entity', strategy='joint')
    with pytest.raises(AuditError, match='group / entity ID'):
        audit(frame, target='label', strategy='joint')


def test_joint_large_synthetic_partition_is_complete_and_deterministic():
    # Maximum supported row count; duplicate pairs connect adjacent entities.
    n = 20_000
    groups = pd.Series(np.repeat(np.arange(n // 10), 10).astype(str))
    fingerprints = np.arange(n)
    fingerprints[10::20] = fingerprints[9::20]
    labels = pd.Series(np.tile(['0', '1'], n // 2))
    args = dict(seed=807, test_fraction=.25)
    train, test, details = joint_holdout(groups, fingerprints, labels, **args)
    assert details['component_count'] == 1000
    assert details['largest_component_rows'] == 20
    assert len(test) == 5000
    assert len(train) + len(test) == n
    assert not set(train) & set(test)
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    assert not set(fingerprints[train]) & set(fingerprints[test])
    again = joint_holdout(groups, fingerprints, labels, **args)
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(test, again[1])
    assert details == again[2]
