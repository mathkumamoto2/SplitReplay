from statistics import mean, stdev

from fastapi.testclient import TestClient
from app.audit import audit, demo_data
from app.dataset import AuditError
from app.main import app
from app.repeated import repeated_holdouts


def test_repeated_group_holdouts_report_distribution_and_class_coverage():
    frame = demo_data()
    result = audit(frame, target='label', group='subject_id', seed=2**32-1, repeats=3)
    repeated = result['repeated']
    assert repeated['requested'] == repeated['completed'] == 3
    assert [r['seed'] for r in repeated['runs']] == [2**32-1, 0, 1]
    assert repeated['class_count'] == 2
    for run in repeated['runs']:
        for side in ('original', 'alternative'):
            assert run[side]['train_class_count'] == run[side]['test_class_count'] == 2
    values = [r['alternative']['accuracy'] for r in repeated['runs']]
    assert repeated['summary']['alternative']['accuracy'] == {
        'mean': mean(values), 'sample_sd': stdev(values), 'min': min(values), 'max': max(values),
    }
    assert result['alternative']['accuracy'] == values[0]
    assert result == audit(frame, target='label', group='subject_id', seed=2**32-1, repeats=3)


def test_repeated_rejects_unbounded_and_chronological_requests():
    client = TestClient(app)
    assert client.post('/api/audit', data={'repeats': 100}).status_code == 422
    assert client.post('/api/audit', data={'strategy': 'time', 'repeats': 3}).status_code == 422


def test_failed_seeds_are_visible_and_single_success_has_no_sample_sd():
    result = {'accuracy': .8, 'balanced_accuracy': .7, 'macro_f1': .6,
              'train_rows': 30, 'test_rows': 10,
              'train_classes': {'private': 30}, 'test_classes': {'private': 10}}

    def invalid(seed):
        raise AuditError('private')

    report = repeated_holdouts(seed=1, repeats=3, class_count=1, fixed_original=True,
                               original=result, alternative=result, evaluate=invalid)
    assert report['completed'] == 1
    assert [run['seed'] for run in report['skipped']] == [2, 3]
    assert report['summary']['original']['accuracy']['sample_sd'] is None
    assert report['fixed_original'] is True
    assert 'private' not in str(report)
