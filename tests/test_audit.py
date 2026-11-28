import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app.audit import AuditError, audit, demo_data, load_csv, MAX_BYTES
from app.main import app

@pytest.fixture(scope='module')
def demo():
    return audit(demo_data(), target='label', group='subject_id')


def test_group_boundary_and_duplicates(demo):
    assert demo['original']['evidence']['group_overlap'] == 48
    assert demo['alternative']['evidence']['group_overlap'] == 0
    assert demo['original']['evidence']['duplicate_test_rows'] > 0
    assert demo['alternative']['evidence']['duplicate_test_rows'] == 0
    assert demo['original']['accuracy'] > demo['alternative']['accuracy']
    assert 'subject_id' not in demo['features'] and 'label' not in demo['features']


def test_repeatability(demo):
    assert demo == audit(demo_data(), target='label', group='subject_id')


def test_time_boundary():
    df = pd.DataFrame({'timestamp': pd.date_range('2025-01-01', periods=100, tz='UTC').astype(str),'label':[0,1]*50,'x':np.arange(100)})
    r = audit(df,target='label',time='timestamp',strategy='time')
    assert r['original']['evidence']['time_violations'] > 0
    assert r['alternative']['evidence']['time_violations'] == 0
    assert r['alternative']['test_rows'] == 25


def test_duplicate_boundary_and_target_candidate():
    df=pd.DataFrame({'x':np.repeat(np.arange(40),4),'target':[0,1]*80,'proxy':['no','yes']*80})
    r=audit(df,target='target',strategy='duplicate')
    assert r['alternative']['evidence']['duplicate_patterns']==0
    assert r['target_candidates'][0]['column']=='proxy'
    assert r['findings'][-1]['severity']=='review'


def test_existing_split():
    df=demo_data(); df['partition']=np.where(np.arange(len(df))%4==0,'test','train')
    r=audit(df,target='label',group='subject_id',split='partition')
    assert r['original']['name']=='Existing split'
    assert 'partition' not in r['features']


def test_csv_preserves_ids_and_infers_features():
    content=('id,label,x\n'+'\n'.join(f'{"001" if i%2 else "1"},{i%2},{i}' for i in range(40))).encode()
    df=load_csv(content)
    assert set(df['id'])=={'001','1'}
    assert len(df)==40

@pytest.mark.parametrize('raw',[b'',b'bad,header\n1,2,3',b'a,a\n1,2',b'\xff',b'a,b\n"unterminated,3',b'a,b\n1,2'])
def test_invalid_csv(raw):
    with pytest.raises(AuditError):load_csv(raw)


def test_distinct_columns_required():
    with pytest.raises(AuditError):audit(demo_data(),target='label',group='label')


def test_missing_group_rejected():
    df=demo_data();df.loc[0,'subject_id']=None
    with pytest.raises(AuditError):audit(df,target='label',group='subject_id')


def test_api_and_csv_upload():
    client=TestClient(app)
    assert client.get('/api/health').json()=={'status':'ok'}
    assert client.get('/').status_code==200
    assert 'Content-Security-Policy' in client.get('/').headers
    content=client.get('/api/demo.csv').content
    files={'file':('demo.csv',content,'text/csv')}
    schema=client.post('/api/schema',files=files)
    assert schema.status_code==200 and schema.json()['rows']==1404
    r=client.post('/api/audit',files=files,data={'target':'label','group':'subject_id','strategy':'group'})
    assert r.status_code==200,r.text
    assert r.json()['alternative']['evidence']['group_overlap']==0
    assert client.post('/api/audit',data={'target':'unknown'}).status_code==422
    assert client.post('/api/schema',files={'file':('bad.csv',b'a,b\n1,2','text/csv')}).status_code==422


def test_exact_fingerprints_preserve_numeric_precision_and_missing_semantics():
    from app.audit import _fingerprints

    frame = pd.DataFrame({
        'numeric': ['-0', '0.0', '1e0', '1.00', '9007199254740992.0',
                    '9007199254740993.0', 'inf', None, '2', '2'],
        'category': ['A', 'A', 'A', 'A', 'A', 'A', 'NA', 'NA', ' ', None],
    })
    ids = _fingerprints(frame)
    assert ids[0] == ids[1]
    assert ids[2] == ids[3]
    assert ids[4] != ids[5]
    assert ids[6] == ids[7]
    assert ids[8] == ids[9]
    assert len(set(ids)) == 6
    np.testing.assert_array_equal(ids, _fingerprints(frame))


def test_group_holdout_reports_residual_duplicates_and_preserves_ids():
    df = pd.DataFrame({
        'entity': np.repeat(['001', '1', '002', '2'], 10),
        'target': [0, 1] * 20,
        'feature': np.tile(np.arange(10), 4),
        'partition': ['train', 'test', 'test', 'train', 'train',
                      'test', 'test', 'train', 'train', 'test'] * 4,
    })
    result = audit(df, target='target', group='entity', split='partition')
    assert result['original']['evidence']['group_overlap'] == 4
    assert result['original']['evidence']['group_examples'] == ['001', '002', '1', '2']
    assert result['alternative']['evidence']['group_overlap'] == 0
    assert result['alternative']['evidence']['duplicate_test_rows'] == 10
    finding = next(f for f in result['findings'] if f['id'] == 'DUP-01')
    assert finding['remaining'] == 10
    assert result['fingerprint_method'] == 'exact-normalized-v1'


def test_equal_timestamps_are_violations_in_original_not_chronological_holdout():
    df = pd.DataFrame({
        'timestamp': np.repeat(pd.date_range('2025-01-01', periods=4, tz='UTC').astype(str), 10),
        'label': [0, 1] * 20,
        'x': np.arange(40),
        'partition': ['train', 'test', 'test', 'train'] * 10,
    })
    result = audit(df, target='label', time='timestamp', split='partition', strategy='time')
    assert result['original']['evidence']['time_violations'] == 20
    assert result['alternative']['evidence']['time_violations'] == 0
    assert result['alternative']['test_rows'] == 10
