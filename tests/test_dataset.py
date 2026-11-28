import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.audit import audit, demo_data
from app.dataset import AuditError, MAX_BYTES, MAX_FIELD_CHARS, load_csv
from app.main import app


def csv_bytes(header: str, row: str) -> bytes:
    return (header + '\n' + (row + '\n') * 40).encode('utf-8')


def test_quoted_values_bom_and_identifier_preservation():
    frame = load_csv(b'\xef\xbb\xbf' + csv_bytes('id,label,description', '001,NA,"quoted, value"'))
    assert frame.iloc[0].tolist() == ['001', 'NA', 'quoted, value']


def test_whitespace_only_is_missing_but_nonempty_text_is_preserved():
    frame = load_csv(csv_bytes('id,label,feature', ' 001 ,NA,  '))
    assert frame.iloc[0]['id'] == ' 001 '
    assert frame.iloc[0]['label'] == 'NA'
    assert frame['feature'].isna().all()


@pytest.mark.parametrize('header', ['id, id', 'id,id', 'id,', 'id, label', 'id,' + 'x' * 129, 'id,\tlabel'])
def test_invalid_header(header):
    with pytest.raises(AuditError, match='Column names'):
        load_csv(csv_bytes(header, '1,2'))


def test_payload_and_field_limits():
    with pytest.raises(AuditError, match='8 MiB'):
        load_csv(b'x' * (MAX_BYTES + 1))
    with pytest.raises(AuditError, match='fields must be'):
        load_csv(csv_bytes('id,label', '1,' + 'x' * (MAX_FIELD_CHARS + 1)))
    with pytest.raises(AuditError, match='NUL'):
        load_csv(csv_bytes('id,label', '1,\x00'))


@pytest.mark.parametrize('role', ['subject_id', 'label'])
def test_missing_required_roles_rejected(role):
    frame = demo_data().astype({role: str})
    frame.loc[0, role] = ' \t '
    with pytest.raises(AuditError, match='must not be missing'):
        audit(frame, target='label', group='subject_id')


def test_categorical_and_missing_numeric_features():
    frame = demo_data()
    frame['site'] = np.where(frame['label'] == 0, 'north', 'south').astype(object)
    frame.loc[0:80, 'site'] = np.nan
    frame.loc[0:80, 'alpha'] = np.nan
    report = audit(frame, target='label', group='subject_id')
    assert 0 <= report['alternative']['macro_f1'] <= 1
    assert report['alternative']['evidence']['group_overlap'] == 0


def test_schema_returns_actionable_csv_error():
    client = TestClient(app)
    response = client.post('/api/schema', files={'file': ('bad.csv', b'id,label\n1,2,3', 'text/csv')})
    assert response.status_code == 422
    assert 'line 2' in response.json()['detail']
