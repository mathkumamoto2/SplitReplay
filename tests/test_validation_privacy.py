"""Ensure framework validation never echoes rejected form data or file metadata."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize(
    ('path', 'data', 'files'),
    [
        ('/api/audit', {'seed': 'SYNTHETIC_PRIVATE_MARKER'}, None),
        ('/api/audit', {'file': 'SYNTHETIC_PRIVATE_MARKER'}, None),
        ('/api/audit', None, {'target': ('SYNTHETIC_PRIVATE_MARKER.csv', b'x')}),
        ('/api/schema', {'file': 'SYNTHETIC_PRIVATE_MARKER'}, None),
        ('/api/schema', None, None),
        ('/api/audit', {'seed': 'SYNTHETIC_PRIVATE_MARKER' * 700}, None),
    ],
)
def test_validation_error_is_bounded_and_does_not_echo_input(path, data, files):
    with TestClient(app) as client:
        response = client.post(path, data=data, files=files)
    assert response.status_code == 422
    assert response.json() == {
        'detail': 'Check the audit configuration and uploaded file, then retry.',
    }
    assert 'SYNTHETIC_PRIVATE_MARKER' not in response.text
    assert len(response.content) < 128
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'


def test_valid_schema_and_domain_error_keep_their_contract():
    csv = ('label,x\n' + '\n'.join(f'{i % 2},{i}' for i in range(40))).encode()
    with TestClient(app) as client:
        valid = client.post('/api/schema', files={'file': ('sample.csv', csv)})
        invalid = client.post('/api/schema', files={'file': ('bad.csv', b'')})
    assert valid.status_code == 200
    assert valid.json()['rows'] == 40
    assert invalid.status_code == 422
    assert invalid.json() == {'detail': 'Upload a CSV no larger than 8 MiB.'}
