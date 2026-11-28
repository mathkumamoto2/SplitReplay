import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.responses import JSONResponse

from app.main import app
from app.middleware import MAX_REQUEST_BYTES, SecurityHeadersMiddleware, UploadGateMiddleware


def http_scope(headers=()):
    return {'type': 'http', 'method': 'POST', 'path': '/api/schema', 'headers': list(headers)}


def chunk(data, more=False):
    return {'type': 'http.request', 'body': data, 'more_body': more}


async def echo(scope, receive, send):
    message = await receive()
    await JSONResponse({'length': len(message['body'])})(scope, receive, send)


async def invoke(middleware, messages, headers=()):
    iterator = iter(messages)
    sent = []

    async def receive():
        return next(iterator)

    async def send(message):
        sent.append(message)

    await middleware(http_scope(headers), receive, send)
    return sent


@pytest.mark.parametrize('messages,headers,status', [
    ([chunk(b'abc', True), chunk(b'def')], (), 200),
    ([chunk(b'12345678', True), chunk(b'9')], (), 413),
    ([chunk(b'123456789')], [(b'content-length', b'3')], 413),
    ([], [(b'content-length', b'9')], 413),
    ([], [(b'content-length', b'-1')], 400),
    ([], [(b'content-length', b'2'), (b'content-length', b'3')], 400),
    ([chunk(b'abc')], [(b'content-length', b'2')], 400),
])
def test_body_gate_checks_actual_and_declared_sizes(messages, headers, status):
    gate = SecurityHeadersMiddleware(UploadGateMiddleware(echo, max_bytes=8))
    sent = asyncio.run(invoke(gate, messages, headers))
    assert sent[0]['status'] == status
    response_headers = dict(sent[0]['headers'])
    assert response_headers[b'cache-control'] == b'no-store'
    assert response_headers[b'x-content-type-options'] == b'nosniff'


def test_disconnect_releases_slot_without_response():
    async def scenario():
        gate = UploadGateMiddleware(echo, max_concurrent=1)
        assert await invoke(gate, [chunk(b'abc', True), {'type': 'http.disconnect'}]) == []
        assert (await invoke(gate, [chunk(b'abc')]))[0]['status'] == 200
    asyncio.run(scenario())


def test_timeout_and_capacity_release():
    async def scenario():
        gate = UploadGateMiddleware(echo, max_concurrent=1, timeout_seconds=.03)
        sent = []
        entered = asyncio.Event()

        async def receive_slow():
            entered.set()
            await asyncio.sleep(10)

        async def send(message):
            sent.append(message)

        task = asyncio.create_task(gate(http_scope(), receive_slow, send))
        await entered.wait()
        busy = await invoke(gate, [])
        assert busy[0]['status'] == 429
        assert dict(busy[0]['headers'])[b'retry-after'] == b'5'
        await task
        assert sent[0]['status'] == 408
        assert (await invoke(gate, [chunk(b'abc')]))[0]['status'] == 200
    asyncio.run(scenario())


def test_oversized_http_request_never_reaches_form_parser():
    client = TestClient(app)
    response = client.post('/api/schema', content=b'', headers={'Content-Length': str(MAX_REQUEST_BYTES + 1)})
    assert response.status_code == 413
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-frame-options'] == 'DENY'
