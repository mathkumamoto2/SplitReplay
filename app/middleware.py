"""Bounded request admission before FastAPI parses multipart bodies."""
from __future__ import annotations

import asyncio
from threading import BoundedSemaphore

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .dataset import MAX_BYTES

MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
UPLOAD_TIMEOUT_SECONDS = 30


class UploadGateMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int = MAX_REQUEST_BYTES,
        max_concurrent: int = 2,
        timeout_seconds: float = UPLOAD_TIMEOUT_SECONDS,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_seconds = timeout_seconds
        self.slots = BoundedSemaphore(max_concurrent)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http' or scope['method'] != 'POST':
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str) -> None:
            headers = {'Retry-After': '5'} if status == 429 else None
            await JSONResponse({'detail': detail}, status_code=status, headers=headers)(scope, receive, send)

        lengths = [value for name, value in scope['headers'] if name.lower() == b'content-length']
        declared_length = None
        if lengths:
            if len(lengths) != 1 or len(lengths[0]) > 20 or not lengths[0].isdigit():
                await reject(400, 'Invalid Content-Length header.')
                return
            declared_length = int(lengths[0])
            if declared_length > self.max_bytes:
                await reject(413, 'Request is too large.')
                return

        if not self.slots.acquire(blocking=False):
            await reject(429, 'Audit capacity is busy. Try again shortly.')
            return
        try:
            # Admit only a bounded body before invoking the multipart parser.
            # A bytearray also bounds allocation overhead for fragmented uploads.
            body = bytearray()
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    while True:
                        message = await receive()
                        if message['type'] == 'http.disconnect':
                            return
                        chunk = message.get('body', b'')
                        if len(body) + len(chunk) > self.max_bytes:
                            await reject(413, 'Request is too large.')
                            return
                        body.extend(chunk)
                        if not message.get('more_body', False):
                            break
            except TimeoutError:
                await reject(408, 'Upload timed out. Try again.')
                return
            if declared_length is not None and len(body) != declared_length:
                await reject(400, 'Content-Length does not match the request body.')
                return

            # Replay the admitted body once, then forward disconnect events.
            # FastAPI remains responsible for form parsing and temporary files.
            admitted: bytes | None = bytes(body)
            del body

            async def replay() -> Message:
                nonlocal admitted
                if admitted is None:
                    return await receive()
                message = {'type': 'http.request', 'body': admitted, 'more_body': False}
                admitted = None
                return message

            await self.app(scope, replay, send)
        finally:
            self.slots.release()


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        async def secure_send(message: Message) -> None:
            if message['type'] == 'http.response.start':
                headers = MutableHeaders(scope=message)
                headers['X-Content-Type-Options'] = 'nosniff'
                headers['Referrer-Policy'] = 'no-referrer'
                headers['X-Frame-Options'] = 'DENY'
                headers['Cross-Origin-Resource-Policy'] = 'same-origin'
                headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=()'
                headers['Content-Security-Policy'] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "connect-src 'self'; object-src 'none'; frame-ancestors 'none'; "
                    "base-uri 'none'; form-action 'self'"
                )
                if scope['path'].startswith('/api/'):
                    headers['Cache-Control'] = 'no-store'
            await send(message)

        await self.app(scope, receive, secure_send)
