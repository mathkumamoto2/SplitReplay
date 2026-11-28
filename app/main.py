"""Local web application; uploads are processed transiently and not retained."""
from __future__ import annotations

from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .audit import MAX_BYTES, AuditError, audit, demo_data, load_csv, schema

STATIC = Path(__file__).parent / 'static'
app = FastAPI(title='SplitReplay', version='0.1.0')
app.mount('/assets', StaticFiles(directory=STATIC), name='assets')
slots = BoundedSemaphore(2)

@app.middleware('http')
async def security_headers(request: Request, call_next):
    # Reject oversized declared requests before multipart parsing. Public hosting
    # must also enforce streaming request-size and rate limits at its proxy.
    length = request.headers.get('content-length')
    if length is not None and length.isdecimal() and int(length) > MAX_BYTES + 64 * 1024:
        return JSONResponse({'detail': 'Request is too large.'}, status_code=413)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})

@app.get('/api/health')
def health():
    return {'status': 'ok'}

@app.get('/api/demo.csv', response_class=PlainTextResponse)
def sample():
    return PlainTextResponse(demo_data().to_csv(index=False), media_type='text/csv', headers={'Content-Disposition':'attachment; filename=synthetic-eeg.csv'})


def read_upload(file: UploadFile):
    try:
        return load_csv(file.file.read(MAX_BYTES + 1))
    finally:
        file.file.close()

@app.post('/api/schema')
def inspect(file: UploadFile = File(...)):
    try:
        return schema(read_upload(file))
    except AuditError as exc:
        raise HTTPException(422, str(exc)) from exc

@app.post('/api/audit')
def run_audit(file: UploadFile | None = File(None), target: str = Form('label'), group: str = Form('subject_id'), time: str = Form(''), split: str = Form(''), strategy: str = Form('group'), seed: int = Form(42), test_fraction: float = Form(.25)):
    if not slots.acquire(blocking=False):
        if file is not None:
            file.file.close()
        raise HTTPException(429, 'Audit capacity is busy. Try again shortly.')
    try:
        frame = read_upload(file) if file is not None else demo_data()
        return audit(frame, target=target, group=group, time=time, split=split, strategy=strategy, seed=seed, test_fraction=test_fraction)
    except AuditError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        slots.release()
