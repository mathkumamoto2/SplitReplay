"""Local web application; uploads are processed transiently and not retained."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .audit import audit, demo_data, schema
from .dataset import AuditError, MAX_BYTES, load_csv
from .middleware import SecurityHeadersMiddleware, UploadGateMiddleware

STATIC = Path(__file__).parent / 'static'
app = FastAPI(title='SplitReplay', version='0.1.0')
app.mount('/assets', StaticFiles(directory=STATIC), name='assets')
app.add_middleware(UploadGateMiddleware)
app.add_middleware(SecurityHeadersMiddleware)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation payload includes the rejected input and can
    # serialize multipart file metadata. Keep untrusted values out of responses.
    return JSONResponse(
        {'detail': 'Check the audit configuration and uploaded file, then retry.'},
        status_code=422,
    )


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})


@app.get('/api/health')
def health():
    return {'status': 'ok'}


@app.get('/api/demo.csv', response_class=PlainTextResponse)
def sample():
    return PlainTextResponse(
        demo_data().to_csv(index=False), media_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename=synthetic-eeg.csv'},
    )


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
def run_audit(
    file: UploadFile | None = File(None),
    target: str = Form('label'),
    group: str = Form('subject_id'),
    time: str = Form(''),
    split: str = Form(''),
    strategy: str = Form('group'),
    seed: int = Form(42),
    test_fraction: float = Form(.25),
    repeats: int = Form(1),
):
    try:
        frame = read_upload(file) if file is not None else demo_data()
        return audit(
            frame, target=target, group=group, time=time, split=split,
            strategy=strategy, seed=seed, test_fraction=test_fraction, repeats=repeats,
        )
    except AuditError as exc:
        raise HTTPException(422, str(exc)) from exc
