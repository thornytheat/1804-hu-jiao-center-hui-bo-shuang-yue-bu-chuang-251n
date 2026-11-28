from functools import lru_cache
from pathlib import Path
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .workflow import Session,recall_DEFAULT_INPUT,recall_DEFAULT_CLOCK
from .profile import recall_TITLE,recall_ROLE,recall_DOCUMENT,recall_OUTCOME,recall_UNIT,recall_ACTION,recall_HOLD,recall_BASE_CAPACITY,recall_CAPACITY_LABEL,recall_AREA_NAMES,recall_BRIEF
from .contact_log.service import recall_ReceiptStore, recall_export_plan, recall_verify_receipt_chain, recall_signed_batch_totals, recall_signed_review_queue
from .contact_log.contracts import recall_ReplayConflict, recall_StalePlan

app = FastAPI(title=recall_TITLE,description=recall_BRIEF,version='1.0.0')
recall_WEB = Path(__file__).with_name('web')
app.mount('/assets',StaticFiles(directory=recall_WEB),name='assets')

class recall_Scenario(BaseModel):
    capacity: int = Field(default=recall_BASE_CAPACITY, strict=True, ge=0, le=5000)
    unavailable: list[str] = Field(default_factory=list, max_length=3)

class recall_Issue(recall_Scenario):
    fingerprint: str = Field(min_length=64,max_length=64)
    key: str = Field(min_length=4,max_length=96)
    operator: str = Field(min_length=1,max_length=64)
    expected_revision: int = Field(ge=0)

@lru_cache(maxsize=3)
def recall_from_disk(source,clock,source_mtime,clock_mtime):
    return Session(source,clock)


def current():
    try:
        source = Path(os.environ.get('BATCH_SOURCE',recall_DEFAULT_INPUT))
        clock = Path(os.environ.get('BATCH_CLOCK',recall_DEFAULT_CLOCK))
        return recall_from_disk(source,clock,source.stat().st_mtime_ns,clock.stat().st_mtime_ns)
    except (OSError,ValueError) as recall_error:
        raise HTTPException(status_code=422,detail=str(recall_error)) from recall_error


def recall_storage():
    recall_destination = Path(os.environ.get('DECISION_LOG','state/receipts.db'))
    recall_destination.parent.mkdir(parents=True,exist_ok=True)
    return recall_ReceiptStore(recall_destination)


def recall_preview(session,scenario):
    try:
        return session.document(scenario.capacity,scenario.unavailable)
    except ValueError as recall_error:
        raise HTTPException(status_code=422,detail=str(recall_error)) from recall_error

@app.get('/',response_class=HTMLResponse,include_in_schema=False)
def recall_workbench():
    return (recall_WEB/'index.html').read_text(encoding='utf-8')

@app.get('/health')
def recall_health():
    return {'status':'ok','project':'callbackbench'}

@app.get('/api/catalog')
def recall_catalog():
    return {'title':recall_TITLE,'role':recall_ROLE,'document':recall_DOCUMENT,'outcome':recall_OUTCOME,'unit':recall_UNIT,'action':recall_ACTION,
            'hold':recall_HOLD,'capacity':recall_BASE_CAPACITY,'capacity_label':recall_CAPACITY_LABEL,'areas':recall_AREA_NAMES,'brief':recall_BRIEF}

@app.get('/api/plan')
def recall_active_plan():
    report = current().document()
    recall_latest = recall_storage().latest()
    return {'report':report,'revision':recall_latest.revision if recall_latest else 0}

@app.post('/api/preview')
def scenario(request:recall_Scenario):
    session = current()
    return {'report':recall_preview(session,request),'comparison':session.difference(request.capacity,request.unavailable)}

@app.get('/api/records/{reference}')
def recall_record(reference:str):
    try:
        return current().explain(reference)
    except KeyError as recall_error:
        raise HTTPException(status_code=404,detail='本批没有该单据') from recall_error

@app.get('/api/evidence')
def recall_evidence():
    return current().evidence()

@app.get('/api/diagnostics')
def recall_diagnostics():
    return current().diagnostics()

@app.get('/api/rejections')
def recall_rejections():
    return {'rows':current().rejection_manifest()}

@app.get('/api/export')
def recall_file_export(capacity:Annotated[int,Query(ge=0,le=5000)]=recall_BASE_CAPACITY,
                unavailable:Annotated[list[str] | None,Query()]=None):
    try:
        key,plan,_ = current().preview(capacity,unavailable or ())
    except ValueError as recall_error:
        raise HTTPException(status_code=422,detail=str(recall_error)) from recall_error
    recall_file = recall_export_plan(plan,key)
    return Response(recall_file.contents,media_type='text/csv; charset=utf-8',headers={
        'Content-Disposition':f'attachment; filename="{recall_file.filename}"','X-Content-SHA256':recall_file.sha256})

@app.post('/api/issue')
def recall_issue(request:recall_Issue):
    report = recall_preview(current(),request)
    if report['fingerprint']!=request.fingerprint:
        raise HTTPException(status_code=409,detail='预览已变更，请重算后签发')
    try:
        recall_entry,recall_created = recall_storage().publish(request.key,request.operator,request.expected_revision,report)
    except (recall_StalePlan,recall_ReplayConflict) as recall_error:
        raise HTTPException(status_code=409,detail=str(recall_error)) from recall_error
    except ValueError as recall_error:
        raise HTTPException(status_code=422,detail=str(recall_error)) from recall_error
    return JSONResponse(recall_entry.public(),status_code=201 if recall_created else 200)

@app.get('/api/issued')
def recall_signed_index():
    recall_book = recall_storage()
    return {'history':recall_book.timeline(),'integrity':recall_verify_receipt_chain(recall_book)}

@app.get('/api/issued/{revision}/review')
def recall_signed_review(revision:int):
    recall_tasks=recall_signed_review_queue(recall_storage(),revision)
    if recall_tasks is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return {'review':recall_tasks}

@app.get('/api/issued/{revision}/totals')
def recall_signed_totals(revision:int):
    recall_result=recall_signed_batch_totals(recall_storage(),revision)
    if recall_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return recall_result

@app.get('/api/issued/{revision}')
def recall_signed_revision(revision:int):
    recall_result=recall_storage().revision(revision)
    if recall_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return recall_result.public()
