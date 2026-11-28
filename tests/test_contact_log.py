from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from csv import DictReader
from io import StringIO
import pytest
from callbackbench.contact_log.service import recall_ReceiptStore,recall_export_plan,recall_fingerprint
from callbackbench.contact_log.contracts import recall_StalePlan,recall_ReplayConflict


def test_delivery_csv_has_exact_count_and_capacity(session):
    key,plan,_=session.preview()
    recall_result=recall_export_plan(plan,key)
    rows=list(DictReader(StringIO(recall_result.contents.decode('utf-8-sig'))))
    assert len(rows)==recall_result.row_count==len(plan.queue)
    assert sum(int(row['units']) for row in rows)==plan.summary()['used']
    assert sha256(recall_result.contents).hexdigest()==recall_result.sha256


def test_issue_is_idempotent_and_versioned(tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    recall_first,recall_fresh=store.publish('same-key','测试复核员',0,{'slots':9})
    recall_again,recall_replayed=store.publish('same-key','测试复核员',0,{'slots':9})
    assert recall_first==recall_again and recall_fresh and not recall_replayed
    recall_next_row,_=store.publish('different-key','测试复核员',1,{'slots':10})
    assert recall_next_row.revision==2 and recall_next_row.supersedes==recall_first.fingerprint
    assert store.revision(1)==recall_first


def test_changed_input_rejects_old_preview(session):
    # TRAP-54
    before,_,_=session.preview()
    recall_different,_,_=session.preview(0)
    assert before!=recall_different
    assert before==session.preview()[0]
    assert recall_fingerprint({'b':2,'a':1})==recall_fingerprint({'a':1,'b':2})


def test_changed_replay_payload_reports_conflict(tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    store.publish('same-key','测试复核员',0,{'slots':9})
    with pytest.raises(recall_ReplayConflict):
        store.publish('same-key','测试复核员',1,{'slots':15})
    assert len(store.timeline())==1


def test_concurrent_version_collision_never_double_signs(tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    def perform(j):
        try:
            return store.publish(f'key-{j}','测试复核员',0,{'candidate':j})[0].revision
        except recall_StalePlan:
            return None
    with ThreadPoolExecutor(max_workers=3) as recall_workers:
        recall_results=list(recall_workers.map(perform,range(3)))
    assert recall_results.count(1)==1
    assert len(store.timeline())==1


def test_sql_parameters_keep_operator_text(tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    operator="O'Liu / 晚班"
    recall_result,_=store.publish('safe-idempotency',operator,0,{'sheet':'完整'})
    assert recall_result.operator==operator
    assert store.latest().payload=={'sheet':'完整'}


def test_signoff_verification_detects_changed_payload(tmp_path):
    from callbackbench.contact_log.service import recall_verify_receipt_chain
    store=recall_ReceiptStore(tmp_path/'book.db')
    recall_original,_=store.publish('version-one','测试复核员',0,{'slots':9})
    store.publish('version-two','测试复核员',1,{'slots':10})
    assert recall_verify_receipt_chain(store)['healthy']
    from contextlib import closing
    with closing(store.connect()) as recall_conn:
        recall_conn.execute('UPDATE runbook SET document=? WHERE revision=?',('{"slots":11}',recall_original.revision))
    recall_audit=recall_verify_receipt_chain(store)
    assert not recall_audit['healthy']
    assert recall_audit['violations']==['PAYLOAD_MISMATCH:1']


def test_signed_report_totals_can_be_replayed(session,tmp_path):
    from callbackbench.contact_log.service import recall_signed_batch_totals,recall_signed_review_queue
    store=recall_ReceiptStore(tmp_path/'book.db')
    recall_signed=session.document()
    recall_entry,_=store.publish('docket-check','测试复核员',0,recall_signed)
    report=recall_signed_batch_totals(store,recall_entry.revision)
    assert report['cleared'] and report['total']==recall_signed['summary']['total']
    assert sum(report['by_area'].values())==recall_signed['summary']['used']
    recall_jobs=recall_signed_review_queue(store,recall_entry.revision)
    assert all(row['state']=='manual' for row in recall_jobs)
    assert len(recall_jobs)==recall_signed['summary']['states']['manual']
    assert recall_signed_batch_totals(store,77) is None
    assert recall_signed_review_queue(store,77) is None
