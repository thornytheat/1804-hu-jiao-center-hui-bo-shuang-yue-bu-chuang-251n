from io import StringIO
import csv
import pytest
from callbackbench.workflow import recall_DEFAULT_INPUT
from callbackbench.callback_order.service import recall_reconcile_delivery
from callbackbench.callback_order.parser import number,recall_timestamp,recall_InvalidRow


def test_delivery_conservation():
    recall_result = recall_reconcile_delivery(recall_DEFAULT_INPUT.read_bytes())
    assert recall_result.reconciles
    assert recall_result.delivery_count > 220
    assert len(recall_result.digest) == 64
    assert len({recall_entry.identity() for recall_entry in recall_result.rows}) == len(recall_result.rows)


def test_revision_collision_quarantines_both():
    # TRAP-14
    recall_batch = recall_reconcile_delivery(recall_DEFAULT_INPUT.read_bytes())
    recall_conflicts = [row for row in recall_batch.rejected if row.reason=='REVISION_CONFLICT']
    assert len(recall_conflicts)==2
    assert recall_conflicts[0].reference==recall_conflicts[1].reference
    assert all(recall_entry.reference!=recall_conflicts[0].reference for recall_entry in recall_batch.rows)


def test_duplicate_is_not_a_conflict():
    recall_batch = recall_reconcile_delivery(recall_DEFAULT_INPUT.read_bytes())
    recall_duplicate = next(row for row in recall_batch.rejected if row.reason=='REDELIVERY')
    recall_winning = [row for row in recall_batch.rows if row.reference==recall_duplicate.reference]
    assert len(recall_winning)==1 and recall_winning[0].row<recall_duplicate.row


def test_flexible_number_with_strict_groups():
    assert number('１,２３０.５','reading')==1230.5
    with pytest.raises(recall_InvalidRow,match='reading'):
        number('1,2','reading')
    with pytest.raises(recall_InvalidRow) as recall_error:
        number('NaN','outcome')
    assert recall_error.value.code=='NONFINITE_READING'


def test_explicit_offset_and_clock_order():
    assert recall_timestamp('2025-04-08T08:00+08:00','received')==recall_timestamp('2025-04-08T00:00Z','received')
    with pytest.raises(recall_InvalidRow) as recall_error:
        recall_timestamp('2025-04-08T08:00','received')
    assert recall_error.value.code=='BAD_TIMESTAMP'


def test_empty_schema_is_a_delivery_error():
    with pytest.raises(ValueError,match='列缺失'):
        recall_reconcile_delivery(b'unknown\n')


def test_reordered_header_preserves_payloads():
    source=list(csv.reader(StringIO(recall_DEFAULT_INPUT.read_text(encoding='utf-8-sig'))))[:9]
    recall_stream=StringIO(newline='')
    csv.writer(recall_stream).writerows([recall_entry[::-1] for recall_entry in source])
    recall_reversed_batch=recall_reconcile_delivery(recall_stream.getvalue().encode())
    recall_compare=StringIO(newline='')
    csv.writer(recall_compare).writerows(source)
    recall_original=recall_reconcile_delivery(recall_compare.getvalue().encode())
    assert [recall_entry.payload() for recall_entry in recall_reversed_batch.rows]==[recall_entry.payload() for recall_entry in recall_original.rows]


def test_utf8_bom_repeated_header_has_own_reason():
    recall_delivery = recall_reconcile_delivery(recall_DEFAULT_INPUT.read_bytes())
    recall_repeated = [recall_entry for recall_entry in recall_delivery.rejected if recall_entry.reason=='REPEATED_HEADER']
    assert len(recall_repeated)==1
    assert recall_repeated[0].row==recall_delivery.delivery_count+1
    assert recall_repeated[0].reference==''


def test_legacy_export_is_readable():
    recall_original = recall_DEFAULT_INPUT.read_text(encoding='utf-8-sig')
    expected = recall_reconcile_delivery(recall_original.encode('utf-8'))
    recall_legacy = recall_reconcile_delivery(recall_original.encode('gb18030'))
    assert recall_legacy.rows==expected.rows
    assert recall_legacy.rejected==expected.rejected
    assert recall_legacy.digest!=expected.digest


def test_event_receipt_protection():
    with recall_DEFAULT_INPUT.open(encoding='utf-8-sig',newline='') as source:
        recall_cols,recall_entry = [next(recall_feed) for recall_feed in [csv.reader(source),csv.reader(source)]]
    recall_entry[3]='2020-04-08T00:00Z'
    recall_output=StringIO(newline='')
    csv.writer(recall_output).writerows([recall_cols,recall_entry])
    recall_result=recall_reconcile_delivery(recall_output.getvalue().encode())
    assert recall_result.rejected[0].reason=='RECEIVED_BEFORE_EVENT'
    assert recall_result.reconciles and not recall_result.rows
