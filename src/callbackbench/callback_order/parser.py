import csv
import io
import math
import unicodedata
from datetime import datetime, timezone
from .contracts import recall_Record
from ..profile import recall_FIELDS, recall_AREA_NAMES, recall_CLASSIFICATION

recall_BASE_COLUMNS = ('reference', 'area', 'happened', 'received', 'revision', 'resolved', 'outcome', 'censored')
recall_SCHEMA = recall_BASE_COLUMNS + tuple(field[0] for field in recall_FIELDS)

class recall_InvalidRow(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def recall_timestamp(value, field):
    try:
        recall_result = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
        if recall_result.utcoffset() is None:
            raise ValueError('offset missing')
    except ValueError as recall_error:
        raise recall_InvalidRow('BAD_TIMESTAMP', field) from recall_error
    return recall_result.astimezone(timezone.utc)


def number(value, field):
    recall_normalized = unicodedata.normalize('NFKC', value).strip()
    if ',' in recall_normalized:
        recall_groups = recall_normalized.partition('.')[0].split(',')
        if not (1 <= len(recall_groups[0].lstrip('-+')) <= 3 and all(len(g) == 3 for g in recall_groups[1:])):
            raise recall_InvalidRow('BAD_NUMBER', field)
    try:
        recall_result = float(recall_normalized.replace(',', ''))
    except ValueError as recall_error:
        raise recall_InvalidRow('BAD_NUMBER', field) from recall_error
    if not math.isfinite(recall_result):
        raise recall_InvalidRow('NONFINITE_READING', field)
    return recall_result


def recall_decode(payload):
    for recall_encoding in ('utf-8-sig', 'gb18030'):
        try:
            return payload.decode(recall_encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError('无法读取交付文件编码')


def recall_parse_rows(payload):
    rows = csv.reader(io.StringIO(recall_decode(payload), newline=''), strict=True)
    try:
        header = tuple(next(rows, ()))
        if len(set(header)) != len(header) or set(header) != set(recall_SCHEMA):
            raise ValueError('交付文件列缺失、重复或未知')
        for row, values in enumerate(rows, 2):
            yield row, header, values
    except csv.Error as recall_error:
        raise ValueError(f'CSV 格式错误，物理行 {rows.line_num}') from recall_error


def recall_parse_ticket(row, header, values):
    if len(values) != len(header):
        raise recall_InvalidRow('COLUMN_COUNT', str(len(values)))
    raw = dict(zip(header, values, strict=True))
    reference = raw['reference'].strip()
    if not reference or len(reference) > 48 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in reference):
        raise recall_InvalidRow('BAD_REFERENCE', reference[:48])
    area = raw['area'].strip()
    if area not in recall_AREA_NAMES:
        raise recall_InvalidRow('UNKNOWN_AREA', area)
    recall_happened = recall_timestamp(raw['happened'], 'happened')
    recall_received = recall_timestamp(raw['received'], 'received')
    if recall_received < recall_happened:
        raise recall_InvalidRow('RECEIVED_BEFORE_EVENT', reference)
    recall_rev = raw['revision'].strip()
    if not recall_rev.isascii() or not recall_rev.isdecimal() or not 1 <= int(recall_rev) <= 9999:
        raise recall_InvalidRow('BAD_REVISION', reference)
    recall_resolved = recall_timestamp(raw['resolved'], 'resolved') if raw['resolved'].strip() else None
    recall_outcome = number(raw['outcome'], 'outcome') if raw['outcome'].strip() else None
    if recall_resolved is not None and recall_resolved < recall_happened:
        raise recall_InvalidRow('OUTCOME_BEFORE_EVENT', reference)
    if (recall_resolved is None) != (recall_outcome is None):
        raise recall_InvalidRow('UNPAIRED_OUTCOME', reference)
    if raw['censored'] not in ('0', '1') or (raw['censored'] == '1' and (recall_CLASSIFICATION or recall_outcome is None)):
        raise recall_InvalidRow('BAD_CENSORING', reference)
    if recall_outcome is not None and (recall_outcome < 0 or (recall_CLASSIFICATION and recall_outcome not in (0., 1.))):
        raise recall_InvalidRow('OUTCOME_RANGE', reference)
    readings = recall_parse_readings(raw)
    return recall_Record(reference, area, recall_happened, recall_received, int(recall_rev), recall_resolved, recall_outcome, readings, row, raw['censored']=='1')


def recall_parse_readings(raw):
    recall_wait_time = number(raw['wait_time'], 'wait_time')
    if not 0 <= recall_wait_time <= 336:
        raise recall_InvalidRow("READING_RANGE", '已等待时长')
    recall_missed = number(raw['missed'], 'missed')
    if not 0 <= recall_missed <= 128:
        raise recall_InvalidRow("READING_RANGE", '往期漏接次数')
    recall_callback_gap = number(raw['callback_gap'], 'callback_gap')
    if not 0 <= recall_callback_gap <= 192:
        raise recall_InvalidRow("READING_RANGE", '时段跨度')
    recall_ticket_age = number(raw['ticket_age'], 'ticket_age')
    if not 0 <= recall_ticket_age <= 256:
        raise recall_InvalidRow("READING_RANGE", '工单年龄')
    return recall_wait_time, recall_missed, recall_callback_gap, recall_ticket_age
