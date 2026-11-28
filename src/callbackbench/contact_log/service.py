from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from .contracts import recall_Receipt, recall_ReplayConflict, recall_StalePlan
from .wire import recall_canonical_json, recall_fingerprint, recall_export_plan


class recall_ReceiptStore:
    def __init__(self,path):
        self.path = str(path)
        with closing(self.connect()) as connection:
            connection.execute('''CREATE TABLE IF NOT EXISTS runbook(
                revision INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL,
                operator TEXT NOT NULL, issued_at TEXT NOT NULL, document TEXT NOT NULL, supersedes TEXT)''')

    def connect(self):
        connection = sqlite3.connect(self.path,timeout=12,isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def hydrate(row):
        if row is None:
            return None
        return recall_Receipt(row['revision'],row['fingerprint'],row['operator'],row['issued_at'],
                       json.loads(row['document']),row['supersedes'])

    def latest(self):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute('SELECT * FROM runbook ORDER BY revision DESC LIMIT 1').fetchone())

    def revision(self, number):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute('SELECT * FROM runbook WHERE revision=?',(number,)).fetchone())

    def timeline(self):
        with closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute(
                'SELECT revision, fingerprint,operator,issued_at,supersedes FROM runbook ORDER BY revision DESC')]

    def publish(self,key,operator,expected,content):
        operator = operator.strip()
        if not 4 <= len(key) <= 96 or not 1 <= len(operator) <= 64:
            raise ValueError('签发人或重放标识格式错误')
        identity = recall_fingerprint(content)
        with closing(self.connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            existing = self.hydrate(connection.execute('SELECT * FROM runbook WHERE key=?',(key,)).fetchone())
            if existing:
                if existing.fingerprint != identity or existing.operator != operator:
                    raise recall_ReplayConflict('重放标识已绑定其他内容')
                return existing, False
            current = self.hydrate(connection.execute('SELECT * FROM runbook ORDER BY revision DESC LIMIT 1').fetchone())
            version = current.revision if current else 0
            if expected != version:
                raise recall_StalePlan(f'当前签发版本为 {version}')
            issued = datetime.now(timezone.utc).isoformat()
            supersedes = current.fingerprint if current else None
            receipt = recall_Receipt(version+1,identity,operator,issued,content,supersedes)
            connection.execute('INSERT INTO runbook VALUES (?,?,?,?,?,?,?)',
                               (receipt.revision,key,identity,operator,issued,recall_canonical_json(content),supersedes))
            return receipt, True


def recall_verify_receipt_chain(store):
    recall_index = list(reversed(store.timeline()))
    recall_previous = None
    recall_issues = []
    for recall_counter, recall_descriptor in enumerate(recall_index,1):
        row = store.revision(recall_descriptor['revision'])
        if row.revision!=recall_counter:
            recall_issues.append(f'REVISION_GAP:{row.revision}')
        if row.supersedes!=recall_previous:
            recall_issues.append(f'SUPERSEDES_MISMATCH:{row.revision}')
        if row.fingerprint!=recall_fingerprint(row.payload):
            recall_issues.append(f'PAYLOAD_MISMATCH:{row.revision}')
        recall_previous = row.fingerprint
    return {'healthy':len(recall_issues)==0,'versions':len(recall_index),'last':recall_previous,'violations':recall_issues}


def recall_signed_batch_totals(store,revision):
    from collections import defaultdict
    row = store.revision(revision)
    if row is None:
        return None
    if not {'queue','summary'} <= row.payload.keys():
        raise ValueError('签发回执没有方案清单')
    recall_numbers = defaultdict(int)
    recall_state_count = defaultdict(int)
    recall_references = set()
    for recall_item in row.payload['queue']:
        if recall_item['reference'] in recall_references:
            raise ValueError('签发快照含同号单据')
        recall_references.add(recall_item['reference'])
        recall_numbers[recall_item['area']] += recall_item['units']
        recall_state_count[recall_item['state']] += 1
    source = row.payload['summary']
    recall_cons = source['used']==sum(recall_numbers.values()) and len(recall_references)==source['total']
    return {'revision':revision,'fingerprint':row.fingerprint,'cleared':recall_cons,
            'by_area':dict(recall_numbers),'states':dict(recall_state_count),'total':len(recall_references),
            'capacity':source['capacity'],'remaining':source['remaining']}


def recall_signed_review_queue(store,revision):
    recall_signed = store.revision(revision)
    if recall_signed is None:
        return None
    return sorted((recall_entry for recall_entry in recall_signed.payload['queue'] if recall_entry['state']=='manual'),
                  key=lambda recall_item:(recall_item['deadline'],recall_item['area'],recall_item['reference']))
