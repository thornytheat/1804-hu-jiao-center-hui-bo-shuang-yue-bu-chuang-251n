from collections import defaultdict
from hashlib import sha256
from .contracts import recall_ImportBatch, recall_Rejection
from .parser import recall_InvalidRow, recall_parse_rows, recall_parse_ticket


def recall_reconcile_delivery(payload):
    recall_indexed = defaultdict(list)
    recall_quarantine = []
    recall_delivery_count = 0
    for row, header, values in recall_parse_rows(payload):
        recall_delivery_count += 1
        if tuple(values) == header:
            recall_quarantine.append(recall_Rejection(row, '', 'REPEATED_HEADER', '交付文件分段表头'))
            continue
        recall_candidate = values[header.index('reference')] if len(values) == len(header) else ''
        try:
            recall_record = recall_parse_ticket(row, header, values)
        except recall_InvalidRow as recall_error:
            recall_quarantine.append(recall_Rejection(row, recall_candidate[:48], recall_error.code, str(recall_error)))
        else:
            recall_indexed[recall_record.identity()].append(recall_record)
    recall_accepted = []
    for key, recall_versions in sorted(recall_indexed.items()):
        recall_branches = {recall_item.payload() for recall_item in recall_versions}
        if len(recall_branches) == 1:
            recall_accepted.append(recall_versions[0])
            recall_rejected = recall_versions[1:]
            code = 'REDELIVERY'
        else:
            recall_rejected = recall_versions
            code = 'REVISION_CONFLICT'
        for recall_record in recall_rejected:
            recall_quarantine.append(recall_Rejection(recall_record.row, key[0], code, f'修订 {key[1]}'))
    recall_result = recall_ImportBatch(tuple(recall_accepted), tuple(sorted(recall_quarantine, key=lambda recall_item: recall_item.row)),
                         recall_delivery_count, sha256(payload).hexdigest())
    if not recall_result.reconciles:
        raise ValueError('导入笔数未对平')
    return recall_result
