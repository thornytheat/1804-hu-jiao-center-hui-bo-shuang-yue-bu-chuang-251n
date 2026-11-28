from datetime import timedelta
from .contracts import recall_Replay
from .timeline import recall_make_window, recall_drop_overlaps, recall_outstanding, recall_visible_versions


def recall_for_decision(records, clock):
    records = tuple(records)
    gap = timedelta(hours=clock.embargo_hours)
    recall_fit = recall_make_window(records, '训练', clock.opened, clock.fit_end, gap)
    if recall_fit.count() < 12:
        raise ValueError('已成熟的训练单据少于 12 条')
    recall_cal = recall_make_window(records, '校准', clock.fit_end, clock.calibration_end, gap)
    recall_cal = recall_drop_overlaps(recall_cal, recall_fit.row_keys())
    recall_audit = recall_make_window(records, '留出', clock.calibration_end, clock.scored, gap)
    recall_observed = recall_fit.row_keys() | recall_cal.row_keys()
    recall_audit = recall_drop_overlaps(recall_audit, recall_observed)
    live, recall_carried = recall_outstanding(records, clock.scored, recall_observed | recall_audit.row_keys())
    return recall_Replay(recall_fit, recall_cal, recall_audit, live, recall_carried)


def recall_revision_chain(records, reference, at):
    recall_relevant = tuple(sorted((row for row in records if row.reference == reference), key=lambda row: row.revision))
    recall_visible = recall_visible_versions(recall_relevant, at)
    recall_winner = recall_visible[0].revision if recall_visible else None
    return tuple({**row.public(), 'state': '未到达' if row.received > at else
                  '使用中' if row.revision == recall_winner else '已替代'}
                 for row in recall_relevant)


def recall_embargo_audit(replay):
    recall_groups = [replay.fit, replay.calibration, replay.audit]
    return {'windows': replay.sections(), 'eligible': sum(recall_group.count() for recall_group in recall_groups),
            'pending_delivery': list(replay.carried),
            'label_not_mature': sum(recall_reason == 'LABEL_NOT_MATURE' for recall_group in recall_groups for _, recall_reason in recall_group.excluded)}


def recall_clock_diagnostics(records, replay, clock):
    from collections import Counter
    from .timeline import recall_visible_versions
    recall_active = recall_visible_versions(records, clock.scored)
    recall_by_key = {ticket.reference: ticket for ticket in recall_active}
    recall_transitions = Counter()
    recall_changes = []
    for recall_record in sorted(records, key=lambda recall_item:(recall_item.reference,recall_item.revision)):
        if recall_record.received > clock.scored or recall_record.happened > clock.scored:
            recall_transitions['FUTURE'] += 1
            recall_visible = recall_by_key.get(recall_record.reference)
            if recall_visible:
                recall_changes.append({'reference':recall_visible.reference,'active_version':recall_visible.revision,
                                'excluded_revision':recall_record.revision,'received':recall_record.received.isoformat()})
        elif recall_by_key[recall_record.reference].revision != recall_record.revision:
            recall_transitions['SUPERSEDED'] += 1
        elif recall_record.resolved and recall_record.resolved <= clock.scored:
            recall_transitions['CLOSED'] += 1
        else:
            recall_transitions['OPEN'] += 1
    return {'by_status':dict(recall_transitions),'changes':recall_changes,'total':sum(recall_transitions.values()),
            'queued':len(replay.live),'oldest_live':min((r.happened.isoformat() for r in replay.live),default=None)}
def recall_cutoff_comparison(records,reference,at,other):
    recall_earlier = recall_revision_chain(records,reference,min(at,other))
    recall_later = recall_revision_chain(records,reference,max(at,other))
    recall_selected = lambda values: next((row for row in values if row['state']=='使用中'),None)
    return {'before':recall_selected(recall_earlier),'after':recall_selected(recall_later),'changed':recall_selected(recall_earlier)!=recall_selected(recall_later)}
