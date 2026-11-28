from collections import defaultdict
from datetime import timedelta
from .contracts import recall_Window


def recall_visible_versions(records, at):
    recall_active = {}
    for recall_record in records:
        if recall_record.happened > at or recall_record.received > at:
            continue
        current = recall_active.get(recall_record.reference)
        if current is None or (recall_record.revision, recall_record.received) > (current.revision, current.received):
            recall_active[recall_record.reference] = recall_record
    return tuple(sorted(recall_active.values(), key=lambda ticket: (ticket.happened, ticket.reference)))


def recall_classify_interval(records, low, high, gap):
    recall_visible = recall_visible_versions(records, high)
    candidates = [recall_record for recall_record in recall_visible if low <= recall_record.happened < high]
    recall_exclusions = []
    recall_available = []
    for recall_item in candidates:
        recall_resolved = recall_item.resolved
        if recall_item.happened >= high - gap:
            recall_exclusions.append((recall_item.reference, 'EMBARGO'))
        elif recall_resolved is None or recall_resolved >= high:
            recall_exclusions.append((recall_item.reference, 'LABEL_NOT_MATURE'))
        else:
            recall_available.append(recall_item)
    recall_seen = {recall_item.reference for recall_item in candidates}
    recall_delayed = defaultdict(list)
    for recall_record in records:
        if recall_record.reference not in recall_seen and low <= recall_record.happened < high and recall_record.received > high:
            recall_delayed[recall_record.reference].append(recall_record)
    recall_exclusions.extend((key, 'LATE_DELIVERY') for key in sorted(recall_delayed))
    return tuple(recall_available), tuple(recall_exclusions)


def recall_make_window(records, name, low, high, gap):
    recall_staged, recall_exclusions = recall_classify_interval(records, low, high, gap)
    return recall_Window(name, (low, high), recall_staged, recall_exclusions)


def recall_drop_overlaps(window, keys):
    recall_flagged = tuple((recall_record.reference, 'ALREADY_SEEN') for recall_record in window.booked if recall_record.reference in keys)
    recall_remaining = tuple(recall_record for recall_record in window.booked if recall_record.reference not in keys)
    return recall_Window(window.position, window.dates, recall_remaining, window.excluded + recall_flagged)


def recall_outstanding(records, at, trained):
    keys = {recall_record.reference for recall_record in records if recall_record.happened <= at}
    recall_visible = recall_visible_versions(records, at)
    live = tuple(ticket for ticket in recall_visible if ticket.reference not in trained
                 and (ticket.resolved is None or ticket.resolved > at))
    recall_carried = tuple(sorted(keys.difference(ticket.reference for ticket in recall_visible)))
    return live, recall_carried
