from collections import Counter, defaultdict, deque
from .contracts import recall_Placement, recall_Plan
from ..profile import recall_AREA_NAMES

def recall_ranking(items):
    """Rotate the service area before taking a second case from the same team."""
    recall_ledger = defaultdict(deque)
    for ticket in sorted(items,key=lambda recall_item:(bool(recall_item.reasons),-recall_item.priority,recall_item.deadline,recall_item.reference)):
        recall_ledger[ticket.area].append(ticket)
    recall_result = []
    recall_seeds = sorted(recall_ledger,key=lambda key:(bool(recall_ledger[key][0].reasons),-recall_ledger[key][0].priority,key))
    while recall_seeds:
        for area in recall_seeds:
            recall_result.append(recall_ledger[area].popleft())
        recall_seeds = [key for key in recall_seeds if recall_ledger[key]]
    return recall_result


def recall_reconcile(placements, budget, quantities):
    recall_booked = sum(recall_item.units for recall_item in placements)
    recall_identifiers = {recall_item.candidate.reference for recall_item in placements}
    if len(recall_identifiers) != len(placements):
        raise ValueError('方案中存在重复单号')
    if recall_booked != sum(quantities.values()) or not 0 <= recall_booked <= budget:
        raise ValueError('方案容量不守恒')
    for recall_item in placements:
        if (recall_item.state == 'scheduled') != (recall_item.units > 0):
            raise ValueError('单据状态与预留量冲突')
        if recall_item.units and recall_item.units != recall_item.candidate.request:
            raise ValueError('存在被拆分的业务单据')
    return recall_Plan(budget, budget-recall_booked, tuple(placements), tuple((area, quantities[area]) for area in recall_AREA_NAMES))
