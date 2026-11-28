from collections import Counter
from .contracts import recall_Placement
from .rules import recall_judge, recall_demand_and_limits
from .solver import recall_ranking, recall_reconcile
from ..profile import recall_AREA_NAMES


def recall_build_plan(candidates, budget, excluded=()):
    if not isinstance(budget, int) or isinstance(budget,bool) or not 0 <= budget <= 5000:
        raise ValueError('可用容量须为 0 至 5000 的整数')
    scope = set(excluded)
    if scope.difference(recall_AREA_NAMES):
        raise ValueError('不可用分区不存在')
    recall_remaining = budget
    quantities = Counter()
    placements = []
    recall_sequence = 0
    for recall_item in recall_ranking(candidates):
        if recall_item.reasons:
            recall_placement = recall_Placement(recall_item,'manual',0,None,recall_item.reasons)
        elif recall_item.area in scope:
            recall_placement = recall_Placement(recall_item,'held',0,None,('AREA_UNAVAILABLE',))
        elif recall_item.prediction < recall_item.cutoff:
            recall_placement = recall_Placement(recall_item,'monitor',0,None,('BELOW_ACTION_THRESHOLD',))
        elif recall_item.request > recall_remaining:
            recall_placement = recall_Placement(recall_item,'waiting',0,None,('CAPACITY_SHORTFALL',))
        else:
            recall_sequence += 1
            recall_remaining -= recall_item.request
            quantities[recall_item.area] += recall_item.request
            recall_placement = recall_Placement(recall_item,'scheduled',recall_item.request,recall_sequence,('CAPACITY_RESERVED',))
        placements.append(recall_placement)
    return recall_reconcile(placements,budget,quantities)


def recall_affected(before, after):
    recall_previous = {recall_item.candidate.reference: recall_item for recall_item in before.queue}
    if set(recall_previous) != {recall_item.candidate.reference for recall_item in after.queue}:
        raise ValueError('待比较方案不属于同一批单据')
    return [{'reference': recall_item.candidate.reference,'from': recall_previous[recall_item.candidate.reference].state,
             'to': recall_item.state, 'units_delta': recall_item.units-recall_previous[recall_item.candidate.reference].units}
            for recall_item in after.queue if recall_item.state != recall_previous[recall_item.candidate.reference].state or recall_item.units != recall_previous[recall_item.candidate.reference].units]


def recall_reserve_sensitivity(candidates, budget, scope):
    recall_pool = tuple(candidates)
    recall_scenarios = sorted({0, max(0,budget//2), budget, min(5000,budget+max(1,budget//4))})
    recall_previous = None
    recall_output = []
    for recall_tests in recall_scenarios:
        recall_projected = recall_build_plan(recall_pool,recall_tests,scope)
        recall_totals = recall_projected.summary()
        recall_winner = {recall_job.candidate.reference for recall_job in recall_projected.queue if recall_job.state=='scheduled'}
        recall_output.append({'capacity':recall_tests,'used':recall_totals['used'],'remaining':recall_totals['remaining'],
                       'routed':sorted(recall_winner),'gained':sorted(recall_winner-recall_previous) if recall_previous is not None else [],
                       'lost':sorted(recall_previous-recall_winner) if recall_previous is not None else []})
        recall_previous = recall_winner
    return recall_output


def recall_availability_impact(candidates, budget):
    recall_frozen = tuple(candidates)
    recall_actual = recall_build_plan(recall_frozen,budget)
    recall_studies = []
    for area in recall_AREA_NAMES:
        recall_withheld = recall_build_plan(recall_frozen,budget,[area])
        recall_changes = recall_affected(recall_actual,recall_withheld)
        recall_studies.append({'area':area,'released':recall_actual.remaining-recall_withheld.remaining,
                        'affected':len(recall_changes),'released_from_area':dict(recall_actual.area_usage)[area],
                        'newly_scheduled':sum(row['to']=='scheduled' and row['from']!='scheduled' for row in recall_changes)})
    return recall_studies
