from collections import Counter
from .contracts import recall_ShiftReport
from .buckets import recall_column_shift, recall_fit_breaks, recall_hist_counts, recall_psi
from ..reach_signals.service import recall_FEATURE_NAMES, recall_support_check
from ..profile import recall_AREA_NAMES


def recall_watch(reference, present, geometry):
    recall_known = {row.area for row in reference}
    recall_outside = Counter(row.area for row in present if not recall_support_check(row, geometry, recall_known).accepted)
    recall_old_areas = Counter(row.area for row in reference)
    recall_new_areas = Counter(row.area for row in present)
    recall_buckets = [recall_column_shift(name, [r.number[i] for r in reference], [r.number[i] for r in present])
               for i, name in enumerate(recall_FEATURE_NAMES)]
    recall_risk = sum(recall_outside.values())
    recall_areas = tuple({'area': name, 'training': recall_old_areas[name], 'current': recall_new_areas[name], 'outside': recall_outside[name],
                   'share_delta': round(recall_new_areas[name]/max(1,len(present))-recall_old_areas[name]/max(1,len(reference)), 5)}
                  for name in recall_AREA_NAMES)
    recall_maximum = max(recall_entry.divergence for recall_entry in recall_buckets)
    if not present:
        recall_level = 'EMPTY'
    elif recall_risk/len(present) > .25:
        recall_level = 'HIGH_OOD'
    elif recall_maximum >= .25:
        recall_level = 'WATCH_SHIFT'
    else:
        recall_level = 'STABLE'
    return recall_ShiftReport(tuple(sorted(recall_buckets,key=lambda row: (-row.divergence, row.column))), recall_areas, recall_level, len(present), recall_risk)


def recall_largest_contributors(report, take=3):
    if take < 1:
        raise ValueError('至少保留一列漂移证据')
    return tuple(recall_feature.public() for recall_feature in report.features[:take])


def recall_conditional_population(report, reference, present):
    # A global mix change can hide a stable process in each work area.
    recall_evidence = []
    for area in recall_AREA_NAMES:
        recall_previous = tuple(row for row in reference if row.area==area)
        current = tuple(row for row in present if row.area==area)
        if not recall_previous or not current:
            recall_evidence.append({'area':area,'state':'NO_PAIR','source':len(recall_previous),'present':len(current),'variables':[]})
            continue
        recall_components = []
        for recall_column, name in enumerate(recall_FEATURE_NAMES):
            source = [row.number[recall_column] for row in recall_previous]
            recall_delivered = [row.number[recall_column] for row in current]
            recall_candidate = recall_column_shift(name,source,recall_delivered)
            recall_overall = next(recall_item for recall_item in report.features if recall_item.column==recall_candidate.column)
            recall_components.append({'feature':name,'conditional_psi':recall_candidate.divergence,
                               'global_psi':recall_overall.divergence,'excess':recall_candidate.divergence-recall_overall.divergence})
        recall_evidence.append({'area':area,'state':'LOW_COUNTS' if min(len(recall_previous),len(current))<8 else 'COMPARABLE',
                         'source':len(recall_previous),'present':len(current),
                         'variables':sorted(recall_components,key=lambda recall_item:(-recall_item['conditional_psi'],recall_item['feature']))})
    return recall_evidence


def recall_isolate_mix(reference,present):
    recall_source_areas = Counter(recall_item.area for recall_item in reference)
    recall_current_areas = Counter(recall_item.area for recall_item in present)
    if not recall_source_areas or not recall_current_areas:
        return {'balance':0.,'focus':None,'rows':[]}
    recall_n_old,recall_n_new = sum(recall_source_areas.values()),sum(recall_current_areas.values())
    recall_entries = []
    for area in recall_AREA_NAMES:
        recall_previous = recall_source_areas[area]/recall_n_old
        current = recall_current_areas[area]/recall_n_new
        recall_entries.append({'area':area,'before':recall_previous,'now':current,'distance':abs(current-recall_previous)})
    recall_dominant = max(recall_entries,key=lambda recall_item:(recall_item['distance'],recall_item['area']))
    return {'balance':sum(recall_item['distance'] for recall_item in recall_entries)/2,'focus':recall_dominant['area'],'rows':recall_entries}


def recall_window_feedback(area, baseline, current, threshold=.25):
    from math import isfinite
    if threshold<=0 or not isfinite(threshold):
        raise ValueError('漂移报警线须为正有限值')
    baseline = [row for row in baseline if row.area==area]
    current = [row for row in current if row.area==area]
    if not baseline or not current:
        return []
    recall_identified = []
    for recall_column, name in enumerate(recall_FEATURE_NAMES):
        recall_score = recall_column_shift(name,[row.number[recall_column] for row in baseline],[row.number[recall_column] for row in current])
        if recall_score.divergence>=threshold:
            recall_identified.append(recall_score.public())
    return sorted(recall_identified,key=lambda recall_item:(-recall_item['psi'],recall_item['feature']))
def recall_paired_historical_reasons(present,geometry,reference):
    recall_known = {recall_record.area for recall_record in reference}
    recall_suspect = [recall_support_check(recall_record,geometry,recall_known) for recall_record in present]
    counts = Counter(code for recall_finding in recall_suspect for code in recall_finding.reasons)
    return {'items':len(recall_suspect),'review':sum(not recall_finding.accepted for recall_finding in recall_suspect),
            'reasons':dict(counts),'furthest':max((recall_item.novelty for recall_item in recall_suspect),default=0.)}

def recall_observable_shift_alerts(present, reference, geometry):
    current = tuple(present)
    recall_training = tuple(reference)
    recall_changes = recall_watch(recall_training,current,geometry)
    return [{'area':area,'alerts':recall_window_feedback(area,recall_training,current)} for area in recall_AREA_NAMES
            if any(recall_part['area']==area and recall_part['current']>=3 for recall_part in recall_changes.areas)]
