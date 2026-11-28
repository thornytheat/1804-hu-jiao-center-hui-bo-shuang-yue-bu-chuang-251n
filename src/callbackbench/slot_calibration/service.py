from collections import defaultdict
from statistics import mean, median
from .calibration import recall_calibrate, recall_residual_radius
from .contracts import recall_Validation, recall_resolve_calibration


def recall_benchmark(labels, classification):
    recall_settled = [recall_label for recall_label in labels if recall_label is not None]
    if not recall_settled:
        raise ValueError('参考线缺少成熟结果')
    return mean(recall_settled) if classification else median(recall_settled)


def recall_average_precision(points):
    recall_total = sum(recall_actual == 1 for _, recall_actual in points)
    if not recall_total:
        return None
    recall_buckets = defaultdict(list)
    for recall_estimate, recall_actual in points:
        recall_buckets[recall_estimate].append(recall_actual)
    recall_considered = recall_retrieved = 0
    recall_result = 0.0
    for recall_score in sorted(recall_buckets, reverse=True):
        recall_group = recall_buckets[recall_score]
        recall_hits = int(sum(recall_group))
        recall_retrieved += recall_hits
        recall_considered += len(recall_group)
        recall_result += recall_hits / recall_total * recall_retrieved / recall_considered
    return recall_result


def recall_evaluate(pairs, mapping, baseline, classification):
    recall_by_area = defaultdict(list)
    for raw, row in pairs:
        if row.target is None or row.censored:
            continue
        recall_mapping = recall_resolve_calibration(mapping, row.area)
        recall_estimate = recall_mapping.apply(raw)
        low, high = recall_mapping.band(raw)
        recall_by_area[row.area].append((recall_estimate, row.target, low <= row.target <= high))
    rows = [recall_record for recall_group in recall_by_area.values() for recall_record in recall_group]
    recall_loss = lambda guess, recall_actual: (guess-recall_actual)**2 if classification else abs(guess-recall_actual)
    recall_strata = tuple({'area': area, 'n': len(records), 'loss': round(mean(recall_loss(e, y) for e, y, _ in records), 6),
                    'covered': sum(recall_covered for _, _, recall_covered in records)} for area, records in sorted(recall_by_area.items()))
    return recall_Validation('Brier' if classification else 'MAE',
                      mean(recall_loss(recall_estimate, recall_actual) for recall_estimate, recall_actual, _ in rows) if rows else None,
                      mean(recall_loss(baseline, recall_actual) for _, recall_actual, _ in rows) if rows else None,
                      len(rows), sum(y == 1 for _, y, _ in rows) if classification else 0,
                      sum(recall_overlap for _, _, recall_overlap in rows),
                      recall_average_precision([(e,y) for e,y,_ in rows]) if classification else None, recall_strata)


def recall_audit_residuals(pairs,calibration):
    recall_signed_by_area = defaultdict(list)
    recall_radius_by_area = {}
    for recall_score,row in pairs:
        if row.target is None or row.censored:
            continue
        recall_mapping = recall_resolve_calibration(calibration,row.area)
        recall_signed_by_area[row.area].append(recall_mapping.apply(recall_score)-row.target)
        recall_radius_by_area[row.area] = recall_mapping.radius
    if not recall_signed_by_area:
        return {'median':None,'bias':None,'coverage':None,'bands':[]}
    recall_buckets = []
    for area in sorted(recall_signed_by_area):
        recall_signed = recall_signed_by_area[area]
        recall_inside = sum(abs(recall_error)<=recall_radius_by_area[area]+1e-12 for recall_error in recall_signed)
        recall_buckets.append({'area':area,'observed':len(recall_signed),'bias':mean(recall_signed),
                        'covered':recall_inside,'overestimate':sum(recall_error>0 for recall_error in recall_signed),
                        'underestimate':sum(recall_error<0 for recall_error in recall_signed)})
    recall_global_error = [recall_error for recall_group in recall_signed_by_area.values() for recall_error in recall_group]
    return {'median':median(recall_global_error),'bias':mean(recall_global_error),'bands':recall_buckets,
            'coverage':sum(row['covered'] for row in recall_buckets)/len(recall_global_error)}


def recall_reliability_points(pairs,mapping):
    recall_effective = [(recall_resolve_calibration(mapping,row.area).apply(recall_score),row.target)
                        for recall_score,row in pairs if row.target is not None and not row.censored]
    recall_classification = recall_resolve_calibration(mapping,'').classification
    if not recall_classification:
        return []
    recall_bins = [[] for _ in range(5)]
    for recall_projection,recall_actual in recall_effective:
        recall_bins[min(4,int(recall_projection*5))].append((recall_projection,recall_actual))
    recall_reliability = []
    for recall_index,points in enumerate(recall_bins):
        if points:
            recall_avg_pred = mean(prediction for prediction,_ in points)
            recall_rate = mean(recall_actual for _,recall_actual in points)
        else:
            recall_avg_pred = recall_rate = None
        recall_reliability.append({'bin':recall_index,'bounds':[recall_index/5,(recall_index+1)/5],'n':len(points),
                            'predicted':recall_avg_pred,'observed':recall_rate,
                            'gap':abs(recall_avg_pred-recall_rate) if points else None})
    return recall_reliability


def recall_choose_operating_threshold(pairs,mapping,missed_cost=3.,false_cost=1.):
    if min(missed_cost,false_cost)<=0:
        raise ValueError('复核成本须为正')
    if not recall_resolve_calibration(mapping,'').classification:
        return None
    labels = [(recall_resolve_calibration(mapping,recall_point.area).apply(recall_score),recall_point.target)
              for recall_score,recall_point in pairs if not recall_point.censored and recall_point.target is not None]
    if len({recall_label for _,recall_label in labels})<2:
        return None
    recall_cases = []
    for recall_level in (.15,.25,.35,.45,.55,.65,.75,.85):
        recall_missed = sum(recall_score<recall_level and recall_observed==1 for recall_score,recall_observed in labels)
        recall_unnecessary = sum(recall_score>=recall_level and recall_observed==0 for recall_score,recall_observed in labels)
        recall_cases.append({'threshold':recall_level,'missed':recall_missed,'unnecessary':recall_unnecessary,
                      'dispatch_loss':missed_cost*recall_missed+false_cost*recall_unnecessary})
    return {'minimum':min(recall_cases,key=lambda recall_item:(recall_item['dispatch_loss'],recall_item['missed'],recall_item['threshold'])),'grid':recall_cases}
