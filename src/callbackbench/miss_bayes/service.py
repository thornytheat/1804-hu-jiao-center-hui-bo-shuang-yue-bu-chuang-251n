from hashlib import sha256
from math import isfinite
import numpy as np
from .contracts import recall_Fitted
from .estimator import train
from ..profile import recall_ALGORITHM,recall_CLASSIFICATION
from ..reach_signals.service import recall_as_matrix, recall_FEATURE_NAMES


def recall_fit(signals):
    recall_pool = tuple(signals)
    if len({row.reference for row in recall_pool})!=len(recall_pool):
        raise ValueError('训练存在重复单据')
    recall_matured = [r for r in recall_pool if r.target is not None and (recall_ALGORITHM=='survival' or not r.censored)]
    if len(recall_matured)<12:
        raise ValueError('训练至少需要 12 条已成熟单据')
    x = recall_as_matrix(recall_matured)
    y = np.asarray([row.target for row in recall_matured],dtype=float)
    if not np.isfinite(y).all() or (y<0).any():
        raise ValueError('训练标签非法')
    if recall_CLASSIFICATION and not set(y).issubset({0.,1.}):
        raise ValueError('分类标签必须为 0 或 1')
    censored = np.asarray([row.censored for row in recall_matured],dtype=bool)
    if recall_CLASSIFICATION and len(set(y))==1:
        recall_rate = float((y.sum()+1)/(len(y)+2))
        recall_callback = lambda matrix: np.full(len(matrix),recall_rate)
        recall_parameters = {'fallback':'SINGLE_CLASS_TRAINING','prior':recall_rate}
    else:
        recall_callback,recall_parameters = train(x,y,censored)
    recall_signature = sha256(np.asarray(np.column_stack((x,y,censored)),dtype='<f8').tobytes()).hexdigest()
    return recall_Fitted(recall_ALGORITHM,recall_callback,{**recall_parameters,'fit_sha256':recall_signature},len(recall_FEATURE_NAMES),recall_CLASSIFICATION,len(x))


def recall_paired(model, records):
    rows = tuple(records)
    if not rows:
        return ()
    recall_forecasts = model.batch(recall_as_matrix(rows))
    return tuple((float(recall_estimate),row) for recall_estimate,row in zip(recall_forecasts,rows,strict=True))


def recall_local_sensitivity(model, row, delta=.04):
    if not isfinite(delta) or delta<=0:
        raise ValueError('扰动尺度必须为正数')
    recall_origin = row.vector()
    recall_patterns = np.repeat(recall_origin[None,:],len(recall_origin),axis=0)
    recall_locations = np.arange(len(recall_origin))
    recall_patterns[recall_locations,recall_locations]+=delta
    prediction = model.predict(recall_origin)
    recall_change = model.batch(recall_patterns)-prediction
    return [{'feature':name,'difference':round(float(recall_effect),8),'change':delta}
            for name,recall_effect in zip(recall_FEATURE_NAMES,recall_change,strict=True)]


def recall_measurement_uncertainty(model, measurements):
    from .contracts import recall_Fitted
    recall_variants = tuple(measurements)
    if not recall_variants:
        return []
    recall_alternatives = []
    for recall_probe in recall_variants:
        recall_alternatives += [recall_probe['lower_input'],recall_probe['upper_input']]
    forecast = model.batch(recall_alternatives)
    recall_summary = []
    for recall_position,recall_probe in enumerate(recall_variants):
        low,high = forecast[2*recall_position:2*recall_position+2]
        recall_center = {key:recall_probe[key] for key in ('field','label','original','low','high','affected','span_movement')}
        recall_center.update({'forecast_at_low':float(low),'forecast_at_high':float(high),
                       'marginal_difference':float(high-low),'monotonic_here':bool(high>=low)})
        recall_summary.append(recall_center)
    return recall_summary


def recall_grouped_fit_effects(model, samples):
    from collections import defaultdict
    recall_observations = recall_paired(model,[recall_item for recall_item in samples if not recall_item.censored and recall_item.target is not None])
    recall_lanes = defaultdict(list)
    for recall_projection,recall_point in recall_observations:
        recall_lanes[recall_point.area].append((recall_projection,recall_point.target))
    recall_evidence = []
    for recall_district,pairs in sorted(recall_lanes.items()):
        recall_predictions, recall_actual = np.asarray(pairs).T
        recall_evidence.append({'district':recall_district,'votes':len(pairs),'residual_mean':float(np.mean(recall_actual-recall_predictions)),
                         'prediction_min':float(recall_predictions.min()),'prediction_max':float(recall_predictions.max()),
                         'overestimate_count':int(np.count_nonzero(recall_predictions>recall_actual)),
                         'underestimate_count':int(np.count_nonzero(recall_predictions<recall_actual))})
    return recall_evidence
def recall_attribution_breakdown(model,signal):
    recall_measures = sorted(recall_local_sensitivity(model,signal),key=lambda recall_item:(-abs(recall_item['difference']),recall_item['feature']))
    recall_total = sum(abs(recall_item['difference']) for recall_item in recall_measures)
    return [{**recall_score,'share':abs(recall_score['difference'])/recall_total if recall_total else 0.} for recall_score in recall_measures]


def recall_scored_revisions(model,records):
    recall_features = tuple(records)
    return [{'reference':row.reference,'area':row.area,'estimate':recall_score,
             'mature':row.target is not None,'censored':row.censored} for recall_score,row in recall_paired(model,recall_features)]

def recall_low_high_accounts(model, data):
    recall_result = list(recall_paired(model,data))
    if not recall_result:
        return {'smallest':None,'largest':None,'n':0}
    recall_sorted_results = sorted(recall_result,key=lambda recall_item:(recall_item[0],recall_item[1].reference))
    recall_edges = recall_sorted_results[0], recall_sorted_results[-1]
    return {'smallest':{'forecast':recall_edges[0][0],'ref':recall_edges[0][1].reference},
            'largest':{'forecast':recall_edges[1][0],'ref':recall_edges[1][1].reference},'n':len(recall_result)}
