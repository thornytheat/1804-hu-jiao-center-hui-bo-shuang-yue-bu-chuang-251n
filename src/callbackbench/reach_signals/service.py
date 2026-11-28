import numpy as np
from .contracts import recall_Scaling, recall_Support
from .derivations import recall_FEATURE_NAMES, recall_feature_facts, recall_signal_row, recall_scaled_inputs
from ..profile import recall_AREA_NAMES


def recall_as_matrix(rows):
    matrix = np.asarray([row.number for row in rows], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(recall_FEATURE_NAMES):
        raise ValueError('需要非空且列宽一致的特征矩阵')
    if not np.isfinite(matrix).all():
        raise ValueError('报告含非有限特征')
    return matrix


def recall_learn_geometry(rows):
    matrix = recall_as_matrix(rows)
    recall_center = np.median(matrix, axis=0)
    recall_quantiles = np.quantile(matrix, [.15, .85], axis=0)
    recall_width = recall_quantiles[1] - recall_quantiles[0]
    recall_degenerate = recall_width <= 1e-9
    return recall_Scaling(tuple(recall_center), tuple(np.where(recall_degenerate, 1., recall_width)),
                   tuple(name for name, recall_closed in zip(recall_FEATURE_NAMES, recall_degenerate, strict=True) if recall_closed), len(matrix))


def recall_to_standard(matrix, geometry):
    return (np.asarray(matrix, dtype=np.float64) - geometry.centers) / geometry.scales


def recall_support_check(row, geometry, seen_areas):
    recall_standard = recall_to_standard(row.number, geometry)
    recall_raw_positions = recall_scaled_inputs(row.source_values)
    recall_reasons = []
    recall_novel = [recall_FEATURE_NAMES[i] for i, recall_position in enumerate(recall_raw_positions) if not -.18 <= recall_position <= 1.18]
    if recall_novel:
        recall_reasons.append('OUTSIDE_READING_ENVELOPE')
    if row.area not in seen_areas:
        recall_reasons.append('AREA_WITHOUT_HISTORY')
    recall_columns = tuple(recall_FEATURE_NAMES[i] for i in np.argsort(-np.abs(recall_standard), kind='stable')[:3])
    recall_distance = float(np.max(np.abs(recall_standard)))
    if recall_distance > 4.2:
        recall_reasons.append('OUTSIDE_TRAINING_SUPPORT')
    return recall_Support(recall_distance, tuple(recall_reasons), tuple(recall_novel) or recall_columns)


def recall_per_area(rows):
    rows = tuple(rows)
    return {name: sum(row.area == name for row in rows) for name in recall_AREA_NAMES}


def recall_perturbation_paths(ticket, geometry):
    from dataclasses import replace
    from ..profile import recall_FIELDS
    recall_origin = recall_signal_row(ticket)
    raw = recall_origin.source_values
    recall_positive = []
    recall_negative = []
    for recall_position, (field,recall_label,recall_lower,recall_upper) in enumerate(recall_FIELDS):
        recall_span = float(recall_upper)-float(recall_lower)
        recall_step = max(.01, recall_span*.04)
        recall_measure = raw[recall_position]
        recall_upper_perturbation = list(raw)
        recall_lower_perturbation = list(raw)
        recall_upper_perturbation[recall_position] = recall_measure + recall_step
        recall_lower_perturbation[recall_position] = max(0.,recall_measure-recall_step)
        recall_up = recall_signal_row(replace(ticket,readings=tuple(recall_upper_perturbation)))
        recall_down = recall_signal_row(replace(ticket,readings=tuple(recall_lower_perturbation)))
        recall_positive.append((field,recall_label,recall_measure,recall_upper_perturbation[recall_position],recall_up))
        recall_negative.append((field,recall_label,recall_measure,recall_lower_perturbation[recall_position],recall_down))
    recall_findings = []
    baseline = recall_to_standard(recall_origin.number,geometry)
    for recall_up,recall_down in zip(recall_positive,recall_negative,strict=True):
        recall_high_delta = recall_to_standard(recall_up[-1].number,geometry)-baseline
        recall_low_delta = recall_to_standard(recall_down[-1].number,geometry)-baseline
        recall_fields = tuple(recall_FEATURE_NAMES[recall_slot] for recall_slot,value in enumerate(recall_high_delta) if abs(value)>1e-8)
        recall_findings.append({'field':recall_up[0],'label':recall_up[1],'original':recall_up[2],'low':recall_down[3],'high':recall_up[3],
                         'lower_input':recall_down[-1].number,'upper_input':recall_up[-1].number,'affected':recall_fields,
                         'span_movement':float(np.linalg.norm(recall_high_delta-recall_low_delta))})
    return recall_findings


def recall_feature_quality(rows,geometry):
    samples = tuple(rows)
    matrix = recall_to_standard(recall_as_matrix(samples),geometry)
    recall_violations = []
    for recall_slot, name in enumerate(recall_FEATURE_NAMES):
        recall_column = matrix[:,recall_slot]
        recall_center = float(np.median(recall_column))
        recall_deviations = np.abs(recall_column-recall_center)
        recall_violations.append({'feature':name,'max_robust_distance':float(np.max(recall_deviations)),
                           'beyond_training_width':int(np.count_nonzero(recall_deviations>1.)),
                           'same_center':int(np.count_nonzero(recall_deviations<1e-6))})
    return recall_violations
def recall_summarize_feature_flags(rows, geometry, observed_areas):
    items = [recall_support_check(row,geometry,observed_areas) for row in rows]
    recall_counters = {}
    for recall_item in items:
        for recall_column in recall_item.contributing:
            if recall_item.reasons:
                recall_counters[recall_column] = recall_counters.get(recall_column,0) + 1
    return {'review_columns':recall_counters,'observed':len(items),'accepted':sum(recall_item.accepted for recall_item in items),
            'out_of_support':sum(not recall_item.accepted for recall_item in items)}
