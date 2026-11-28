from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from statistics import mean, stdev
from .calibration import recall_calibrate
from .contracts import recall_AreaCalibration, recall_CalibrationRelease

recall_POLICY = 'shared-with-area-override'
recall_MIN_AREA_SAMPLES = 8
# A short holdout cannot separate two calibrators: a handful of flipped outcomes moves the
# loss and coverage more than any plausible calibration gain, so the incumbent stays.
recall_MIN_HOLDOUT = 8


def recall_holdout_pairs(pairs):
    return [(forecast, row) for forecast, row in pairs
            if row.target is not None and not row.censored]


def recall_row_loss(prediction, actual, classification):
    return (prediction-actual)**2 if classification else abs(prediction-actual)


def recall_loss(mapping, pairs, classification):
    if not pairs:
        return None
    return mean(recall_row_loss(mapping.apply(forecast), row.target, classification)
                for forecast, row in pairs)


def recall_band_coverage(mapping, pairs):
    recall_hits = 0
    for forecast, row in pairs:
        low, high = mapping.band(forecast)
        recall_hits += low <= row.target <= high
    return recall_hits


def recall_signed_bias(mapping, pairs):
    if not pairs:
        return None
    return mean(mapping.apply(forecast)-row.target for forecast, row in pairs)


def recall_overestimate_count(mapping, pairs):
    return sum(mapping.apply(forecast) > row.target for forecast, row in pairs)


def recall_paired_noise(baseline, candidate, pairs, classification):
    """Standard error of the per-row loss improvement.

    Adoption must clear this margin, otherwise one or two rows decide the version.
    """
    if len(pairs) < 2:
        return None
    recall_differences = [
        recall_row_loss(candidate.apply(forecast), row.target, classification)
        - recall_row_loss(baseline.apply(forecast), row.target, classification)
        for forecast, row in pairs]
    recall_spread = stdev(recall_differences)
    if recall_spread == 0:
        return 0.
    return recall_spread/sqrt(len(recall_differences))


def recall_compare_area(area, shared, calibration_pairs, holdout_pairs):
    recall_classification = shared.classification
    recall_baseline_loss = recall_loss(shared, holdout_pairs, recall_classification)
    recall_common = dict(holdout_count=len(holdout_pairs),
                         holdout_positives=sum(row.target == 1 for _, row in holdout_pairs),
                         baseline_loss=recall_baseline_loss,
                         baseline_covered=recall_band_coverage(shared, holdout_pairs),
                         baseline_bias=recall_signed_bias(shared, holdout_pairs),
                         baseline_overestimate=recall_overestimate_count(shared, holdout_pairs))
    if not holdout_pairs:
        return recall_AreaCalibration(area, shared, None, shared, 'shared', decision='SHARED',
                                      reason='NO_MATURE_HOLDOUT', **recall_common)
    if len(calibration_pairs) < recall_MIN_AREA_SAMPLES:
        return recall_AreaCalibration(area, shared, None, shared, 'shared', decision='SHARED',
                                      reason='AREA_CALIBRATION_LOW_SUPPORT', **recall_common)
    recall_candidate = recall_calibrate(calibration_pairs, recall_classification)
    recall_candidate_loss = recall_loss(recall_candidate, holdout_pairs, recall_classification)
    recall_candidate_covered = recall_band_coverage(recall_candidate, holdout_pairs)
    recall_common.update(candidate_loss=recall_candidate_loss, candidate_covered=recall_candidate_covered,
                         candidate_bias=recall_signed_bias(recall_candidate, holdout_pairs),
                         candidate_overestimate=recall_overestimate_count(recall_candidate, holdout_pairs))
    if recall_candidate.status in {'NO_LABELS', 'SINGLE_CLASS', 'LOW_SUPPORT'}:
        return recall_AreaCalibration(area, shared, recall_candidate, shared, 'shared', decision='SHARED',
                                      reason='AREA_CALIBRATION_NOT_VALIDATED', **recall_common)
    recall_improvement = (None if recall_baseline_loss is None or recall_candidate_loss is None
                          else recall_baseline_loss - recall_candidate_loss)
    recall_noise = recall_paired_noise(shared, recall_candidate, holdout_pairs, recall_classification)
    recall_common.update(improvement=recall_improvement, standard_error=recall_noise)
    if len(holdout_pairs) < recall_MIN_HOLDOUT:
        return recall_AreaCalibration(area, shared, recall_candidate, shared, 'shared', decision='SHARED',
                                      reason='HOLDOUT_TOO_SHORT', **recall_common)
    # A swap needs both holdout facts: no truth lost from the interval and lower error.
    if recall_candidate_covered < recall_common['baseline_covered']:
        return recall_AreaCalibration(area, shared, recall_candidate, shared, 'shared', decision='SHARED',
                                      reason='HOLDOUT_COVERAGE_WORSE', **recall_common)
    if recall_improvement is None or recall_improvement <= 0:
        return recall_AreaCalibration(area, shared, recall_candidate, shared, 'shared', decision='SHARED',
                                      reason='HOLDOUT_LOSS_NOT_BETTER', **recall_common)
    # Small areas can flip an error metric with a handful of rows. Only adopt when the per-row
    # improvement is larger than its own sampling noise, i.e. the holdout gain is persistent.
    if recall_noise is not None and recall_improvement <= recall_noise:
        return recall_AreaCalibration(area, shared, recall_candidate, shared, 'shared', decision='SHARED',
                                      reason='HOLDOUT_GAIN_WITHIN_NOISE', **recall_common)
    return recall_AreaCalibration(area, shared, recall_candidate, recall_candidate, 'area', decision='ADOPTED',
                                  reason='HOLDOUT_BETTER_LOSS_AND_COVERAGE', **recall_common)


def recall_release_version(baseline, areas, classification, policy):
    recall_payload = {'policy': policy, 'classification': classification,
                      'baseline': baseline.public(),
                      'areas': [{'area': entry.area, 'decision': entry.decision, 'scope': entry.scope,
                                 'selected': entry.selected.public()} for entry in areas]}
    return 'cal-'+sha256(json.dumps(recall_payload, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()[:12]


def recall_compare_calibrations(calibration_pairs, holdout_pairs, classification, batch='', areas=None):
    """Choose the calibration release using a holdout window that never enters the fit.

    The shared calibrator is always fitted on the calibration window and remains the fallback
    for every area: only an area whose own fit wins on both loss and coverage is swapped in.
    ``areas`` lists every known district so that districts without mature holdout results are
    still reported, pinned to the incumbent calibrator.
    """
    recall_calibration = recall_holdout_pairs(calibration_pairs)
    recall_holdout = recall_holdout_pairs(holdout_pairs)
    recall_shared = recall_calibrate(recall_calibration, classification)
    recall_calibration_by_area = defaultdict(list)
    recall_holdout_by_area = defaultdict(list)
    for forecast, row in recall_calibration:
        recall_calibration_by_area[row.area].append((forecast, row))
    for forecast, row in recall_holdout:
        recall_holdout_by_area[row.area].append((forecast, row))
    recall_known = set(recall_calibration_by_area) | set(recall_holdout_by_area) | set(areas or ())
    recall_areas = tuple(recall_compare_area(area, recall_shared,
                                             recall_calibration_by_area[area],
                                             recall_holdout_by_area[area])
                         for area in sorted(recall_known))
    return recall_CalibrationRelease(recall_release_version(recall_shared, recall_areas,
                                                            classification, recall_POLICY),
                                     recall_POLICY, batch, classification, recall_shared, recall_areas)
