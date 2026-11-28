import math
import numpy as np
from .contracts import recall_Calibration


def recall_stable_probability(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=float)))


def recall_observed_pairs(pairs):
    return [(forecast, row.target) for forecast, row in pairs if row.target is not None and not row.censored]


def recall_residual_radius(residuals):
    residuals = sorted(float(abs(recall_error)) for recall_error in residuals)
    if not residuals:
        return 0.0
    recall_rank = min(len(residuals), math.ceil((len(residuals) + 1) * .80))
    return residuals[recall_rank - 1]


def recall_calibrate(pairs, classification):
    recall_known = recall_observed_pairs(pairs)
    if not recall_known:
        return recall_Calibration(0., 1., 1. if classification else 0., 0, 'NO_LABELS', classification)
    recall_estimated, recall_measured = np.asarray(recall_known, dtype=float).T
    if classification and len(set(recall_measured)) < 2:
        return recall_Calibration(0., 1., recall_residual_radius(recall_estimated-recall_measured), len(recall_known), 'SINGLE_CLASS', classification)
    if len(recall_known) < 8:
        return recall_Calibration(0., 1., recall_residual_radius(recall_estimated-recall_measured), len(recall_known), 'LOW_SUPPORT', classification)
    if classification:
        recall_limited = np.clip(recall_estimated, 1e-6, 1.-1e-6)
        logits = np.log(recall_limited / (1-recall_limited))
        recall_alternatives = []
        for recall_temp in (.70, .85, 1., 1.15, 1.4, 1.8):
            recall_probabilities = recall_stable_probability(logits / recall_temp)
            recall_alternatives.append((float(np.mean((recall_probabilities-recall_measured)**2)), abs(recall_temp-1.), recall_temp))
        recall_temperature = min(recall_alternatives)[2]
        recall_shaped = recall_stable_probability(logits / recall_temperature)
        recall_spread = float(np.var(recall_shaped))
        recall_slope = float(np.clip(np.mean((recall_shaped-recall_shaped.mean()) * (recall_measured-recall_measured.mean())) / (recall_spread+.022), .50, 1.35))
        recall_bias = float((recall_measured.mean() - recall_slope * recall_shaped.mean())*.65)
        # Keep the exported calibrator affine in raw probability and compare on the calibrator window.
        recall_candidate = np.clip(recall_bias+recall_slope*recall_estimated, 0., 1.)
        if np.mean((recall_candidate-recall_measured)**2) >= np.mean((recall_estimated-recall_measured)**2):
            recall_bias, recall_slope, recall_candidate = 0., 1., recall_estimated
        return recall_Calibration(recall_bias, recall_slope, recall_residual_radius(recall_candidate-recall_measured), len(recall_known), 'AFFINE_VALIDATED', True)
    recall_bias = float(np.median(recall_measured-recall_estimated))
    return recall_Calibration(recall_bias, 1., recall_residual_radius(recall_measured-recall_estimated-recall_bias), len(recall_known), 'RESIDUAL_VALIDATED', False)
