import numpy as np
from .contracts import recall_FeatureShift


def recall_hist_counts(values, cuts):
    recall_assignments = np.searchsorted(cuts, values, side='right')
    return np.bincount(recall_assignments, minlength=len(cuts)+1)


def recall_fit_breaks(values):
    if not len(values):
        raise ValueError('漂移参考窗为空')
    source = np.asarray(values, dtype=float)
    raw = np.quantile(source, [.10,.25,.5,.75,.90])
    if np.ptp(source)<1e-9:
        recall_center = float(source[0])
        return (recall_center-max(1e-8, abs(recall_center)*1e-7), recall_center+max(1e-8, abs(recall_center)*1e-7))
    return tuple(float(recall_bound) for recall_bound in np.unique(raw) if source.min() < recall_bound < source.max())


def recall_stabilized_distribution(counts):
    recall_padded = np.asarray(counts, dtype=float) + .5
    return recall_padded / recall_padded.sum()


def recall_psi(reference_counts, live_counts):
    if not sum(live_counts):
        return 0.0
    recall_ref = recall_stabilized_distribution(reference_counts)
    recall_new = recall_stabilized_distribution(live_counts)
    return float(np.sum((recall_new-recall_ref)*np.log(recall_new/recall_ref)))


def recall_column_shift(name, train, live):
    cuts = recall_fit_breaks(train)
    recall_old = recall_hist_counts(train, cuts)
    recall_new = recall_hist_counts(live, cuts)
    return recall_FeatureShift(name, recall_psi(recall_old,recall_new), len(train), len(live),
                        tuple(int(v) for v in recall_old), tuple(int(v) for v in recall_new), cuts)
