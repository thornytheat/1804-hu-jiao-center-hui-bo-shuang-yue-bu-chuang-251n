from math import ceil, isfinite
from .contracts import recall_Candidate
from ..reach_signals.service import recall_feature_facts, recall_scaled_inputs


def recall_demand_and_limits(readings, prediction, band):
    recall_wait_time, recall_missed, recall_callback_gap, recall_ticket_age = recall_scaled_inputs(readings)
    recall_expected_callbackbench = prediction
    recall_requested_callbackbench = 4+6*recall_wait_time+3*recall_ticket_age
    recall_deadline_callbackbench = ceil(20+17*recall_wait_time+31*recall_ticket_age)
    recall_cutoff_callbackbench = 0.33 + .06 * recall_ticket_age
    recall_priority_callbackbench = recall_expected_callbackbench * (1 + .25*recall_missed)

    recall_reasons = []
    if recall_missed>.83 and recall_ticket_age>.54:
        recall_reasons.append('CONSENT_LOOKUP_REQUIRED')
    if recall_callback_gap>.84 and recall_wait_time>.61:
        recall_reasons.append('RECIPIENT_WINDOW_MISMATCH')
    if recall_ticket_age>.92 and recall_wait_time<.20:
        recall_reasons.append('ESCALATION_DUE')

    return (recall_requested_callbackbench, recall_deadline_callbackbench, recall_cutoff_callbackbench,
            recall_priority_callbackbench, tuple(recall_reasons))


def recall_judge(ticket, signal, mapping, support, model, calibration=None):
    """Score one ticket with the exact calibrator that the receipt will cite.

    ``calibration`` carries the release version/scope; ``mapping`` must already be the
    per-area calibrator selected for this ticket so scheduling and signing agree.
    """
    raw = model.predict(signal.number)
    prediction = mapping.apply(raw)
    band = mapping.band(raw)
    if not isfinite(prediction):
        raise ValueError('预测应为有限值')
    request, recall_deadline, threshold, recall_priority, recall_errors = recall_demand_and_limits(ticket.readings, prediction, band)
    recall_reasons = recall_errors + support.reasons
    if mapping.status in {'NO_LABELS', 'SINGLE_CLASS', 'LOW_SUPPORT'}:
        recall_reasons += ('CALIBRATION_REVIEW',)
    recall_version = '' if calibration is None else calibration.version
    recall_scope = 'shared' if calibration is None else calibration.scope_for(ticket.area)
    return recall_Candidate(ticket.reference, ticket.area, round(prediction,6), tuple(round(v,6) for v in band),
                     max(1,ceil(request)), round(recall_priority,8), recall_reasons, threshold,
                     tuple(recall_feature_facts(ticket.readings)), recall_deadline, ticket.revision,
                     recall_version, recall_scope)
