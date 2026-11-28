from .contracts import recall_Signals

recall_FEATURE_NAMES = ('wait_time', 'missed', 'callback_gap', 'ticket_age', 'queue_fatigue', 'retry_history', 'reach_spread', 'aged_case')


def recall_derive(values):
    recall_wait_time, recall_missed, recall_callback_gap, recall_ticket_age = recall_scaled_inputs(values)
    recall_queue_fatigue = recall_wait_time*recall_ticket_age
    recall_retry_history = recall_missed*(1-recall_callback_gap)
    recall_reach_spread = abs(recall_callback_gap-.5)
    recall_aged_case = recall_ticket_age*recall_ticket_age
    return (recall_wait_time, recall_missed, recall_callback_gap, recall_ticket_age,
            recall_queue_fatigue, recall_retry_history, recall_reach_spread, recall_aged_case)


def recall_signal_row(ticket):
    recall_derived = recall_derive(ticket.readings)
    return recall_Signals(ticket.reference, ticket.area, recall_derived, ticket.readings, ticket.outcome, ticket.censored)


def recall_scaled_inputs(values):
    recall_wait_time, recall_missed, recall_callback_gap, recall_ticket_age = values
    recall_wait_time_fraction = (recall_wait_time - 2.) / (42. - 2.)
    recall_missed_fraction = (recall_missed - 0.) / (8. - 0.)
    recall_callback_gap_fraction = (recall_callback_gap - 1.) / (24. - 1.)
    recall_ticket_age_fraction = (recall_ticket_age - 0.) / (32. - 0.)
    return recall_wait_time_fraction, recall_missed_fraction, recall_callback_gap_fraction, recall_ticket_age_fraction


def recall_feature_facts(values):
    recall_normalized = recall_scaled_inputs(values)
    recall_calculated = recall_derive(values)
    return [{'field': name, 'raw': raw, 'position': round(recall_pos, 4), 'derived': round(recall_mix, 5)}
            for name, raw, recall_pos, recall_mix in zip(recall_FEATURE_NAMES[:4], values, recall_normalized, recall_calculated[4:], strict=True)]
