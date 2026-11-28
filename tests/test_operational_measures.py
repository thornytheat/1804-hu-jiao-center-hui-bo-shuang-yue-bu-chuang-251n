from callbackbench.reach_signals.derivations import recall_derive,recall_scaled_inputs
from callbackbench.callback_slots.service import recall_demand_and_limits

import pytest

recall_READINGS = (22.0, 4.0, 12.5, 16.0)


def test_queue_fatigue_at_working_midpoint():
    recall_actual = recall_derive(recall_READINGS)[4]
    assert recall_actual == pytest.approx(0.25)
    assert recall_scaled_inputs(recall_READINGS)[0] == pytest.approx(0.5)
    assert recall_derive(recall_READINGS)[0] == pytest.approx(0.5)

def test_retry_history_at_working_midpoint():
    recall_actual = recall_derive(recall_READINGS)[5]
    assert recall_actual == pytest.approx(0.25)
    assert recall_scaled_inputs(recall_READINGS)[1] == pytest.approx(0.5)
    assert recall_derive(recall_READINGS)[1] == pytest.approx(0.5)

def test_reach_spread_at_working_midpoint():
    recall_actual = recall_derive(recall_READINGS)[6]
    assert recall_actual == pytest.approx(0.0)
    assert recall_scaled_inputs(recall_READINGS)[2] == pytest.approx(0.5)
    assert recall_derive(recall_READINGS)[2] == pytest.approx(0.5)

def test_aged_case_at_working_midpoint():
    recall_actual = recall_derive(recall_READINGS)[7]
    assert recall_actual == pytest.approx(0.25)
    assert recall_scaled_inputs(recall_READINGS)[3] == pytest.approx(0.5)
    assert recall_derive(recall_READINGS)[3] == pytest.approx(0.5)


def test_callback_slots_independent_dimension_capacity():
    recall_required, recall_minutes, threshold, recall_rank, recall_flags = recall_demand_and_limits(recall_READINGS,11.,(4.,16.))
    assert recall_required == pytest.approx(8.5)
    assert recall_minutes == 44
    assert recall_required > 0 and recall_minutes > 0
    assert not recall_flags and recall_rank > 0

def test_reach_signals_source_boundaries():
    recall_floor, recall_ceiling = (2.0, 0.0, 1.0, 0.0), (42.0, 8.0, 24.0, 32.0)
    assert recall_scaled_inputs(recall_floor) == (0.,0.,0.,0.)
    assert recall_scaled_inputs(recall_ceiling) == (1.,1.,1.,1.)
    assert len(recall_derive(recall_floor)) == len(recall_derive(recall_ceiling)) == 8
