from dataclasses import replace
import pytest
from callbackbench.callback_slots.service import recall_build_plan,recall_affected,recall_demand_and_limits
from callbackbench.profile import recall_BASE_CAPACITY,recall_AREA_NAMES


def test_default_reservation_reconciles(session):
    # TRAP-24
    plan=recall_build_plan(session.candidates,recall_BASE_CAPACITY)
    recall_used=sum(recall_entry.units for recall_entry in plan.queue)
    assert recall_used>0
    assert recall_used+plan.remaining==recall_BASE_CAPACITY
    assert recall_used==sum(value for _,value in plan.area_usage)
    assert all(recall_entry.units in (0,recall_entry.candidate.request) for recall_entry in plan.queue)


def test_zero_capacity_has_no_phantom_reservations(session):
    recall_result=recall_build_plan(session.candidates,0)
    assert recall_result.remaining==0 and recall_result.summary()['used']==0
    assert 'scheduled' not in recall_result.summary()['states']
    assert recall_result.summary()['total']==len(session.candidates)


def test_rule_order_is_explicit_when_failures_overlap(session):
    # TRAP-19
    recall_force=replace(session.candidates[0],reasons=('HARD_REVIEW','SECOND_REASON'),prediction=0.)
    recall_item=recall_build_plan([recall_force],0,[recall_force.area]).queue[0]
    assert recall_item.state=='manual'
    assert recall_item.resolution==('HARD_REVIEW','SECOND_REASON')


def test_scope_changes_preserve_other_singletons(session):
    area=recall_AREA_NAMES[0]
    recall_narrow=recall_build_plan(session.candidates,recall_BASE_CAPACITY,[area])
    assert 'held' in recall_narrow.summary()['states']
    assert all(recall_entry.candidate.area!=area for recall_entry in recall_narrow.queue if recall_entry.state=='scheduled')


def test_reordering_does_not_reassign_capacity(session):
    recall_standard=recall_build_plan(session.candidates,recall_BASE_CAPACITY)
    recall_reversed_result=recall_build_plan(reversed(session.candidates),recall_BASE_CAPACITY)
    assert recall_standard==recall_reversed_result
    assert recall_affected(recall_standard,recall_reversed_result)==[]


def test_invalid_capacity_or_zone_fails_closed(session):
    for recall_bad in (-1,True,5001,3.5):
        with pytest.raises(ValueError,match='容量'):
            recall_build_plan(session.candidates,recall_bad)
    with pytest.raises(ValueError,match='分区'):
        recall_build_plan(session.candidates,0,['不存在'])


def test_domain_fixture_crosses_hold_rule(session):
    recall_checked=[recall_demand_and_limits(recall_item.readings,10.,(3.,18.)) for recall_item in session.replay.live]
    assert all(request>0 and recall_deadline>0 for request,recall_deadline,_,_,_ in recall_checked)
    assert any(recall_reasons for _,_,_,_,recall_reasons in recall_checked)


def test_capacity_sensitivity_matches_exact_counterfactual(session):
    from callbackbench.callback_slots.service import recall_reserve_sensitivity
    recall_checkpoints=recall_reserve_sensitivity(session.candidates,recall_BASE_CAPACITY,())
    assert recall_checkpoints[0]['capacity']==0 and recall_checkpoints[0]['routed']==[]
    for before,after in zip(recall_checkpoints,recall_checkpoints[1:]):
        assert before['capacity']<after['capacity']
        assert after['used']+after['remaining']==after['capacity']
        assert len(set(after['routed']))==len(after['routed'])
        assert set(after['gained'])==set(after['routed'])-set(before['routed'])
        assert set(after['lost'])==set(before['routed'])-set(after['routed'])


def test_area_impact_accounts_for_reallocation(session):
    from callbackbench.callback_slots.service import recall_availability_impact
    recall_default=recall_build_plan(session.candidates,recall_BASE_CAPACITY)
    for recall_result in recall_availability_impact(session.candidates,recall_BASE_CAPACITY):
        assert recall_result['released_from_area']==dict(recall_default.area_usage)[recall_result['area']]
        after=recall_build_plan(session.candidates,recall_BASE_CAPACITY,[recall_result['area']])
        assert recall_result['released']==recall_default.remaining-after.remaining
        assert recall_result['affected']==len(recall_affected(recall_default,after))
