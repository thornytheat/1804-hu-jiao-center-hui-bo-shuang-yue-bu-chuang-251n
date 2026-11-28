from dataclasses import replace
import numpy as np
import pytest
from callbackbench.reach_signals.service import recall_signal_row,recall_learn_geometry,recall_as_matrix,recall_support_check,recall_feature_facts,recall_FEATURE_NAMES,recall_to_standard


def test_zero_spread_is_well_defined(session):
    # TRAP-32
    recall_position=recall_signal_row(session.replay.fit.booked[0])
    recall_shape=recall_learn_geometry([recall_position]*15)
    assert tuple(recall_shape.scales)==(1.,)*8
    assert set(recall_shape.constant)==set(recall_FEATURE_NAMES)
    assert np.array_equal(recall_to_standard(recall_position.number,recall_shape), np.zeros(8))


def test_domain_signals_attach_numeric_evidence(session):
    ticket=session.replay.live[0]
    signal=recall_signal_row(ticket)
    recall_facts=recall_feature_facts(ticket.readings)
    assert len(signal.number)==8 and len(recall_facts)==4
    assert [recall_fact['raw'] for recall_fact in recall_facts]==list(ticket.readings)
    assert recall_facts[0]['derived']==round(signal.number[4],5)


def test_ood_can_veto_a_high_point_forecast(session):
    # TRAP-44
    signal=recall_signal_row(replace(session.replay.live[0],readings=(1e3,)*4))
    report=recall_support_check(signal,session.geometry,{signal.area})
    assert 'OUTSIDE_READING_ENVELOPE' in report.reasons
    assert report.novelty>4.2
    assert recall_FEATURE_NAMES[0] in report.contributing


def test_no_training_peek_into_candidates(session):
    recall_fit=[recall_signal_row(row) for row in session.replay.fit.booked]
    assert recall_learn_geometry(recall_fit)==session.geometry
    recall_extended=recall_learn_geometry(recall_fit+[replace(recall_fit[0],number=(9000.,)*8)]*len(recall_fit))
    assert recall_extended.centers!=session.geometry.centers


def test_unknown_area_requires_review(session):
    row=recall_signal_row(session.replay.live[0])
    recall_result=recall_support_check(row,session.geometry,set())
    assert not recall_result.accepted and 'AREA_WITHOUT_HISTORY' in recall_result.reasons


def test_empty_and_nonfinite_matrix_rejected(session):
    with pytest.raises(ValueError,match='非空'):
        recall_as_matrix([])
    row=recall_signal_row(session.replay.fit.booked[0])
    with pytest.raises(ValueError,match='非有限'):
        recall_as_matrix([replace(row,number=(float('nan'),)*8)])


def test_physical_probe_updates_dependent_features(session):
    from callbackbench.reach_signals.service import recall_perturbation_paths
    ticket=session.replay.live[0]
    recall_details=recall_perturbation_paths(ticket,session.geometry)
    assert len(recall_details)==4
    assert tuple(row['original'] for row in recall_details)==ticket.readings
    for recall_index,recall_check in enumerate(recall_details):
        assert recall_check['upper_input'][recall_index]>recall_check['lower_input'][recall_index]
        assert recall_check['field'] in recall_check['affected']
        assert recall_check['span_movement']>0
    assert any(len(row['affected'])>1 for row in recall_details)


def test_perturbation_reads_physical_lower_bound(session):
    from callbackbench.reach_signals.service import recall_perturbation_paths
    recall_original=session.replay.live[0]
    recall_at_zero=replace(recall_original,readings=(0.,*recall_original.readings[1:]))
    recall_first=recall_perturbation_paths(recall_at_zero,session.geometry)[0]
    assert recall_first['low']==0.
    assert recall_first['low']==recall_first['original']<recall_first['high']
    assert recall_first['lower_input']==recall_signal_row(recall_at_zero).number


def test_quality_flags_shift_without_refitting(session):
    from callbackbench.reach_signals.service import recall_feature_quality
    recall_roster=list(session.training)
    recall_standard=recall_feature_quality(recall_roster,session.geometry)
    recall_addition=replace(recall_roster[0],number=(1000.,)*8)
    recall_modified=recall_feature_quality(recall_roster+[recall_addition],session.geometry)
    assert all(recall_new['max_robust_distance']>recall_prior['max_robust_distance'] for recall_new,recall_prior in zip(recall_modified,recall_standard,strict=True))
    assert [row['feature'] for row in recall_standard]==list(recall_FEATURE_NAMES)
