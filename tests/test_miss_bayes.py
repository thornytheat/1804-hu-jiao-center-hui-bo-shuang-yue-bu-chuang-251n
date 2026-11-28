from dataclasses import replace
import numpy as np
import pytest
from callbackbench.miss_bayes.service import recall_fit,recall_paired,recall_local_sensitivity
from callbackbench.miss_bayes.diagnosis import recall_stable_slice,recall_error_band
from callbackbench.reach_signals.service import recall_signal_row


def test_batch_and_singleton_agree(session):
    # TRAP-53
    recall_result=recall_stable_slice(session.model,list(session.live_signals.values())[::2])
    assert recall_result['passed'] and recall_result['samples']>=10


def test_shape_validation_rejects_ragged_projection(session):
    with pytest.raises(ValueError,match='列数'):
        session.model.batch(np.ones((7,4)))
    with pytest.raises(ValueError,match='非有限'):
        session.model.batch(np.full((7,8), np.inf))
    assert session.model.batch(np.empty((0,8))).shape==(0,)


def test_model_parameter_signature_has_no_holdout(session):
    recall_matured=tuple(recall_signal_row(row) for row in session.replay.fit.booked)
    assert recall_fit(recall_matured).describe()==session.model.describe()
    recall_modified=replace(recall_matured[0],target=1.-recall_matured[0].target if session.model.classification else recall_matured[0].target+4)
    assert recall_fit((recall_modified,)+recall_matured[1:]).parameters['fit_sha256']!=session.model.parameters['fit_sha256']


def test_duplicate_fit_cannot_silently_change_weight(session):
    row=recall_signal_row(session.replay.fit.booked[0])
    with pytest.raises(ValueError,match='重复'):
        recall_fit([row]*13)


def test_sensitivity_matches_independent_probe(session):
    ticket=next(iter(session.live_signals.values()))
    recall_base=session.model.predict(ticket.number)
    recall_facts=recall_local_sensitivity(session.model,ticket)
    recall_revised=list(ticket.number)
    recall_revised[0]+=.04
    assert recall_facts[0]['difference']==pytest.approx(session.model.predict(recall_revised)-recall_base,abs=1e-8)
    assert len(recall_facts)==8


def test_training_error_summary_matches_paired_projection(session):
    rows=tuple(recall_signal_row(row) for row in session.replay.fit.booked)
    recall_actual=recall_error_band(session.model,rows)
    recall_comparison=[abs(recall_estimate-row.target) for recall_estimate,row in recall_paired(session.model,rows) if not row.censored]
    assert recall_actual['count']==len(recall_comparison)
    assert recall_actual['maximum']==max(recall_comparison)


def test_grouped_effects_match_raw_training(session):
    from callbackbench.miss_bayes.service import recall_grouped_fit_effects
    recall_groups=recall_grouped_fit_effects(session.model,session.training)
    expected=sum(not recall_record.censored for recall_record in session.training)
    assert sum(recall_group['votes'] for recall_group in recall_groups)==expected
    for recall_group in recall_groups:
        assert recall_group['prediction_min']<=recall_group['prediction_max']
        assert recall_group['underestimate_count']+recall_group['overestimate_count']<=recall_group['votes']


def test_physical_bounds_equal_direct_scoring(session):
    from callbackbench.miss_bayes.service import recall_measurement_uncertainty
    from callbackbench.reach_signals.service import recall_perturbation_paths
    recall_paths=recall_perturbation_paths(session.replay.live[0],session.geometry)
    recall_reported=recall_measurement_uncertainty(session.model,recall_paths)
    for recall_item,expected in zip(recall_reported,recall_paths,strict=True):
        recall_estimate=session.model.predict(expected['upper_input'])
        assert recall_item['forecast_at_high']==pytest.approx(recall_estimate,abs=1e-8)
        assert recall_item['forecast_at_high']-recall_item['forecast_at_low']==recall_item['marginal_difference']
    assert not recall_measurement_uncertainty(session.model,[])


def test_attribution_shares_reconcile(session):
    from callbackbench.miss_bayes.service import recall_attribution_breakdown
    row=next(iter(session.live_signals.values()))
    recall_facts=recall_attribution_breakdown(session.model,row)
    recall_magnitudes=[abs(recall_item['difference']) for recall_item in recall_facts]
    assert recall_magnitudes==sorted(recall_magnitudes,reverse=True)
    expected=1 if any(recall_magnitudes) else 0
    assert sum(row['share'] for row in recall_facts)==pytest.approx(expected)
