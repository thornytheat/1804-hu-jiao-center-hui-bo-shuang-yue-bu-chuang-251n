from dataclasses import replace
import numpy as np
import pytest
from callbackbench.slot_calibration.service import recall_calibrate,recall_evaluate,recall_average_precision,recall_benchmark,recall_residual_radius
from callbackbench.slot_calibration.calibration import recall_stable_probability


def test_empty_calibration_signals_manual_review(session):
    recall_rule=recall_calibrate([],session.model.classification)
    assert recall_rule.status=='NO_LABELS' and recall_rule.count==0
    recall_result=recall_evaluate([],recall_rule,0.,session.model.classification)
    assert recall_result.model is None and recall_result.baseline is None and recall_result.count==0


def test_class_prior_never_explodes():
    # TRAP-43
    assert recall_average_precision([(.9,0),(.2,0)]) is None
    assert recall_average_precision([(.9,1),(.2,0)])==1.
    assert recall_average_precision([(.9,1),(.9,0)])==.5


def test_probability_extremes_against_reference():
    values=recall_stable_probability([-500.,0.,500.])
    assert np.isfinite(values).all()
    assert values[0]==pytest.approx(7.124576406741286e-218,rel=1e-12,abs=0.)
    assert values[1:].tolist()==[.5,1.]


def test_quantile_rank_preserves_ties():
    assert recall_residual_radius([3,1,7,2,2])==7.
    assert recall_residual_radius([.5])==.5
    assert recall_residual_radius([])==0.


def test_benchmark_uses_median_or_probability():
    assert recall_benchmark([1,1,100],False)==1
    assert recall_benchmark([0,1,1],True)==pytest.approx(2/3)
    with pytest.raises(ValueError,match='成熟'):
        recall_benchmark([],False)


def test_audit_compares_same_eligible_people(session):
    row=session.validation.public()
    assert row['count']>25
    assert row['model']>=0 and row['baseline']>0
    assert sum(recall_group['n'] for recall_group in row['strata'])==row['count']
    assert sum(recall_group['covered'] for recall_group in row['strata'])==row['covered']


def test_censoring_excludes_truth_from_audit(session):
    recall_anchor=next(iter(session.live_signals.values()))
    recall_pair=[(.9,replace(recall_anchor,target=1.,censored=True))]
    assert recall_evaluate(recall_pair,session.calibration,.5,session.model.classification).count==0


def test_residual_bias_respects_cutoff_and_censor(session):
    from callbackbench.slot_calibration.service import recall_audit_residuals
    recall_anchor=next(iter(session.live_signals.values()))
    recall_known=replace(recall_anchor,target=.8,censored=False)
    pairs=[(.5,recall_known),(.9,replace(recall_known,censored=True))]
    report=recall_audit_residuals(pairs,session.calibration)
    assert report['bias']==session.calibration.apply(.5)-.8
    assert report['bands'][0]['observed']==1
    assert report['coverage'] in (0.,1.)


def test_reliability_bins_preserve_octet_counts(session):
    from callbackbench.slot_calibration.service import recall_reliability_points
    recall_anchor=next(iter(session.live_signals.values()))
    recall_given=[(p,replace(recall_anchor,target=float(i%2))) for i,p in enumerate([0.,.08,.19,.2,.5,.73,.95,1.])]
    recall_output=recall_reliability_points(recall_given,session.calibration)
    if session.model.classification:
        assert sum(x['n'] for x in recall_output)==len(recall_given)
        assert recall_output[-1]['bounds']==[.8,1.]
        assert all(recall_item['predicted'] is None for recall_item in recall_output if recall_item['n']==0)
    else:
        assert recall_output==[]


def test_threshold_grid_scores_instead_of_guessing(session):
    from callbackbench.slot_calibration.service import recall_choose_operating_threshold
    recall_anchor=next(iter(session.live_signals.values()))
    recall_measured=[(.1,replace(recall_anchor,target=0.)),(.7,replace(recall_anchor,target=1.))]
    with pytest.raises(ValueError,match='正'):
        recall_choose_operating_threshold(recall_measured,session.calibration,missed_cost=0)
    recall_result=recall_choose_operating_threshold(recall_measured,session.calibration)
    if session.model.classification:
        recall_best=recall_result['minimum']
        assert recall_best['dispatch_loss']==min(recall_item['dispatch_loss'] for recall_item in recall_result['grid'])
    else:
        assert recall_result is None
