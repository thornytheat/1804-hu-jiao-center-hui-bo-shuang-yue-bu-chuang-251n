import math
from callbackbench.team_mix.service import recall_fit_breaks,recall_hist_counts,recall_psi,recall_watch,recall_largest_contributors
from callbackbench.reach_signals.service import recall_signal_row


def test_constant_baseline_keeps_off_center_buckets():
    reference=[12.]*20
    cuts=recall_fit_breaks(reference)
    assert len(cuts)==2
    assert recall_hist_counts(reference,cuts).tolist()==[0,20,0]
    assert recall_hist_counts([11.,12.,15.],cuts).tolist()==[1,1,1]


def test_psi_empty_live_is_defined():
    assert recall_psi([0,15,5],[0,0,0])==0
    assert recall_psi([0,15,5],[0,15,5])==0


def test_psi_compares_known_distribution():
    expected=(8.5/10-1.5/10)*math.log(8.5/1.5)+(1.5/10-8.5/10)*math.log(1.5/8.5)
    assert math.isclose(recall_psi([1,8],[8,1]),expected)


def test_area_totals_are_reconciled(session):
    report=session.shift.public()
    assert sum(row['current'] for row in report['areas'])==report['live_count']
    assert sum(row['outside'] for row in report['areas'])==report['outside']
    assert all(sum(recall_entry['current_buckets'])==report['live_count'] for recall_entry in report['features'])


def test_missing_live_batch_does_not_raise_alarm(session):
    reference=[recall_signal_row(row) for row in session.replay.fit.booked]
    recall_empty=recall_watch(reference,(),session.geometry)
    assert recall_empty.level=='EMPTY' and recall_empty.reviewed==0
    assert all(value.divergence==0 for value in recall_empty.features)


def test_report_preserves_training_fences(session):
    reference=[recall_signal_row(row) for row in session.replay.fit.booked]
    recall_empty=recall_watch(reference,(),session.geometry)
    recall_full=recall_largest_contributors(session.shift,take=8)
    recall_limits={recall_entry.column:recall_entry.cuts for recall_entry in recall_empty.features}
    assert all(tuple(recall_entry['cuts'])==recall_limits[recall_entry['feature']] for recall_entry in recall_full)


def test_area_drill_down_preserves_only_same_work_area(session):
    from callbackbench.team_mix.service import recall_conditional_population
    reference=session.training
    live=tuple(session.live_signals.values())
    report=recall_conditional_population(session.shift,reference,live)
    assert sum(row['source'] for row in report)==len(reference)
    assert sum(row['present'] for row in report)==len(live)
    for recall_subset in report:
        assert len(recall_subset['variables'])==8
        for recall_variable in recall_subset['variables']:
            assert recall_variable['excess']==recall_variable['conditional_psi']-recall_variable['global_psi']


def test_composition_variation_has_exact_limit(session):
    from callbackbench.team_mix.service import recall_isolate_mix
    recall_full=session.training
    recall_left=recall_full[0].area
    recall_first=[recall_part for recall_part in recall_full if recall_part.area==recall_left]
    recall_rest=[recall_part for recall_part in recall_full if recall_part.area!=recall_left]
    assert recall_isolate_mix(recall_first,recall_rest)['balance']>0.999
    assert recall_isolate_mix(recall_first,recall_first)['balance']==0.
    assert recall_isolate_mix(recall_first,[])['focus'] is None


def test_reason_counters_match_ood_gate(session):
    from callbackbench.team_mix.service import recall_paired_historical_reasons
    live=tuple(session.live_signals.values())
    values=recall_paired_historical_reasons(live,session.geometry,session.training)
    expected=session.shift.abnormal
    assert values['items']==len(live) and values['review']==expected
    assert values['furthest']>1
    assert sum(values['reasons'].values())>=expected
