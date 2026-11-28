from dataclasses import replace
from contextlib import closing
import pytest
from callbackbench.slot_calibration.release import recall_compare_calibrations
from callbackbench.contact_log.service import recall_ReceiptStore


def synthetic_pairs(anchor, area, outcomes):
    return [(value, replace(anchor, area=area, target=float(outcome), censored=False))
            for value, outcome in outcomes]


def test_holdout_labels_never_enter_either_fit(session):
    base=recall_compare_calibrations(session.release_pairs, session.holdout_pairs, True, areas=session.known_areas)
    flipped=[(forecast, replace(row, target=1.-row.target)) for forecast,row in session.holdout_pairs]
    other=recall_compare_calibrations(session.release_pairs, flipped, True, areas=session.known_areas)
    assert base.baseline.public()==other.baseline.public()
    for left,right in zip(base.areas,other.areas,strict=True):
        assert left.area==right.area
        assert left.baseline.public()==right.baseline.public()
        if left.candidate is not None and right.candidate is not None:
            assert left.candidate.public()==right.candidate.public()


def test_small_holdout_cannot_flip_the_version(session):
    anchor=session.audit[0]
    calibration=synthetic_pairs(anchor,'售后组',[(0.3+i*.02, i%2) for i in range(10)])
    holdout=synthetic_pairs(anchor,'售后组',[(0.3, 1), (0.4, 0), (0.5, 1)])
    release=recall_compare_calibrations(calibration, holdout, True, areas=('售后组',))
    entry=release.areas[0]
    assert entry.decision=='SHARED' and entry.reason=='HOLDOUT_TOO_SHORT'
    assert entry.selected==release.baseline


def test_area_without_mature_holdout_keeps_incumbent(session):
    anchor=session.audit[0]
    calibration=synthetic_pairs(anchor,'售后组',[(0.3+i*.02, i%2) for i in range(12)])
    holdout=synthetic_pairs(anchor,'售后组',[(0.4, 1), (0.7, 0)])
    calibration+=synthetic_pairs(anchor,'账务组',[(0.2+i*.03, i%2) for i in range(12)])
    release=recall_compare_calibrations(calibration, holdout, True, areas=('售后组','账务组'))
    by_area={entry.area:entry for entry in release.areas}
    assert by_area['账务组'].decision=='SHARED'
    assert by_area['账务组'].reason=='NO_MATURE_HOLDOUT'
    assert by_area['账务组'].selected==release.baseline
    assert by_area['账务组'].candidate is None
    assert release.mapping('账务组') is release.baseline
    assert release.scope_for('账务组')=='shared'


def test_area_gain_inside_its_own_noise_keeps_incumbent(monkeypatch):
    from callbackbench.slot_calibration import release as module
    from callbackbench.slot_calibration.contracts import recall_Calibration
    from callbackbench.reach_signals.contracts import recall_Signals
    shared=recall_Calibration(0.,1.,.5,40,'AFFINE_VALIDATED',True)
    candidate=recall_Calibration(.1,1.,.5,20,'AFFINE_VALIDATED',True)
    monkeypatch.setattr(module,'recall_calibrate',lambda pairs,classification:candidate)
    anchor=recall_Signals('T-1','售后组',(0.,)*8,(0.,)*4,0.,False)
    outcomes=[(0.5,0.65),(0.5,0.5)]*4
    calibration=[((i+1)/20,replace(anchor,target=float(i%2))) for i in range(10)]
    holdout=[(forecast,replace(anchor,target=target)) for forecast,target in outcomes]
    entry=module.recall_compare_area('售后组',shared,calibration,holdout)
    assert entry.decision=='SHARED' and entry.reason=='HOLDOUT_GAIN_WITHIN_NOISE'
    assert 0<entry.improvement<=entry.standard_error
    assert entry.selected is shared


def test_adopted_area_beats_incumbent_on_both_holdout_facts(session):
    for entry in session.release.areas:
        assert entry.holdout_count>0
        if entry.decision=='ADOPTED':
            assert entry.scope=='area'
            assert entry.candidate_loss<entry.baseline_loss
            assert entry.candidate_covered>=entry.baseline_covered
            assert entry.improvement>entry.standard_error
            assert session.release.mapping(entry.area) is not session.release.baseline
        else:
            assert entry.selected==session.release.baseline
            assert not (entry.candidate_loss is not None and entry.candidate_loss<entry.baseline_loss
                        and entry.candidate_covered>=entry.baseline_covered
                        and entry.improvement>entry.standard_error)


def test_release_validation_matches_area_strata(session):
    public=session.validation.public()
    for stratum in public['strata']:
        entry=next(entry for entry in session.release.areas if entry.area==stratum['area'])
        expected=entry.candidate_loss if entry.scope=='area' else entry.baseline_loss
        assert stratum['loss']==pytest.approx(expected,abs=1e-6)
    assert public['count']==sum(entry.holdout_count for entry in session.release.areas)
    assert public['count']==session.incumbent_validation.public()['count']


def test_release_payload_reconciles(session):
    public=session.release.public()
    assert public['version']==session.release.version
    assert public['policy']=='shared-with-area-override'
    assert set(public['adopted']).isdisjoint(public['shared'])
    assert set(public['adopted'])|set(public['shared'])=={entry.area for entry in session.release.areas}
    for entry in public['areas']:
        assert entry['decision'] in ('ADOPTED','SHARED')
        assert entry['baseline']['parameters']==session.release.baseline.public()


def test_signed_schedule_and_receipt_share_calibration_probabilities(session,tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    document=session.document()
    receipt,created=store.publish('calibration-v2','测试复核员',0,document)
    assert created
    plan={item['reference']:item for item in document['queue']}
    signed={item['reference']:item for item in receipt.payload['queue']}
    assert signed.keys()==plan.keys()
    for reference,item in plan.items():
        assert signed[reference]['prediction']==item['prediction']
        assert signed[reference]['calibration_version']==session.release.version
        assert signed[reference]['calibration_scope']==session.release.scope_for(item['area'])
    assert receipt.payload['calibration']['version']==session.release.version
    assert receipt.payload['calibration']['adopted']==list(session.release.adopted())
    assert session.document()['fingerprint']==document['fingerprint']


def test_adopted_area_uses_area_probability_elsewhere_shared(session):
    adopted=session.release.adopted()
    if not adopted:
        pytest.skip('本批没有换版辖区')
    area=adopted[0]
    for ticket in session.candidates:
        raw=session.model.predict(session.live_signals[ticket.reference].number)
        expected=session.release.mapping(ticket.area).apply(raw)
        assert ticket.prediction==pytest.approx(expected,abs=1e-6)
    shared_ticket=next(ticket for ticket in session.candidates if ticket.area in session.release.shared())
    shared_prediction=session.calibration.apply(session.model.predict(
        session.live_signals[shared_ticket.reference].number))
    assert shared_ticket.prediction==pytest.approx(shared_prediction,abs=1e-6)


def test_interrupted_issue_keeps_previous_version(tmp_path):
    store=recall_ReceiptStore(tmp_path/'book.db')
    first,_=store.publish('first-key','测试复核员',0,{'slots':9})
    with closing(store.connect()) as connection:
        connection.execute("CREATE TRIGGER fail_insert BEFORE INSERT ON runbook "
                           "BEGIN SELECT RAISE(ABORT,'disk full'); END")
    with pytest.raises(Exception):
        store.publish('second-key','测试复核员',1,{'slots':10})
    assert store.latest()==first
    assert len(store.timeline())==1
    with closing(store.connect()) as connection:
        connection.execute('DROP TRIGGER fail_insert')
    second,created=store.publish('second-key','测试复核员',1,{'slots':10})
    assert created and second.revision==2 and second.supersedes==first.fingerprint
