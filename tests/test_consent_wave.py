from dataclasses import replace
from datetime import timedelta
from callbackbench.consent_wave.service import recall_for_decision, recall_revision_chain,recall_embargo_audit
from callbackbench.consent_wave.timeline import recall_visible_versions


def test_future_correction_cannot_reach_training(session):
    # TRAP-42
    recall_original=session.replay.fit.booked[0]
    recall_future=replace(recall_original,revision=99,received=session.clock.scored+timedelta(days=1),outcome=999.)
    recall_second=recall_for_decision(session.source.rows+(recall_future,),session.clock)
    assert recall_second.fit.booked==session.replay.fit.booked
    assert recall_second.calibration.booked==session.replay.calibration.booked
    assert recall_second.audit.booked==session.replay.audit.booked


def test_windows_never_share_an_identity(session):
    recall_groups=[session.replay.fit.row_keys(),session.replay.calibration.row_keys(),session.replay.audit.row_keys()]
    assert all(recall_groups[i].isdisjoint(recall_groups[j]) for i in range(len(recall_groups)) for j in range(i+1,len(recall_groups)))
    assert sum(map(len,recall_groups))==recall_embargo_audit(session.replay)['eligible']


def test_late_delivery_retained_in_report(session):
    recall_delays=[recall_reason for window in (session.replay.fit,session.replay.calibration,session.replay.audit) for _,recall_reason in window.excluded]
    assert 'LATE_DELIVERY' in recall_delays
    assert 'EMBARGO' in recall_delays
    assert 'LABEL_NOT_MATURE' in recall_delays


def test_revision_chain_marks_future_unavailable(session):
    recall_original=next(row for row in session.replay.live if row.revision>1)
    recall_history=recall_revision_chain(session.source.rows,recall_original.reference,session.clock.scored)
    assert [row['state'] for row in recall_history]==['已替代','使用中','未到达']
    assert recall_history[1]['revision']==recall_original.revision


def test_order_of_delivery_does_not_change_replay(session):
    recall_reversed_replay=recall_for_decision(reversed(session.source.rows),session.clock)
    assert recall_reversed_replay.fit.booked==session.replay.fit.booked
    assert recall_reversed_replay.live==session.replay.live


def test_event_and_receipt_must_both_be_visible(session):
    # TRAP-23
    recall_record=session.replay.live[0]
    recall_later=replace(recall_record,received=session.clock.scored+timedelta(minutes=1))
    assert not recall_visible_versions([recall_later],session.clock.scored)
    assert recall_visible_versions([recall_record],session.clock.scored)==(recall_record,)


def test_clock_reconciles_every_stored_revision(session):
    from callbackbench.consent_wave.service import recall_clock_diagnostics
    recall_total=recall_clock_diagnostics(session.source.rows,session.replay,session.clock)
    assert recall_total['total']==len(session.source.rows)
    assert recall_total['by_status']['FUTURE']>=1
    assert recall_total['by_status']['SUPERSEDED']>=1
    assert recall_total['queued']==len(session.replay.live)
    assert recall_total['changes'][0]['excluded_revision']==3


def test_comparison_replays_selected_document(session):
    from callbackbench.consent_wave.service import recall_cutoff_comparison
    ticket=next(recall_item for recall_item in session.replay.live if recall_item.revision==2)
    recall_result=recall_cutoff_comparison(session.source.rows,ticket.reference,session.clock.fit_end,session.clock.scored)
    assert recall_result['before'] is None
    assert recall_result['after']['revision']==2
    assert recall_result['changed']
    recall_same=recall_cutoff_comparison(session.source.rows,ticket.reference,session.clock.scored,session.clock.scored)
    assert recall_same['before']==recall_same['after']
    assert not recall_same['changed']


def test_overlapping_identity_removed_even_when_event_is_revised(session):
    from callbackbench.consent_wave.contracts import recall_Window
    from callbackbench.consent_wave.timeline import recall_drop_overlaps
    recall_record=session.replay.calibration.booked[0]
    window=recall_Window('later',(session.clock.fit_end,session.clock.calibration_end),(recall_record,),())
    after=recall_drop_overlaps(window,{recall_record.reference})
    assert after.count()==0
    assert after.excluded==((recall_record.reference,'ALREADY_SEEN'),)
