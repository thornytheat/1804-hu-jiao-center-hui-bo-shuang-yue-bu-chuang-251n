import csv
from io import StringIO
from fastapi.testclient import TestClient
from callbackbench.api import app
from callbackbench.profile import recall_BASE_CAPACITY


def test_api_runs_full_business_document(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    recall_client=TestClient(app)
    assert recall_client.get('/health').json()['status']=='ok'
    before=recall_client.get('/api/plan').json()['report']
    assert before['summary']['used']>0
    assert before['evidence']['validation']['count']>25
    recall_response=recall_client.post('/api/preview',json={'capacity':0})
    assert recall_response.status_code==200
    after=recall_response.json()['report']
    assert after['summary']['used']==0
    assert recall_response.json()['comparison']['changed']
    recall_first=before['queue'][0]['reference']
    assert recall_client.get('/api/records/'+recall_first).json()['reference']==recall_first
    assert recall_client.get('/api/records/not-found').status_code==404
    recall_rejected=recall_client.get('/api/rejections').json()['rows']
    assert len(recall_rejected)==before['evidence']['source']['rejected']
    recall_csv_result=recall_client.get('/api/export?capacity=0')
    rows=list(csv.DictReader(StringIO(recall_csv_result.content.decode('utf-8-sig'))))
    assert len(rows)==after['summary']['total'] and sum(int(row['units']) for row in rows)==0
    payload={'capacity':0,'unavailable':[],'fingerprint':after['fingerprint'],'operator':'验收复核员',
             'key':'check-end-to-end','expected_revision':0}
    recall_issue=recall_client.post('/api/issue',json=payload)
    assert recall_issue.status_code==201 and recall_issue.json()['revision']==1
    assert recall_client.post('/api/issue',json=payload).status_code==200
    assert recall_client.post('/api/issue',json={**payload,'capacity':recall_BASE_CAPACITY}).status_code==409
    assert recall_client.get('/api/issued/1').json()==recall_issue.json()


def test_diagnostics_and_records_cite_same_training_window(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    recall_client=TestClient(app)
    reference=recall_client.get('/api/plan').json()['report']['queue'][0]['reference']
    recall_detail=recall_client.get('/api/records/'+reference).json()
    assert {row['field'] for row in recall_detail['measurement_bounds']}=={row['field'] for row in recall_detail['signals']}
    recall_horizon=recall_client.get('/api/diagnostics').json()
    assert sum(row['observed'] for row in recall_horizon['residuals']['bands'])>25
    assert len(recall_horizon['area_impact'])==3
    assert recall_horizon['capacity_sensitivity'][0]['capacity']==0
    assert recall_horizon['timeline']['queued']==recall_horizon['outlier_reasons']['items']
