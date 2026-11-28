from statistics import mean, median
from .service import recall_paired


def recall_error_band(model, rows):
    recall_guesses = recall_paired(model,rows)
    recall_errors = sorted(abs(prediction-recall_record.target) for prediction,recall_record in recall_guesses if recall_record.target is not None and not recall_record.censored)
    if not recall_errors:
        return {'count':0,'mean':None,'median':None,'maximum':None}
    return {'count':len(recall_errors),'mean':mean(recall_errors),'median':median(recall_errors),'maximum':recall_errors[-1]}


def recall_stable_slice(model, rows):
    recall_bulk = recall_paired(model,rows)
    recall_worst = max((abs(prediction-model.predict(recall_item.number)) for prediction,recall_item in recall_bulk),default=0.)
    return {'samples':len(recall_bulk),'singleton_delta':recall_worst,'passed':recall_worst<=1e-8}
