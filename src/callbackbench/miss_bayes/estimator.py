import numpy as np


def train(x,y,censored):
    expected = x.mean(axis=0)
    recall_pooled = np.maximum(x.var(axis=0),.006)
    recall_offsets = []
    recall_confidence = []
    recall_priors = []
    for recall_label in (0.,1.):
        recall_group = x[y==recall_label]
        n = len(recall_group)
        recall_anchors = (recall_group.sum(axis=0)+expected*3)/(n+3)
        recall_variance = (((recall_group-recall_anchors)**2).sum(axis=0)+recall_pooled*5)/(n+5)
        recall_offsets.append(recall_anchors)
        recall_confidence.append(np.maximum(recall_variance,.006))
        recall_priors.append((n+1)/(len(x)+2))
    def predict(matrix):
        recall_logp = []
        for recall_center, recall_variance, recall_prior in zip(recall_offsets, recall_confidence, recall_priors, strict=True):
            recall_logp.append(np.log(recall_prior)-.5*((matrix-recall_center)**2/recall_variance+np.log(recall_variance)).sum(axis=1)*.62)
        return np.exp(recall_logp[1]-np.logaddexp(recall_logp[0],recall_logp[1]))
    return predict, {'priors':recall_priors,'shrunken_centers':np.asarray(recall_offsets).tolist()}
