from dataclasses import dataclass, replace

@dataclass(frozen=True, slots=True)
class recall_Candidate:
    reference: str
    area: str
    prediction: float
    band: tuple[float,float]
    request: int
    priority: float
    reasons: tuple[str,...]
    cutoff: float
    signals: tuple[dict,...]
    deadline: int
    source_revision: int
    calibration_version: str = ''
    calibration_scope: str = 'shared'

    def public(self):
        return {'reference': self.reference, 'area': self.area, 'prediction': self.prediction,
                'band': self.band, 'request': self.request, 'priority': self.priority, 'reasons': self.reasons,
                'cutoff': self.cutoff, 'signals': self.signals, 'deadline': self.deadline,
                'source_revision': self.source_revision,
                'calibration_version': self.calibration_version, 'calibration_scope': self.calibration_scope}

@dataclass(frozen=True, slots=True)
class recall_Placement:
    candidate: recall_Candidate
    state: str
    units: int
    position: int | None
    resolution: tuple[str,...]

    def public(self):
        return {**self.candidate.public(), 'state': self.state, 'units': self.units,
                'position': self.position, 'resolution': self.resolution}

@dataclass(frozen=True, slots=True)
class recall_Plan:
    budget: int
    remaining: int
    queue: tuple[recall_Placement,...]
    area_usage: tuple[tuple[str,int],...]

    def summary(self):
        recall_totals = {}
        for recall_item in self.queue:
            recall_totals[recall_item.state] = recall_totals.get(recall_item.state, 0) + 1
        return {'capacity': self.budget, 'used': self.budget-self.remaining, 'remaining': self.remaining,
                'states': recall_totals, 'by_area': dict(self.area_usage), 'total': len(self.queue)}
