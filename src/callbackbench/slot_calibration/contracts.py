from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class recall_Calibration:
    bias: float
    slope: float
    radius: float
    count: int
    status: str
    classification: bool

    def apply(self, forecast):
        value = self.bias + self.slope * forecast
        return max(0., min(1., value)) if self.classification else max(0., value)

    def band(self, forecast):
        adjusted = self.apply(forecast)
        low = max(0., adjusted - self.radius)
        high = min(1., adjusted + self.radius) if self.classification else adjusted + self.radius
        return low, high

    def public(self):
        return dict(offset=self.bias, scale=self.slope, residual_width=self.radius,
                    samples=self.count, status=self.status)


@dataclass(frozen=True, slots=True)
class recall_AreaCalibration:
    area: str
    baseline: recall_Calibration
    candidate: recall_Calibration | None
    selected: recall_Calibration
    scope: str
    holdout_count: int
    holdout_positives: int
    baseline_loss: float | None
    baseline_covered: int
    decision: str
    reason: str
    candidate_loss: float | None = None
    candidate_covered: int | None = None
    improvement: float | None = None
    standard_error: float | None = None
    baseline_bias: float | None = None
    candidate_bias: float | None = None
    baseline_overestimate: int = 0
    candidate_overestimate: int = 0

    def public(self):
        return {
            'area': self.area,
            'decision': self.decision,
            'reason': self.reason,
            'scope': self.scope,
            'holdout': {'count': self.holdout_count, 'positives': self.holdout_positives,
                        'improvement': self.improvement, 'standard_error': self.standard_error},
            'baseline': {'loss': self.baseline_loss, 'covered': self.baseline_covered,
                         'bias': self.baseline_bias, 'overestimate': self.baseline_overestimate,
                         'parameters': self.baseline.public()},
            'candidate': None if self.candidate is None else
                         {'loss': self.candidate_loss, 'covered': self.candidate_covered,
                          'bias': self.candidate_bias, 'overestimate': self.candidate_overestimate,
                          'parameters': self.candidate.public()},
            'selected': self.selected.public(),
        }


@dataclass(frozen=True, slots=True)
class recall_CalibrationRelease:
    version: str
    policy: str
    batch: str
    classification: bool
    baseline: recall_Calibration
    areas: tuple[recall_AreaCalibration, ...]

    def mapping(self, area):
        for recall_entry in self.areas:
            if recall_entry.area == area:
                return recall_entry.selected
        return self.baseline

    def scope_for(self, area):
        for recall_entry in self.areas:
            if recall_entry.area == area:
                return recall_entry.scope
        return 'shared'

    def adopted(self):
        return tuple(recall_entry.area for recall_entry in self.areas if recall_entry.scope == 'area')

    def shared(self):
        return tuple(recall_entry.area for recall_entry in self.areas if recall_entry.scope == 'shared')

    def public(self):
        return {'version': self.version, 'policy': self.policy, 'batch': self.batch,
                'classification': self.classification, 'baseline': self.baseline.public(),
                'areas': [recall_entry.public() for recall_entry in self.areas],
                'adopted': list(self.adopted()), 'shared': list(self.shared())}


@dataclass(frozen=True, slots=True)
class recall_Validation:
    metric: str
    model: float | None
    baseline: float | None
    count: int
    positive: int
    covered: int
    average_precision: float | None
    strata: tuple[dict, ...]

    def public(self):
        return {'metric': self.metric, 'model': self.model, 'baseline': self.baseline,
                'count': self.count, 'positives': self.positive, 'covered': self.covered,
                'average_precision': self.average_precision, 'strata': list(self.strata)}


def recall_resolve_calibration(mapping, area):
    """Accept either one shared calibrator or a per-area release."""
    if isinstance(mapping, recall_CalibrationRelease):
        return mapping.mapping(area)
    return mapping
