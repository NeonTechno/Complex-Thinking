"""Complex Cognitive Dynamics (CCD): Experiment G.

Sequential evidence-processing components: structured evidence datasets,
complex-valued recurrent workspaces, symbolic belief/contradiction engines,
counterfactual imagination and belief-revision mechanisms.
"""

from complex_thinking.cognitive.belief import (
    BeliefEngine,
    ContradictionEngine,
    belief_engine_features,
    four_state_rule,
)
from complex_thinking.cognitive.ccd_model import CCDModel, build_ccd_model
from complex_thinking.cognitive.complex_rnn import (
    ComplexBackbone,
    RealBackbone,
    count_backbone_parameters,
    pooled_mlp_backbone,
)
from complex_thinking.cognitive.contradiction import (
    conflict_resolution_accuracy,
    contradiction_detection_metrics,
)
from complex_thinking.cognitive.evidence import (
    CONTRADICTORY,
    EVIDENCE_FEATURE_DIM_FIXED,
    REJECTED,
    STATE_NAMES,
    SUPPORTED,
    UNKNOWN,
    EvidenceBatch,
    get_evidence_dataset,
)
from complex_thinking.cognitive.imagination import ImaginationHead
from complex_thinking.cognitive.revision import revision_metrics

__all__ = [
    "CONTRADICTORY",
    "EVIDENCE_FEATURE_DIM_FIXED",
    "REJECTED",
    "STATE_NAMES",
    "SUPPORTED",
    "UNKNOWN",
    "BeliefEngine",
    "CCDModel",
    "ComplexBackbone",
    "ContradictionEngine",
    "EvidenceBatch",
    "ImaginationHead",
    "RealBackbone",
    "belief_engine_features",
    "build_ccd_model",
    "conflict_resolution_accuracy",
    "contradiction_detection_metrics",
    "count_backbone_parameters",
    "four_state_rule",
    "get_evidence_dataset",
    "pooled_mlp_backbone",
    "revision_metrics",
]
