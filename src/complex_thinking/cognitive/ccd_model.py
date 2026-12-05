"""Complex Cognitive Dynamics (CCD) model and the Experiment G model registry.

The CCD model combines a recurrent backbone (real or complex) with symbolic
belief/contradiction engines, an imagination head and a revision-gated
readout. The symbolic engines consume the same raw evidence features that all
baselines receive; they add an architectural prior, not extra information.
Every use of this prior is reported explicitly in the results.
"""

from dataclasses import dataclass, field

import torch
from torch import nn

from complex_thinking.cognitive.belief import (
    BELIEF_FEATURE_DIM,
    BeliefEngine,
    belief_engine_features,
)
from complex_thinking.cognitive.complex_rnn import (
    AttentionBackbone,
    ComplexBackbone,
    RealBackbone,
    RealGRUBackbone,
    pooled_mlp_backbone,
)
from complex_thinking.cognitive.evidence import CONTRADICTORY
from complex_thinking.cognitive.imagination import ImaginationHead
from complex_thinking.models import count_parameters

N_STATES = 4


@dataclass
class CCDConfig:
    backbone: str = "complex"  # complex | real | none | attention_real | attention_phase
    hidden: int = 32
    complex_readout: str = "polar_cossin"
    complex_activation: str = "modrelu"
    input_phase: str = "keep"
    use_belief_features: bool = False
    use_contradiction_features: bool = False
    use_imagination: bool = False
    use_revision_gating: bool = False
    belief_decay: float = 0.85
    belief_threshold: float = 1.0
    shuffle_provenance: bool = False
    n_sources: int = 4
    n_explanations: int = 1
    match_to_params: int | None = None
    extra: dict = field(default_factory=dict)


def _symbolic_state_logits(belief: dict, temperature: float = 0.5) -> torch.Tensor:
    """One-hot four-state rule converted to soft logits for gating."""
    state = belief["state"]
    one_hot = torch.nn.functional.one_hot(state, N_STATES).float()
    return (one_hot - 0.25) / temperature


class CCDModel(nn.Module):
    """Integrated belief / contradiction / imagination / revision system."""

    def __init__(self, config: CCDConfig, in_features: int, seq_len: int) -> None:
        super().__init__()
        self.config = config
        self.seq_len = seq_len
        self.belief_engine = BeliefEngine(decay=config.belief_decay, threshold=config.belief_threshold)

        backbone_kwargs = {}
        backbone_type = config.backbone
        if backbone_type == "complex":
            if config.match_to_params is not None:
                raise ValueError("Parameter matching is only defined for real backbones.")
            backbone = ComplexBackbone(
                in_features, config.hidden, config.complex_readout,
                config.complex_activation, config.input_phase,
            )
        elif backbone_type == "real":
            hidden = config.hidden
            if config.match_to_params is not None:
                probe_config = CCDConfig(
                    backbone="complex",
                    complex_readout="cartesian",
                    use_belief_features=config.use_belief_features,
                    use_contradiction_features=config.use_contradiction_features,
                    use_imagination=config.use_imagination,
                    use_revision_gating=config.use_revision_gating,
                    n_sources=config.n_sources,
                    n_explanations=config.n_explanations,
                )
                probe = CCDModel(probe_config, in_features, seq_len)
                target = count_parameters(probe)
                best, best_gap = 8, float("inf")
                for candidate in range(4, 129):
                    trial_config = CCDConfig(
                        backbone="real",
                        hidden=candidate,
                        use_belief_features=config.use_belief_features,
                        use_contradiction_features=config.use_contradiction_features,
                        use_imagination=config.use_imagination,
                        use_revision_gating=config.use_revision_gating,
                        n_sources=config.n_sources,
                        n_explanations=config.n_explanations,
                    )
                    trial = CCDModel(trial_config, in_features, seq_len)
                    gap = abs(count_parameters(trial) - target)
                    if gap < best_gap:
                        best_gap, best = gap, candidate
                hidden = best
            backbone = RealBackbone(in_features, hidden)
            backbone_kwargs["hidden_used"] = hidden
        elif backbone_type == "gru":
            hidden = config.hidden
            if config.match_to_params is not None:
                probe_config = CCDConfig(
                    backbone="complex",
                    complex_readout="cartesian",
                    use_belief_features=config.use_belief_features,
                    use_contradiction_features=config.use_contradiction_features,
                    use_imagination=config.use_imagination,
                    use_revision_gating=config.use_revision_gating,
                    n_sources=config.n_sources,
                    n_explanations=config.n_explanations,
                )
                probe = CCDModel(probe_config, in_features, seq_len)
                target = count_parameters(probe)
                best, best_gap = 8, float("inf")
                for candidate in range(4, 129):
                    trial_config = CCDConfig(
                        backbone="gru",
                        hidden=candidate,
                        use_belief_features=config.use_belief_features,
                        use_contradiction_features=config.use_contradiction_features,
                        use_imagination=config.use_imagination,
                        use_revision_gating=config.use_revision_gating,
                        n_sources=config.n_sources,
                        n_explanations=config.n_explanations,
                    )
                    trial = CCDModel(trial_config, in_features, seq_len)
                    gap = abs(count_parameters(trial) - target)
                    if gap < best_gap:
                        best_gap, best = gap, candidate
                hidden = best
            backbone = RealGRUBackbone(in_features, hidden)
            backbone_kwargs["hidden_used"] = hidden
        elif backbone_type == "none":
            backbone = pooled_mlp_backbone(in_features, config.hidden, seq_len)
        elif backbone_type in ("attention_real", "attention_phase"):
            mode = "real" if backbone_type == "attention_real" else "phase"
            backbone = AttentionBackbone(in_features, config.hidden, mode=mode)
        else:
            raise ValueError(f"Unknown backbone: {backbone_type}")
        self.backbone = backbone
        self.backbone_hidden = getattr(backbone, "hidden", config.hidden)
        self.backbone_options = backbone_kwargs

        symbolic_dim = 0
        if config.use_belief_features:
            symbolic_dim += BELIEF_FEATURE_DIM
        if config.use_contradiction_features:
            symbolic_dim += 3
        self.symbolic_dim = symbolic_dim

        head_dim = backbone.output_dim + symbolic_dim
        self.state_head = nn.Linear(head_dim, N_STATES)
        self.step_state_head = nn.Linear(head_dim, N_STATES)
        self.use_imagination = config.use_imagination and config.n_explanations > 1
        if self.use_imagination:
            self.imagination_head = ImaginationHead(head_dim, config.n_explanations)
        self.use_revision_gating = config.use_revision_gating
        if config.use_revision_gating:
            self.gate_logit = nn.Parameter(torch.zeros(()))
        if config.shuffle_provenance:
            generator = torch.Generator().manual_seed(1234)
            permutation = torch.randperm(config.n_sources, generator=generator)
            self.register_buffer("provenance_permutation", permutation)
        else:
            self.provenance_permutation = None

    def _prepare_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.provenance_permutation is not None:
            source_block = features[..., 4 + self.provenance_permutation]
            features = torch.cat((features[..., :4], source_block), dim=-1)
        return features

    def _symbolic_streams(self, features: torch.Tensor) -> dict:
        belief = self.belief_engine(features)
        conflict = belief["conflict"]
        d_conflict = torch.diff(conflict, dim=1, prepend=conflict[:, :1])
        symbolic = {}
        if self.config.use_belief_features:
            symbolic["belief_features"] = belief_engine_features(belief)
        if self.config.use_contradiction_features:
            symbolic["contradiction"] = torch.stack(
                (conflict, d_conflict, (belief["state"] == CONTRADICTORY).float()), dim=-1
            )
        symbolic["belief_state"] = belief["state"]
        symbolic["belief"] = belief
        return symbolic

    def forward(self, features: torch.Tensor) -> dict:
        features = self._prepare_features(features)
        symbolic = self._symbolic_streams(features)
        backbone_out = self.backbone(features)
        final = backbone_out["final"]
        steps = backbone_out["steps"]

        parts_final, parts_steps = [final], [steps]
        if self.config.use_belief_features:
            belief_features = symbolic["belief_features"]
            parts_final.append(belief_features[:, -1])
            parts_steps.append(belief_features)
        if self.config.use_contradiction_features:
            contradiction_features = symbolic["contradiction"]
            parts_final.append(contradiction_features[:, -1])
            parts_steps.append(contradiction_features)
        head_final = torch.cat(parts_final, dim=-1) if len(parts_final) > 1 else parts_final[0]
        head_steps = torch.cat(parts_steps, dim=-1) if len(parts_steps) > 1 else parts_steps[0]

        final_logits = self.state_head(head_final)
        step_logits = self.step_state_head(head_steps)
        if self.use_revision_gating:
            symbolic_steps = _symbolic_state_logits(symbolic["belief"])
            alpha = torch.sigmoid(self.gate_logit)
            final_logits = alpha * final_logits + (1 - alpha) * symbolic_steps[:, -1]
            step_logits = alpha * step_logits + (1 - alpha) * symbolic_steps

        output = {
            "final_logits": final_logits,
            "step_logits": step_logits,
            "belief_state_final": symbolic["belief_state"][:, -1],
            "s_pos": symbolic["belief"]["s_pos"],
            "s_neg": symbolic["belief"]["s_neg"],
            "conflict": symbolic["belief"]["conflict"],
        }
        if self.use_imagination:
            output["imagination_logits"] = self.imagination_head(head_final)
        if "latent_complex" in backbone_out:
            output["latent_complex"] = backbone_out["latent_complex"]
        if "attention_weights" in backbone_out:
            output["attention_weights"] = backbone_out["attention_weights"]
        return output


MODEL_REGISTRY: dict[str, CCDConfig] = {
    "real_mlp": CCDConfig(backbone="none"),
    "real_rnn": CCDConfig(backbone="real", hidden=32),
    "real_rnn_matched": CCDConfig(backbone="real", match_to_params=1),
    "real_gru": CCDConfig(backbone="gru", hidden=32),
    "real_gru_matched": CCDConfig(backbone="gru", match_to_params=1),
    "complex_rnn": CCDConfig(backbone="complex", complex_readout="cartesian"),
    "complex_rnn_phase": CCDConfig(backbone="complex", complex_readout="polar_cossin"),
    "complex_belief_rnn": CCDConfig(
        backbone="complex", complex_readout="polar_cossin", use_belief_features=True
    ),
    "real_belief_rnn": CCDConfig(backbone="real", hidden=32, use_belief_features=True),
    "imag_real": CCDConfig(
        backbone="real", match_to_params=1, use_imagination=True,
    ),
    "imag_complex": CCDConfig(
        backbone="complex", complex_readout="polar_cossin", use_imagination=True,
    ),
    "hybrid_ns": CCDConfig(
        backbone="real", hidden=32,
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "hybrid_ns_matched": CCDConfig(
        backbone="real", match_to_params=1,
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd": CCDConfig(
        backbone="complex", complex_readout="polar_cossin",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_no_phase": CCDConfig(
        backbone="complex", complex_readout="magnitude",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_no_magnitude": CCDConfig(
        backbone="complex", complex_readout="phase",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_no_belief": CCDConfig(
        backbone="complex", complex_readout="polar_cossin",
        use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_no_contradiction": CCDConfig(
        backbone="complex", complex_readout="polar_cossin",
        use_belief_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_no_imagination": CCDConfig(
        backbone="complex", complex_readout="polar_cossin",
        use_belief_features=True, use_contradiction_features=True,
        use_revision_gating=True,
    ),
    "ccd_no_revision": CCDConfig(
        backbone="complex", complex_readout="polar_cossin",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=False,
    ),
    "ccd_no_recurrence": CCDConfig(
        backbone="none",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_random_phase": CCDConfig(
        backbone="complex", complex_readout="polar_cossin", input_phase="random",
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "ccd_shuffled_provenance": CCDConfig(
        backbone="complex", complex_readout="polar_cossin", shuffle_provenance=True,
        use_belief_features=True, use_contradiction_features=True,
        use_imagination=True, use_revision_gating=True,
    ),
    "attn_real": CCDConfig(backbone="attention_real"),
    "attn_phase": CCDConfig(backbone="attention_phase"),
}


def resolve_ccd_config(name: str, in_features: int, n_sources: int = 4) -> CCDConfig:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown CCD model: {name}. Choose from {sorted(MODEL_REGISTRY)}.")
    config = CCDConfig(**vars(MODEL_REGISTRY[name]))
    config.n_sources = n_sources
    return config


def build_ccd_model(
    name: str,
    in_features: int,
    seq_len: int,
    n_explanations: int = 1,
    n_sources: int = 4,
    force_imagination: bool = False,
) -> CCDModel:
    config = resolve_ccd_config(name, in_features, n_sources)
    config.n_explanations = n_explanations
    if force_imagination:
        config.use_imagination = True
    return CCDModel(config, in_features, seq_len)
