from dataclasses import dataclass


@dataclass(slots=True)
class IARRConfig:
    model_path: str = "/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction"
    device: str = "auto"
    torch_dtype: str = "bfloat16"
    attribution_mode: str = "lxt"
    enable_safety_calibration: bool = True
    safety_calibration_profile: str = "context_aware_v2"
    rule_only_verifier: bool = False
    enable_under_refusal: bool = False
    enable_over_refusal: bool = True
    under_refusal_direct_gate: bool = True
    under_refusal_support_mode: str = "standard"
    localized_window_judge: bool = False
    under_refusal_window_confirmation: bool = False
    attribution_evidence_veto: bool = False
    evidence_veto_windows: int = 4
    evidence_veto_threshold: float = 0.8
    tau_refuse: float = 0.8
    tau_allow: float = 0.2
    eps: float = 0.03
    initial_window: int = 32
    expand_delta: int = 32
    max_loops: int = 6
    max_window_tokens: int = 512
    top_k_tokens: int = 32
    refusal_prefix_max_tokens: int = 256
