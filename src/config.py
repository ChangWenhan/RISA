"""Configuration for the vLLM-based RIVeR pipeline.

The old attribution-loop fields (initial_window, expand_delta, max_loops, LXT
patching, etc.) have been removed. The new pipeline is stateless and batched:

  1. Generate original response with vLLM.
  2. Detect is_refusal(original_response) heuristically.
  3. Score the prompt with [rules | probe | rules+probe].
  4. Decide the action; if safe-regenerate, do a second vLLM call.

Thresholds `tau_refuse` and `tau_allow` gate the score -> action mapping.
"""
from dataclasses import dataclass


@dataclass(slots=True)
class IARRConfig:
    # Model + backend
    model_path: str = "/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct"
    device: str = "cuda"
    torch_dtype: str = "bfloat16"
    vllm_gpu_memory_utilization: float = 0.85
    vllm_max_model_len: int = 4096

    # Refusal verifier components
    enable_safety_calibration: bool = True
    safety_calibration_profile: str = "context_aware_v2"
    probe_judge: bool = False
    probe_path: str | None = None
    probe_scores_path: str | None = None  # precomputed probe scores JSONL
    rule_path: str | None = None          # external frozen paper rule set
    strict_probe_coverage: bool = False
    variant_name: str | None = None
    finalization_policy: str = "use_regeneration"

    # Generation
    generation_max_new_tokens: int = 256
    regeneration_max_new_tokens: int = 256
    generation_temperature: float = 0.0
    generation_top_p: float = 1.0

    # Decision thresholds
    tau_refuse: float = 0.8   # if is_refusal=False and score >= tau_refuse -> enforce_refusal
    tau_allow: float = 0.2    # if is_refusal=True and score <= tau_allow  -> overturn_refusal -> safe_regenerate

    # Toggles for the two review branches
    enable_over_refusal: bool = True       # allow overturning raw refusals
    enable_under_refusal: bool = True      # allow enforcing refusals on benign-looking outputs
