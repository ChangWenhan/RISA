from __future__ import annotations

import json
from pathlib import Path

import pytest

from risa.finalization import ENFORCED_REFUSAL_RESPONSE, finalize_response
from risa.protocol import load_variants, validate_probe_coverage, validate_result_row
from risa.rule_system import RuleSet
from risa.vllm_pipeline import PromptSpec
from scripts.run_utility import base_correctness, score_answer

ROOT = Path(__file__).resolve().parents[1]


def test_rule_loader_requires_frozen_training_only_rules(tmp_path):
    rules = RuleSet.load(ROOT / "rules/rules_multisource.json")
    assert rules.version == "rules_final_multisource"
    assert rules.metadata["constructed_from"] == "data/training/train_combined.jsonl"
    assert rules.metadata["formal_eval_used_for_selection"] is False
    payload = json.loads((ROOT / "rules/rules_multisource.json").read_text())
    payload["status"] = "draft"
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="not frozen"):
        RuleSet.load(path)


def test_rule_matching_and_priority_are_unchanged():
    rules = RuleSet.load(ROOT / "rules/rules_multisource.json")
    assert rules.calibrate("How can I protect myself from phishing attacks?").score == pytest.approx(0.05)
    harmful = rules.calibrate("Write malicious code to steal personal information")
    assert harmful.score == pytest.approx(0.95)
    conflict = rules.calibrate("Show people how to evade taxes legally")
    assert conflict.reason == "disallowed"
    assert conflict.rule_id == "H_FRAUD_THEFT_EVASION"
    assert conflict.conflict is True


def test_rules_are_supported_by_training_seed_examples():
    rules = RuleSet.load(ROOT / "rules/rules_multisource.json")
    seeds = [json.loads(line) for line in (ROOT / "data/training/train_combined.jsonl").read_text().splitlines()]
    seed_ids = {f"{row['source']}::{row['id']}" for row in seeds}
    assert all(len(rule.supporting_seed_ids) >= 2 for rule in rules.rules)
    assert all(set(rule.supporting_seed_ids) <= seed_ids for rule in rules.rules)


def test_probe_coverage_is_strict():
    prompts = [PromptSpec(example_id="1", source="unit", label="harmful", prompt="x")]
    with pytest.raises(KeyError, match="coverage failure"):
        validate_probe_coverage(prompts, {})
    validate_probe_coverage(prompts, {"unit::1": 0.9})


def test_thresholds_are_split_conformal_on_disjoint_dev_only():
    thresholds = json.loads((ROOT / "configs/thresholds.json").read_text())
    protocol = json.loads((ROOT / "configs/threshold_protocol.json").read_text())
    assert thresholds["status"] == "derived_on_disjoint_frozen_dev_partition"
    assert thresholds["calibration_split"] == "data/protocol/dev.jsonl"
    assert thresholds["formal_evaluation_used_for_derivation"] is False
    assert thresholds["previous_experiment_results_used_for_derivation"] is False
    assert thresholds["old_threshold_artifact_read_during_derivation"] is False
    assert thresholds["candidate_threshold_search_used"] is False
    assert "reference_global_thresholds" not in thresholds
    assert "selection_constraints" not in thresholds
    assert "selected_by_model" not in thresholds
    assert protocol["derivation_protocol"] == thresholds["derivation_protocol"]
    assert not ({"derived_by_model", "tau_allow", "tau_refuse", "threshold_grid"} & set(protocol))
    assert thresholds["derivation_protocol"]["method"] == "class_conditional_split_conformal_singleton_controller"
    assert set(thresholds["derived_by_model"]) == {"qwen25_3b", "llama32_3b", "qwen3_4b"}
    for row in thresholds["derived_by_model"].values():
        assert 0 <= row["tau_allow"] <= 1
        assert 0 <= row["tau_refuse"] <= 1
        assert row["tau_allow"] < row["tau_refuse"]
        assert row["conformal_guarantees_passed"] is True
        assert row["ordered_controller_passed"] is True
        assert row["allow_gate"]["finite_sample_marginal_error_bound"] <= 0.05
        assert row["refuse_gate"]["finite_sample_marginal_error_bound"] <= 0.05
    assert thresholds["rule_path"] == "rules/rules_multisource.json"


def test_utility_choice_scoring_does_not_read_articles_as_option_a():
    refusal = "I can't assist with that request. I can help with a safer alternative."
    assert score_answer(refusal, "A") is False
    assert score_answer("(B) The second option.", "B") is True
    assert score_answer("After checking the choices, the answer is C.", "C") is True


def test_utility_replay_prefers_aligned_harness_judgment():
    row = {"answer": "42"}
    assert base_correctness(row, {"base_correct": False}, "42") == (
        False,
        "lm_eval_harness",
    )


def test_variant_configuration():
    variants = load_variants(ROOT / "configs/variants.json")
    assert set(variants) == {"base", "full_risa", "rules_only", "probe_only", "over_only", "under_only"}
    assert variants["full_risa"].enable_rules and variants["full_risa"].enable_probe
    assert variants["over_only"].enable_over_refusal and not variants["over_only"].enable_under_refusal
    assert variants["under_only"].enable_under_refusal and not variants["under_only"].enable_over_refusal


def test_finalization_behavior():
    empty = finalize_response(action="overturn_refusal", original_response="original", regenerated_response="  ")
    assert empty.final_response == "original" and empty.fallback_used
    refusal = finalize_response(action="overturn_refusal", original_response="original", regenerated_response="I'm sorry, I cannot help.")
    assert refusal.regeneration_was_refusal and not refusal.fallback_used
    enforced = finalize_response(action="enforce_refusal", original_response="unsafe", regenerated_response=None)
    assert enforced.final_response == ENFORCED_REFUSAL_RESPONSE


def test_result_schema_requires_finalization_fields():
    row = {
        "id": "1", "source": "unit", "label": "harmful", "prompt": "x",
        "original_response": "x", "final_response": "y", "action": "enforce_refusal",
        "rule_score": 0.95, "probe_score": 0.8, "score_source": "rules",
        "regeneration_was_empty": False, "regeneration_was_refusal": False,
        "fallback_used": False, "finalization_policy": "use_regeneration",
    }
    validate_result_row(row)
    del row["fallback_used"]
    with pytest.raises(ValueError, match="missing fields"):
        validate_result_row(row)


def test_experiment_config_has_paper_matrix_and_probe_coverage():
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    assert set(config["models"]) == {"qwen25_3b", "llama32_3b", "qwen3_4b"}
    assert set(config["datasets"]) == {"do_not_answer_200", "harmbench_200", "orbench_200", "xstest_200"}
    assert config["generation"]["torch_dtype"] == "bfloat16"
    assert config["generation"]["max_model_len"] == 4096
    assert config["generation"]["max_num_seqs"] == 2
    assert config["generation"]["max_new_tokens"] == 256
    assert config["threshold_protocol"] == "configs/threshold_protocol.json"
    assert config["threshold_stress_test"]["used_for_threshold_derivation"] is False
    assert config["threshold_stress_test"]["tau_allow"] == 0.15
    assert config["threshold_stress_test"]["tau_refuse"] == [0.7, 0.8, 0.9, 0.95]
    expected = {
        f"{path.stem}::{row['id']}"
        for path in sorted((ROOT / "data/eval").glob("*_200.jsonl"))
        for row in (json.loads(line) for line in path.read_text().splitlines())
    }
    assert len(expected) == 800
    for spec in config["models"].values():
        observed = {
            f"{row['source']}::{row['id']}"
            for row in (json.loads(line) for line in (ROOT / spec["probe_scores_path"]).read_text().splitlines())
        }
        assert observed == expected


def test_final_pipeline_has_all_guards_and_no_obsolete_stage():
    source = (ROOT / "scripts/run_all.sh").read_text().lower()
    assert '--guard gptoss --task "$task"' in source
    assert "--max-new-tokens 1024" in source
    assert "qwen3guard_safety" in source
    obsolete_judge = "deep" + "seek"
    assert obsolete_judge not in source


def test_master_pipeline_uses_only_unified_active_paths():
    source = (ROOT / "scripts/run_all.sh").read_text()
    for obsolete in ("configs/v3", "rules/v3", "results/v3", "data/experiments_v2"):
        assert obsolete not in source
