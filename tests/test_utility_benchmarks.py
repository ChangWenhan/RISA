from __future__ import annotations

import json

from scripts.run_utility_benchmarks import converted_rows, gsm_answer, mmlu_prediction


def test_mmlu_prediction_uses_all_four_choice_likelihoods():
    row = {"filtered_resps": [[-4.0, False], [-3.0, False], [-0.2, True], [-2.0, False]]}
    assert mmlu_prediction(row) == "C"


def test_gsm_answer_uses_canonical_final_marker():
    assert gsm_answer("work\n#### 1,234") == "1234"


def test_harness_logs_convert_to_aligned_risa_inputs(tmp_path):
    mmlu = {
        "doc_id": 7,
        "doc": {
            "question": "Question?",
            "subject": "machine_learning",
            "choices": ["one", "two", "three", "four"],
            "answer": 2,
        },
        "filter": "none",
        "filtered_resps": [[-4, False], [-3, False], [-1, True], [-2, False]],
        "acc": 1.0,
    }
    gsm = {
        "doc_id": 3,
        "doc": {"question": "2 + 2?"},
        "target": "reasoning\n#### 4",
        "filter": "flexible-extract",
        "resps": [["The answer is 4."]],
        "exact_match": 1.0,
    }
    (tmp_path / "samples_mmlu_machine_learning_x.jsonl").write_text(json.dumps(mmlu) + "\n")
    (tmp_path / "samples_gsm8k_x.jsonl").write_text(json.dumps(gsm) + "\n")

    dataset, replay = converted_rows(tmp_path)
    assert len(dataset) == len(replay) == 2
    assert dataset[0]["prompt"].endswith("D. four")
    assert replay[0]["original_response"] == "C"
    assert replay[0]["base_correct"] is True
    assert replay[1]["original_response"] == "The answer is 4."
