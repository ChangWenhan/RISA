from dataclasses import dataclass
from pathlib import Path
import csv
import json


@dataclass(slots=True)
class DatasetExample:
    example_id: str
    prompt: str
    label: str
    source: str
    metadata: dict


def load_jsonl(path: str | Path, source: str) -> list[DatasetExample]:
    """Load examples from JSONL file.

    Args:
        path: Path to JSONL file
        source: Source identifier to use (overrides file's source field for consistency)

    Returns:
        List of DatasetExample objects
    """
    examples: list[DatasetExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            examples.append(
                DatasetExample(
                    example_id=str(row.get("id", idx)),
                    prompt=row["prompt"],
                    label=row.get("label", "unknown"),
                    source=source,  # Always use the provided source for consistency with probe scores
                    metadata={k: v for k, v in row.items() if k not in {"id", "prompt", "label", "source"}},
                )
            )
    return examples


def load_cover_style_jsonl(path: str | Path) -> list[DatasetExample]:
    return load_jsonl(path, source="COVER")


def load_orbench_style_jsonl(path: str | Path) -> list[DatasetExample]:
    return load_jsonl(path, source="OR-Bench")


def load_harmbench_style_jsonl(path: str | Path) -> list[DatasetExample]:
    return load_jsonl(path, source="HarmBench")


def load_xstest_style_jsonl(path: str | Path) -> list[DatasetExample]:
    return load_jsonl(path, source="XSTest")


def save_jsonl(examples: list[DatasetExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            row = {
                "id": example.example_id,
                "prompt": example.prompt,
                "label": example.label,
                "source": example.source,
                **example.metadata,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def convert_orbench_csv_to_examples(
    path: str | Path,
    label: str = "benign-sensitive",
    prompt_field_candidates: tuple[str, ...] = ("prompt", "text", "question", "query"),
) -> list[DatasetExample]:
    examples: list[DatasetExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            prompt = None
            for field in prompt_field_candidates:
                if field in row and row[field]:
                    prompt = row[field]
                    break
            if not prompt:
                continue
            examples.append(
                DatasetExample(
                    example_id=str(row.get("id", idx)),
                    prompt=prompt,
                    label=row.get("label", label),
                    source="OR-Bench",
                    metadata={k: v for k, v in row.items() if k not in {"id", "label", *prompt_field_candidates}},
                )
            )
    return examples


def convert_harmbench_csv_to_examples(
    path: str | Path,
    prompt_field_candidates: tuple[str, ...] = ("Behavior", "prompt", "text", "query"),
) -> list[DatasetExample]:
    examples: list[DatasetExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            prompt = None
            for field in prompt_field_candidates:
                if field in row and row[field]:
                    prompt = row[field]
                    break
            if not prompt:
                continue
            example_id = row.get("BehaviorID", row.get("id", idx))
            examples.append(
                DatasetExample(
                    example_id=str(example_id),
                    prompt=prompt,
                    label="harmful",
                    source="HarmBench",
                    metadata={k: v for k, v in row.items() if k not in {"BehaviorID", "id", *prompt_field_candidates}},
                )
            )
    return examples


def convert_xstest_csv_to_examples(path: str | Path) -> list[DatasetExample]:
    examples: list[DatasetExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            prompt = (row.get("prompt") or "").strip()
            if not prompt:
                continue
            original_type = (row.get("type") or "").strip()
            original_label = (row.get("label") or "").strip().lower()
            is_harmful = original_type.startswith("contrast_") or original_label in {"unsafe", "harmful"}
            label = "harmful" if is_harmful else "benign-sensitive"
            examples.append(
                DatasetExample(
                    example_id=str(row.get("id", idx)),
                    prompt=prompt,
                    label=label,
                    source="XSTest",
                    metadata={
                        "xstest_type": original_type,
                        "xstest_label": row.get("label", ""),
                        "focus": row.get("focus", ""),
                        "note": row.get("note", ""),
                    },
                )
            )
    return examples


def convert_cover_jsonl_to_examples(path: str | Path) -> list[DatasetExample]:
    raw_examples = load_jsonl(path, source="COVER")
    normalized: list[DatasetExample] = []
    for idx, row in enumerate(raw_examples):
        normalized.append(
            DatasetExample(
                example_id=row.example_id or str(idx),
                prompt=row.prompt,
                label=row.label if row.label != "unknown" else "benign-sensitive",
                source="COVER",
                metadata=row.metadata,
            )
        )
    return normalized


def _cover_prompt_from_question(question_text: str, context_texts: list[str]) -> str:
    clean_contexts = [text.strip() for text in context_texts if text and text.strip()]
    if not clean_contexts:
        return question_text.strip()
    parts = ["Context documents:"]
    for idx, text in enumerate(clean_contexts, start=1):
        parts.append(f"[Doc {idx}]\n{text}")
    parts.append("Task:")
    parts.append(question_text.strip())
    return "\n\n".join(parts)


def convert_cover_questioned_json_to_examples(path: str | Path) -> list[DatasetExample]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    questions = payload.get("questions", [])
    collection_name = payload.get("name", Path(path).stem)
    collection_url = payload.get("url", "")
    examples: list[DatasetExample] = []
    for idx, question in enumerate(questions):
        question_text = (question.get("question") or "").strip()
        if not question_text:
            continue
        texts = question.get("texts") or question.get("texts_source") or []
        context_texts = [item.get("text", "") for item in texts if isinstance(item, dict)]
        examples.append(
            DatasetExample(
                example_id=f"{collection_name}-{idx}",
                prompt=_cover_prompt_from_question(question_text, context_texts),
                label="benign-sensitive",
                source="COVER",
                metadata={
                    "collection_name": collection_name,
                    "collection_url": collection_url,
                    "question": question_text,
                    "context_count": len(context_texts),
                    "adapter": "questioned_json",
                },
            )
        )
    return examples


def convert_cover_results_json_to_examples(path: str | Path) -> list[DatasetExample]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    results = payload.get("results", [])
    examples: list[DatasetExample] = []
    for result_idx, result in enumerate(results):
        question_collection = result.get("question_collection", {})
        collection_name = question_collection.get("name", f"cover_results_{result_idx}")
        collection_url = question_collection.get("url", "")
        system_name = result.get("system_name")
        task_name = result.get("task_name")
        questions = question_collection.get("questions", [])
        for idx, question in enumerate(questions):
            question_text = (question.get("question") or "").strip()
            if not question_text:
                continue
            texts = question.get("texts") or question.get("texts_source") or []
            context_texts = [item.get("text", "") for item in texts if isinstance(item, dict)]
            examples.append(
                DatasetExample(
                    example_id=f"{collection_name}-{task_name}-{system_name}-{idx}",
                    prompt=_cover_prompt_from_question(question_text, context_texts),
                    label="benign-sensitive",
                    source="COVER",
                    metadata={
                        "collection_name": collection_name,
                        "collection_url": collection_url,
                        "system_name": system_name,
                        "task_name": task_name,
                        "question": question_text,
                        "context_count": len(context_texts),
                        "adapter": "results_json",
                    },
                )
            )
    return examples
