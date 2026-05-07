import argparse
import json
from pathlib import Path


RIVER_LXT_CAUSAL_LM_TYPES = {
    "llama": "supported",
    "qwen2": "supported",
    "qwen3": "supported, but check attribution quality before claiming",
    "gemma3": "supported",
    "gpt2": "supported by LXT, but weak for instruction-following refusal experiments",
}


def read_model_type(model_dir: Path) -> str | None:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return None
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    model_type = config.get("model_type")
    return str(model_type) if model_type else None


def main() -> None:
    parser = argparse.ArgumentParser(description="List local models that are wired for RIVeR's LXT backend.")
    parser.add_argument("--models-dir", default="/mnt/disk/cwh/LLMs")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    for model_dir in sorted(path for path in models_dir.iterdir() if path.is_dir()):
        model_type = read_model_type(model_dir)
        if model_type is None:
            continue
        status = RIVER_LXT_CAUSAL_LM_TYPES.get(model_type, "not wired for RIVeR LXT")
        compatible = model_type in RIVER_LXT_CAUSAL_LM_TYPES
        print(f"{model_dir.name}\tmodel_type={model_type}\tlxt_river={compatible}\t{status}")


if __name__ == "__main__":
    main()
