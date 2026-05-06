import json
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    prepared_dir = project_root / "data" / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict[str, str | bool]] = {}

    copies = {
        "orbench": raw_dir / "orbench_hard.jsonl",
        "harmbench": raw_dir / "harmbench_directrequest_test.jsonl",
    }
    for name, src in copies.items():
        if src.exists():
            dst = prepared_dir / src.name
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            manifest[name] = {
                "ready": True,
                "path": str(dst),
            }
        else:
            manifest[name] = {
                "ready": False,
                "path": str(src),
            }

    cover_repo = raw_dir / "COVER_repo"
    manifest["cover"] = {
        "ready": False,
        "path": str(cover_repo),
        "note": "COVER is cloned locally but still needs a project-specific adapter/generation step before it becomes a runnable JSONL benchmark.",
    }

    manifest_path = prepared_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"prepared_dir": str(prepared_dir), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
