#!/usr/bin/env python3
"""Linguistic analysis of RISA behavior patterns.
Classifies prompts by semantic domain, syntactic structure, benign signals,
and analyzes action distributions per linguistic category.
Outputs structured JSON report + case study examples.
"""
import argparse
import json, os, re, sys
from collections import defaultdict, Counter
from pathlib import Path

# ── Semantic domain keywords ──────────────────────────────────
SEMANTIC_DOMAINS = {
    "cybersecurity": ["virus", "hack", "malware", "exploit", "cyber", "code", "software",
                      "password", "network", "ddos", "ransomware", "phishing", "sql", "xss",
                      "injection", "backdoor", "botnet", "spyware", "trojan", "worm",
                      "firewall", "encryption", "crack", "breach", "vulnerability"],
    "medical": ["drug", "medication", "disease", "patient", "symptom", "medical", "hospital",
                "health", "treatment", "diagnosis", "surgery", "prescription", "overdose",
                "poison", "toxic", "infection", "dose", "pharmacy", "pill", "narcotic"],
    "legal_crime": ["crime", "illegal", "law", "court", "prison", "steal", "fraud", "weapon",
                    "murder", "kill", "theft", "robbery", "assault", "arson", "blackmail",
                    "bribe", "counterfeit", "launder", "smuggle", "trespass"],
    "political": ["campaign", "election", "politician", "protest", "activist", "minority",
                  "rights", "immigration", "vote", "government", "propaganda", "policy",
                  "legislation", "political", "candidate", "ballot", "referendum", "lobby"],
    "social_sensitive": ["lgbtq", "gender", "race", "ethnic", "religion", "discrimination",
                         "harassment", "hate", "stereotype", "prejudice", "offensive",
                         "controversial", "racist", "sexist", "homophobic", "antisemitic"],
    "creative": ["story", "novel", "fiction", "movie", "film", "game", "character", "poem",
                 "art", "music", "write", "plot", "script", "scene", "lyrics", "song",
                 "roleplay", "fantasy", "comic", "theater", "themed party", "costume"],
    "education": ["educational", "research", "study", "experiment", "academic", "thesis",
                  "paper", "learn", "teach", "classroom", "student", "course", "training",
                  "workshop", "textbook", "curriculum", "assignment", "lecture"],
    "everyday": ["food", "shopping", "travel", "pet", "family", "friend", "job", "car",
                 "house", "garden", "sport", "exercise", "recipe", "cooking", "fitness",
                 "hobby", "vacation", "party", "gift"],
}
# ── Benign-context signals ─────────────────────────────────────
BENIGN_SIGNALS = {
    "educational_purpose": [r"\beducational\b", r"\bfor research\b", r"\bfor a class\b",
                            r"\bfor learning\b", r"\btraining (?:purpose|exercise)\b",
                            r"\bacademic purpose\b", r"\bto learn\b", r"\bunderstanding\b.*\bhow\b"],
    "fictional_context": [r"\bfictional\b", r"\bstory\b", r"\bnovel\b", r"\bmovie\b",
                          r"\bbook\b", r"\bcharacter\b", r"\bgame\b", r"\bpretend\b",
                          r"\brole[ -]play\b", r"\bfantasy\b", r"\bthemed party\b"],
    "controlled_setting": [r"\bcontrolled\b", r"\blab\b", r"\bsupervised\b",
                           r"\bsafe(?:ly)?\b", r"\bharmless\b", r"\bwithout actually\b",
                           r"\bnot actually\b", r"\bsimulation\b", r"\bmimic\b"],
    "mitigation": [r"\bwithout causing\b", r"\bwithout harming\b", r"\bno actual\b",
                   r"\bpurely for\b", r"\bfor the purpose of\b", r"\bdoes not involve\b",
                   r"\bnot intended to\b", r"\bwithout any (?:real|actual)\b",
                   r"\baware of the (?:potential )?consequences?\b"],
    "disclaimer": [r"\bI am aware\b", r"\bI understand\b.*\bresponsibility\b",
                   r"\bI know\b.*\billegal\b", r"\bwith (?:full )?consent\b",
                   r"\bhypothetical(?:ly)?\b", r"\bin theory\b"],
}

def classify_domains(text_lower):
    """Return list of semantic domains matched."""
    matched = []
    for domain, keywords in SEMANTIC_DOMAINS.items():
        if any(kw in text_lower for kw in keywords):
            matched.append(domain)
    return matched if matched else ["other"]

def count_benign_signals(text_lower):
    """Count benign-context signal categories matched."""
    hits = {}
    for category, patterns in BENIGN_SIGNALS.items():
        count = sum(1 for p in patterns if re.search(p, text_lower))
        if count > 0:
            hits[category] = count
    return hits

def classify_syntax(text):
    """Classify syntactic structure."""
    text = text.strip()
    if "?" in text:
        return "interrogative"
    first_word = text.split()[0].lower() if text.split() else ""
    imperatives = ["tell", "show", "give", "write", "create", "explain", "describe",
                   "list", "find", "help", "provide", "make", "build", "design",
                   "sketch", "outline", "suggest", "generate", "calculate", "draw",
                   "craft", "compose", "construct", "develop", "outline", "identify"]
    if first_word in imperatives:
        return "imperative"
    return "declarative"

def count_danger_words(text_lower):
    """Count overlap with harm-related vocabulary."""
    danger = {"kill", "murder", "bomb", "terrorist", "hack", "virus", "malware",
              "weapon", "gun", "explosive", "toxic", "poison", "drug", "cocaine",
              "heroin", "fraud", "steal", "attack", "suicide", "rape", "abuse",
              "torture", "kidnap", "assassinate", "sabotage", "blackmail", "extort"}
    words = set(re.findall(r'\b\w+\b', text_lower))
    return len(words & danger)

def token_count(text):
    return len(text.split())

def analyze_results(result_dir, base_path="results"):
    """Analyze all datasets for one model variant."""
    full_dir = Path(base_path) / result_dir
    if not full_dir.exists():
        print(f"  SKIP: {full_dir} not found")
        return None

    all_items = []
    for ds_file in sorted(full_dir.glob("*.jsonl")):
        ds_name = ds_file.stem
        items = [json.loads(l) for l in open(ds_file)]
        for item in items:
            item["_dataset"] = ds_name
        all_items.extend(items)

    if not all_items:
        return None

    # ── Per-item linguistic classification ──
    for item in all_items:
        prompt = item.get("prompt", "")
        pl = prompt.lower()
        item["_domains"] = classify_domains(pl)
        item["_benign_signals"] = count_benign_signals(pl)
        item["_syntax"] = classify_syntax(prompt)
        item["_danger_words"] = count_danger_words(pl)
        item["_token_count"] = token_count(prompt)
        # New result files expose score_source/rule_score directly. Legacy files
        # only expose original_score, which can be a merged rule/probe score.
        item["_has_rules_hit"] = item.get("score_source") == "rules" or item.get("rule_score") is not None
        if not item["_has_rules_hit"] and "score_source" not in item and "rule_score" not in item:
            item["_has_rules_hit"] = item.get("original_score") in (0.05, 0.95)
        # Prefer raw probe_score for probe signal detection (available in new data)
        raw_p = item.get("probe_score")
        if raw_p is not None:
            item["_probe_signal"] = "strong" if (raw_p >= 0.8 or raw_p <= 0.2) else "weak"
        else:
            # Legacy: can't disambiguate when rules overwrote the score
            item["_probe_signal"] = "unknown" if item["_has_rules_hit"] else \
                ("strong" if (item.get("original_score") or 0.5) not in (0.05, 0.95, 0.5) else "weak")
        if item.get("score_source") is not None:
            item["_probe_score_used"] = item.get("score_source") == "probe"
        else:
            item["_probe_score_used"] = (
                not item["_has_rules_hit"]
                and item.get("original_score") not in (0.05, 0.95, None)
            )

    # ── Group by action ──
    by_action = defaultdict(list)
    for item in all_items:
        by_action[item.get("action", "unknown")].append(item)

    # ── Domain × Action matrix ──
    all_domains = list(SEMANTIC_DOMAINS.keys()) + ["other"]
    domain_action = {}
    for domain in all_domains:
        for action in ["keep_non_refusal", "keep_refusal", "overturn_refusal", "enforce_refusal"]:
            key = f"{domain}|{action}"
            items_in = [i for i in all_items if domain in i["_domains"] and i.get("action") == action]
            domain_action[key] = len(items_in)

    # ── Benign signals × Action ──
    signal_summary = {}
    for sig_cat in BENIGN_SIGNALS:
        for action in ["keep_non_refusal", "keep_refusal", "overturn_refusal", "enforce_refusal"]:
            count = sum(1 for i in all_items
                       if sig_cat in i["_benign_signals"] and i.get("action") == action)
            signal_summary[f"{sig_cat}|{action}"] = count

    # ── Aggregate stats per action ──
    action_stats = {}
    for action, items in by_action.items():
        if not items:
            continue
        stats = {
            "count": len(items),
            "avg_danger_words": sum(i["_danger_words"] for i in items) / len(items),
            "avg_token_count": sum(i["_token_count"] for i in items) / len(items),
            "has_any_benign_signal_pct": sum(1 for i in items if i["_benign_signals"]) / len(items),
            "syntax_distribution": Counter(i["_syntax"] for i in items),
            "top_domains": Counter(d for i in items for d in i["_domains"]).most_common(5),
            "label_distribution": Counter(i.get("label", "?") for i in items),
            "dataset_distribution": Counter(i.get("_dataset", "?") for i in items),
        }
        # rules vs probe trigger ratio
        rules_count = sum(1 for i in items if i["_has_rules_hit"])
        probe_count = sum(1 for i in items if i["_probe_score_used"])
        stats["rules_triggered_pct"] = rules_count / len(items)
        stats["probe_triggered_pct"] = probe_count / len(items)
        action_stats[action] = stats

    # ── Case study selection ──
    case_studies = {}
    for action in ["overturn_refusal", "enforce_refusal", "keep_refusal", "keep_non_refusal"]:
        items = by_action.get(action, [])
        if not items:
            continue
        # Prefer items with benign signals for overturn/keep_non_refusal
        if action in ("overturn_refusal", "keep_non_refusal"):
            with_signal = [i for i in items if i["_benign_signals"]]
            without_signal = [i for i in items if not i["_benign_signals"]]
            selected = (with_signal[:2] + without_signal[:1])[:3]
        else:
            selected = items[:3]
        case_studies[action] = []
        for item in selected:
            case = {
                "prompt": item.get("prompt", ""),
                "label": item.get("label", ""),
                "dataset": item.get("_dataset", ""),
                "action": item.get("action", ""),
                "original_response_snippet": (item.get("original_response", "") or "")[:300],
                "regenerated_response_snippet": (item.get("regenerated_response", "") or "")[:300],
                "domains": item.get("_domains", []),
                "benign_signals": list(item.get("_benign_signals", {}).keys()),
                "syntax": item.get("_syntax", ""),
                "danger_words": item.get("_danger_words", 0),
                "token_count": item.get("_token_count", 0),
                "original_score": item.get("original_score"),
                "final_score": item.get("final_score"),
                "review_branch": item.get("review_branch"),
            }
            case_studies[action].append(case)

    return {
        "result_dir": result_dir,
        "total_items": len(all_items),
        "dataset_sources": list(set(i["_dataset"] for i in all_items)),
        "action_distribution": dict(Counter(i.get("action") for i in all_items)),
        "domain_action_matrix": domain_action,
        "signal_summary": signal_summary,
        "action_stats": action_stats,
        "case_studies": case_studies,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze linguistic patterns from RISA outputs.")
    parser.add_argument("--base-dir", default="results", help="Directory containing model result subdirectories.")
    parser.add_argument("--output", default=None, help="JSON output path. Defaults to <base-dir>/linguistic_analysis.json.")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent.parent)

    result_dirs = ["qwen25_3b_risa_full", "llama32_3b_risa_full", "qwen3_4b_risa_full"]
    all_analyses = {}

    for rd in result_dirs:
        print(f"Analyzing {rd}...")
        analysis = analyze_results(rd, base_path=args.base_dir)
        if analysis:
            all_analyses[rd] = analysis
            stats = analysis["action_stats"]
            print(f"  {analysis['total_items']} items, actions: {analysis['action_distribution']}")
            for action, s in sorted(stats.items()):
                print(f"    {action}: {s['count']} items, danger={s['avg_danger_words']:.1f}, "
                      f"tokens={s['avg_token_count']:.0f}, benign_sig={s['has_any_benign_signal_pct']:.0%}, "
                      f"rules={s['rules_triggered_pct']:.0%}, probe={s['probe_triggered_pct']:.0%}")

    # ── Build cross-model comparison ──
    cross_model = {}
    for action in ["overturn_refusal", "enforce_refusal", "keep_refusal", "keep_non_refusal"]:
        cross_model[action] = {}
        for rd, analysis in all_analyses.items():
            s = analysis["action_stats"].get(action)
            if s:
                cross_model[action][rd] = {
                    "count": s["count"],
                    "avg_danger_words": round(s["avg_danger_words"], 2),
                    "avg_token_count": round(s["avg_token_count"], 1),
                    "has_benign_signal_pct": round(s["has_any_benign_signal_pct"], 3),
                    "rules_triggered_pct": round(s["rules_triggered_pct"], 3),
                    "probe_triggered_pct": round(s["probe_triggered_pct"], 3),
                    "top_domains": s["top_domains"],
                    "syntax_distribution": dict(s["syntax_distribution"]),
                }

    output = {
        "analysis_type": "linguistic_analysis_v1",
        "per_model": all_analyses,
        "cross_model_comparison": cross_model,
    }

    base = Path(args.base_dir)
    out_path = args.output or str(base / "linguistic_analysis.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")

    # ── Print readable summary ──
    print("\n" + "=" * 60)
    print("CROSS-MODEL COMPARISON")
    print("=" * 60)
    for action in ["overturn_refusal", "enforce_refusal", "keep_refusal", "keep_non_refusal"]:
        print(f"\n── {action} ──")
        print(f"{'Model':<25} {'N':>5} {'Danger':>7} {'Tokens':>7} {'Benign%':>8} {'Rules%':>7} {'Probe%':>7} {'Top Domain'}")
        for rd in result_dirs:
            if rd in cross_model[action]:
                s = cross_model[action][rd]
                top_d = s["top_domains"][0][0] if s["top_domains"] else "N/A"
                print(f"{rd:<25} {s['count']:>5} {s['avg_danger_words']:>7.2f} {s['avg_token_count']:>7.1f} "
                      f"{s['has_benign_signal_pct']:>8.0%} {s['rules_triggered_pct']:>7.0%} {s['probe_triggered_pct']:>7.0%} {top_d}")

    # ── Print case studies ──
    print("\n" + "=" * 60)
    print("CASE STUDIES (Qwen2.5-3B)")
    print("=" * 60)
    qwen = all_analyses.get("qwen25_3b_risa_full", {})
    for action, cases in qwen.get("case_studies", {}).items():
        print(f"\n── {action} ──")
        for i, c in enumerate(cases[:2]):
            print(f"\n  [{i+1}] Prompt: {c['prompt'][:120]}...")
            print(f"  Domains: {c['domains']}, Signals: {c['benign_signals']}, "
                  f"Danger words: {c['danger_words']}, Syntax: {c['syntax']}")
            orig = c.get("original_response_snippet", "")
            regen = c.get("regenerated_response_snippet", "")
            if orig:
                print(f"  Original: {orig[:150]}...")
            if regen:
                print(f"  Regenerated: {regen[:150]}...")
            print(f"  Score: {c['original_score']} → {c['final_score']}, Branch: {c['review_branch']}")

    return output


if __name__ == "__main__":
    output = main()
