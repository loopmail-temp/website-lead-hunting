#!/usr/bin/env python3
"""Score three complete six-page Duck.ai reviews with the shared v28 rubric."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from visual_factor_scoring import DUCKAI_ASSESSMENT_VERSION, normalize_and_score
from visual_replicate_aggregation import choose_aggregate_score

FACTORS = {
    "Design freshness": "design_freshness",
    "Readability": "readability",
    "Layout and mobile use": "layout_mobile",
    "Hero imagery": "hero_imagery",
    "Image quality": "image_quality",
    "Broken images": "broken_images",
    "Interactions": "interactions",
}
SOURCES = {
    "design_freshness": "screenshots",
    "readability": "screenshots",
    "layout_mobile": "screenshots_and_script_audit",
    "hero_imagery": "screenshots_and_script_audit",
    "image_quality": "screenshots",
    "broken_images": "screenshots_and_script_audit",
    "interactions": "script_audit",
}
RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}


def parse_response(text: str) -> dict:
    factors = {}
    for label, key in FACTORS.items():
        pattern = re.compile(
            rf"(?im)^{re.escape(label)}:\s*(assessed\s*\((none|minor|moderate|severe)\)|uncertain|not_applicable)(.*)$"
        )
        matches = list(pattern.finditer(text))
        severities = [match.group(2).lower() for match in matches if match.group(2)]
        severity = max(severities, key=lambda value: RANK[value]) if severities else None
        states = [match.group(1).lower() for match in matches]
        state = "assessed" if severity else ("uncertain" if "uncertain" in states else "not_applicable")
        evidence = " | ".join(match.group(0).strip() for match in matches)
        factors[key] = {"state": state, "severity": severity, "evidence": evidence, "source": SOURCES[key]}
    factors["interactions"] = {
        "state": "not_applicable",
        "severity": None,
        "evidence": "Interaction behavior was not tested and is excluded from this screenshot-based score.",
        "source": "script_audit",
    }
    return factors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    root = Path(args.output_dir)
    calibrated, details = [], []
    for replicate in (1, 2, 3):
        response_path = root / "replicates" / f"replicate-{replicate}" / "response.md"
        response = response_path.read_text(encoding="utf-8")
        normalized = normalize_and_score(
            parse_response(response),
            {"site_availability": {"status": "captured"}},
            strict_design_freshness_evidence=True,
            strict_readability_evidence=False,
        )
        if normalized.get("score") is None or normalized.get("errors"):
            raise SystemExit(
                f"replicate {replicate} could not be scored: "
                f"{normalized.get('errors') or normalized.get('uncertain_factors')}"
            )
        review = {
            "provider": "Duck.ai",
            "candidate_id": "creative-stone-2026-12-25",
            "visual_opportunity_score": normalized["score"],
            "visual_verdict": normalized["verdict"],
            "factor_assessments": normalized["factors"],
            "score_calibration": normalized,
        }
        calibrated.append(review)
        details.append({
            "replicate": replicate,
            "score": normalized["score"],
            "verdict": normalized["verdict"],
            "factor_points": normalized["factor_points"],
            "design_freshness_adjustment": normalized["design_freshness_adjustment"],
            "factors": normalized["factors"],
        })

    aggregate = choose_aggregate_score(calibrated)
    score = aggregate["score"]
    verdict = "Pass" if score < 50 else "Medium" if score < 75 else "High"
    record = {
        "record_type": "duckai_three_replicate_scored_assessment",
        "schema_version": "1.1",
        "assessment_id": f"creative-stone-duckai-six-page-{args.run_id}",
        "source_run_id": args.run_id,
        "provider": "Duck.ai",
        "scoring_version": DUCKAI_ASSESSMENT_VERSION,
        "replicate_count": 3,
        "replicate_scores": [item["visual_opportunity_score"] for item in calibrated],
        "replicate_score_mean": aggregate["mean"],
        "replicate_score_range": aggregate["range"],
        "aggregation_method": aggregate["method"],
        "score": score,
        "verdict": verdict,
        "scope": {
            "pages": ["Home", "About Us", "Services", "Portfolio", "Reviews", "Estimate"],
            "screenshots_per_replicate": 24,
            "scored_factors": ["Design freshness", "Readability", "Layout and mobile use", "Hero imagery", "Image quality", "Broken images"],
            "excluded_factors": {"Interactions": "No interaction behavior was tested."},
            "nim_called": False,
            "chatgpt_workflow_called": False,
        },
        "replicates": details,
        "aggregation": aggregate,
    }
    path = root / "three-replicate-score.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"score": score, "verdict": verdict, "replicate_scores": record["replicate_scores"], "aggregation_method": record["aggregation_method"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
