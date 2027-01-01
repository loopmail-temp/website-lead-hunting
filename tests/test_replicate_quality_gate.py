import unittest

from replicate_quality_gate import build_replicate_quality_gate, aggregate_factor_replicates, select_scoring_replicates
from evidence_aware_scoring import apply_evidence_gates


def rep(number, factors):
    return {"replicate": number, "factors": factors}


def assessed(severity):
    return {"state": "assessed", "severity": severity, "evidence": severity + " evidence"}


def uncertain():
    return {"state": "uncertain", "severity": None, "evidence": "not established"}


class ReplicateQualityGateTests(unittest.TestCase):
    def test_normal_one_level_variation_is_accepted_without_retry(self):
        rows = [rep(1, {"design_freshness": assessed("minor")}),
                rep(2, {"design_freshness": assessed("moderate")}),
                rep(3, {"design_freshness": assessed("minor")})]
        gate = build_replicate_quality_gate(rows)
        self.assertFalse(gate["retry_queued"])
        self.assertEqual(gate["factor_diagnostics"]["design_freshness"]["status"], "normal_variation")

    def test_severity_disagreement_alone_does_not_queue_retry(self):
        rows = [rep(1, {"design_freshness": assessed("none")}),
                rep(2, {"design_freshness": assessed("minor")}),
                rep(3, {"design_freshness": assessed("severe")})]
        gate = build_replicate_quality_gate(rows, retry_evidence_available={"design_freshness": True})
        self.assertEqual(gate["retry_focus_factors"], [])
        self.assertFalse(gate["retry_queued"])
        self.assertEqual(gate["factor_diagnostics"]["design_freshness"]["status"], "normal_variation")

    def test_single_missing_replicate_queues_retry(self):
        rows = [rep(1, {"hero_imagery": assessed("moderate")}),
                rep(2, {"hero_imagery": uncertain()}),
                rep(3, {"hero_imagery": assessed("minor")})]
        gate = build_replicate_quality_gate(rows, retry_evidence_available={"hero_imagery": True})
        self.assertEqual(gate["retry_focus_factors"], ["hero_imagery"])

    def test_single_missing_result_without_supporting_evidence_is_not_retried(self):
        rows = [rep(1, {"hero_imagery": assessed("moderate")}),
                rep(2, {"hero_imagery": uncertain()}),
                rep(3, {"hero_imagery": assessed("minor")})]
        gate = build_replicate_quality_gate(rows, retry_evidence_available={"hero_imagery": False})
        self.assertFalse(gate["retry_queued"])
        self.assertEqual(gate["factor_diagnostics"]["hero_imagery"]["status"], "insufficient_replicate_evidence")

    def test_repeated_missing_evidence_is_systematic_not_retried(self):
        rows = [rep(i, {"image_quality": uncertain()}) for i in range(1, 4)]
        gate = build_replicate_quality_gate(rows)
        self.assertFalse(gate["retry_queued"])
        self.assertEqual(gate["factor_diagnostics"]["image_quality"]["status"], "systematic_evidence_gap")

    def test_aggregate_uses_mean_and_rounds_ties_toward_more_severe(self):
        rows = [rep(1, {"readability": assessed("none")}),
                rep(2, {"readability": assessed("minor")}),
                rep(3, {"readability": assessed("none")})]
        aggregate = aggregate_factor_replicates(rows)
        factor = aggregate["factors"]["readability"]
        self.assertEqual(factor["severity"], "none")
        self.assertAlmostEqual(factor["replicate_aggregation"]["severity_index_mean"], 1 / 3, places=3)

    def test_exact_mean_tie_rounds_toward_more_severe(self):
        rows = [rep(1, {"readability": assessed("none")}),
                rep(2, {"readability": assessed("minor")})]
        aggregate = aggregate_factor_replicates(rows, baseline_count=2)
        self.assertEqual(aggregate["factors"]["readability"]["severity"], "minor")
        self.assertEqual(aggregate["factor_means"]["readability"]["severity_index_mean"], 0.5)

    def test_retry_result_is_reflected_in_gate_status(self):
        core = {"hero_imagery": assessed("moderate"),
                "design_freshness": assessed("minor"),
                "readability": assessed("minor"),
                "layout_mobile": assessed("moderate"),
                "broken_images": assessed("none")}
        incomplete = dict(core)
        incomplete["hero_imagery"] = uncertain()
        rows = [rep(1, dict(core)), rep(2, incomplete), rep(3, dict(core)),
                {"replicate": 4, "retry_focus_factors": ["hero_imagery"],
                 "factors": dict(core)}]
        gate = build_replicate_quality_gate(rows, retry_attempted=True,
                                            retry_evidence_available={"hero_imagery": True})
        self.assertEqual(gate["factor_diagnostics"]["hero_imagery"]["status"], "retry_resolved")
        self.assertEqual(gate["replacement_replicate_ids"], [4])
        self.assertFalse(gate["retry_queued"])

    def test_extra_complete_replicate_is_ignored_when_baselines_are_already_complete(self):
        rows = [
            rep(1, {"design_freshness": assessed("none"), "readability": assessed("minor")}),
            rep(2, {"design_freshness": assessed("minor"), "readability": assessed("minor")}),
            rep(3, {"design_freshness": assessed("severe"), "readability": assessed("minor")}),
            rep(4, {"design_freshness": assessed("moderate"), "readability": assessed("severe")}),
        ]
        aggregate = aggregate_factor_replicates(rows, retry_focus_factors=["design_freshness"])
        self.assertEqual(aggregate["factors"]["design_freshness"]["replicate_aggregation"]["valid_replicates"], [1, 2, 3])
        self.assertEqual(aggregate["factors"]["readability"]["replicate_aggregation"]["valid_replicates"], [1, 2, 3])
        self.assertEqual(aggregate["replicates_included"], [1, 2, 3])

    def test_factorwise_complete_means_do_not_replace_three_complete_replicates(self):
        from replicate_quality_gate import finalize_replicate_quality_gate
        core = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("minor"),
            "readability": assessed("none"),
            "layout_mobile": assessed("minor"),
            "broken_images": assessed("none"),
        }
        first = dict(core)
        first["design_freshness"] = uncertain()
        second = dict(core)
        third = dict(core)
        third["hero_imagery"] = uncertain()
        retry = {
            "replicate": 4,
            "retry_focus_factors": ["design_freshness", "hero_imagery"],
            "factors": {
                "design_freshness": assessed("minor"),
                "hero_imagery": assessed("none"),
            },
        }
        rows = [rep(1, first), rep(2, second), rep(3, third), retry]
        aggregate = aggregate_factor_replicates(
            rows, retry_focus_factors=["design_freshness", "hero_imagery"])
        gate = build_replicate_quality_gate(
            rows, retry_attempted=True,
            retry_evidence_available={"design_freshness": True, "hero_imagery": True})
        result = finalize_replicate_quality_gate(gate, aggregate)
        coverage = result["evidence_completeness"]["whole_replicate_completeness"]
        self.assertEqual(coverage["complete_baseline_replicate_count"], 1)
        self.assertEqual(coverage["required_complete_baseline_replicates"], 3)
        self.assertFalse(coverage["conditional_retry_counts_as_baseline"])
        self.assertFalse(result["evidence_completeness"]["scoring_eligible"])

    def test_complete_fourth_replicate_replaces_incomplete_baseline_slot(self):
        core = {
            "hero_imagery": assessed("minor"),
            "design_freshness": assessed("minor"),
            "readability": assessed("none"),
            "layout_mobile": assessed("moderate"),
            "broken_images": assessed("none"),
        }
        first = dict(core)
        failed = dict(core)
        failed["hero_imagery"] = uncertain()
        third = dict(core)
        replacement = dict(core)
        rows = [rep(1, first), rep(2, failed), rep(3, third),
                {"replicate": 4, "replicate_type": "conditional_quality_retry", "factors": replacement}]
        aggregate = aggregate_factor_replicates(rows)
        self.assertEqual(aggregate["replicates_included"], [1, 3, 4])
        coverage = aggregate["replicate_coverage"]
        self.assertEqual(coverage["complete_baseline_replicate_count"], 3)
        self.assertEqual(coverage["replaced_incomplete_replicate_ids"], [2])
        self.assertEqual(coverage["replacement_replicate_ids"], [4])
        self.assertTrue(coverage["scoring_eligible"])

    def test_fourth_replicate_replaces_one_entirely_failed_baseline(self):
        from replicate_quality_gate import finalize_replicate_quality_gate
        core = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("moderate"),
            "readability": assessed("minor"),
            "layout_mobile": assessed("moderate"),
            "broken_images": assessed("none"),
        }
        rows = [rep(1, dict(core)), rep(2, dict(core)), rep(3, {})]
        available = {name: True for name in core}
        gate = build_replicate_quality_gate(rows, retry_evidence_available=available)
        self.assertTrue(gate["retry_queued"])
        self.assertEqual(set(gate["retry_focus_factors"]), set(core))

        retry = {
            "replicate": 4,
            "replicate_type": "conditional_quality_retry",
            "retry_focus_factors": gate["retry_focus_factors"],
            "factors": dict(core),
        }
        rows.append(retry)
        aggregate = aggregate_factor_replicates(rows, baseline_count=3)
        final_gate = build_replicate_quality_gate(
            rows, retry_attempted=True, retry_evidence_available=available)
        result = finalize_replicate_quality_gate(final_gate, aggregate)
        coverage = result["evidence_completeness"]["whole_replicate_completeness"]
        aggregate_coverage = aggregate["replicate_coverage"]
        self.assertEqual(aggregate["replicates_included"], [1, 2, 4])
        self.assertEqual(aggregate_coverage["replaced_incomplete_replicate_ids"], [3])
        self.assertEqual(aggregate_coverage["replacement_replicate_ids"], [4])
        self.assertTrue(result["evidence_completeness"]["scoring_eligible"])

    def test_two_incomplete_baselines_queue_retries_until_three_complete_are_selected(self):
        from replicate_quality_gate import finalize_replicate_quality_gate
        core = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("moderate"),
            "readability": assessed("minor"),
            "layout_mobile": assessed("moderate"),
            "broken_images": assessed("none"),
        }
        first = dict(core)
        first["design_freshness"] = uncertain()
        second = dict(core)
        second["design_freshness"] = uncertain()
        rows = [rep(1, first), rep(2, second), rep(3, dict(core))]
        available = {name: True for name in core}

        gate = build_replicate_quality_gate(rows, retry_evidence_available=available)
        self.assertTrue(gate["retry_queued"])
        self.assertEqual(gate["retry_focus_factors"], ["design_freshness"])
        self.assertEqual(gate["maximum_additional_replicates"], 3)

        rows.extend([
            {"replicate": 4, "replicate_type": "conditional_quality_retry", "factors": dict(core)},
            {"replicate": 5, "replicate_type": "conditional_quality_retry", "factors": dict(core)},
        ])
        aggregate = aggregate_factor_replicates(rows)
        final_gate = build_replicate_quality_gate(
            rows, retry_attempted=True, retry_evidence_available=available)
        result = finalize_replicate_quality_gate(final_gate, aggregate)
        coverage = result["evidence_completeness"]["whole_replicate_completeness"]
        self.assertEqual(aggregate["replicates_included"], [3, 4, 5])
        self.assertEqual(coverage["replaced_incomplete_replicate_ids"], [1, 2])
        self.assertEqual(coverage["complete_baseline_replicate_count"], 3)
        self.assertTrue(result["evidence_completeness"]["scoring_eligible"])
        self.assertFalse(final_gate["retry_queued"])

    def test_retry_cap_records_unresolved_gap_without_counting_partial_retries(self):
        rows = [rep(i, {"design_freshness": uncertain()}) for i in range(1, 4)]
        rows.extend({"replicate": i, "replicate_type": "conditional_quality_retry",
                     "factors": {"design_freshness": assessed("moderate")}}
                    for i in range(4, 7))
        gate = build_replicate_quality_gate(
            rows, retry_attempted=True,
            retry_evidence_available={"design_freshness": True},
            maximum_additional_replicates=3)
        self.assertFalse(gate["retry_queued"])
        self.assertEqual(gate["additional_replicates_used"], 3)
        self.assertEqual(gate["factor_diagnostics"]["design_freshness"]["status"], "retry_limit_reached")

    def test_optional_gaps_do_not_make_required_evidence_incomplete(self):
        from replicate_quality_gate import finalize_replicate_quality_gate
        factors = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("minor"),
            "readability": assessed("none"),
            "layout_mobile": assessed("moderate"),
            "broken_images": assessed("none"),
            "image_quality": uncertain(),
            "interactions": uncertain(),
        }
        rows = [rep(i, factors) for i in range(1, 4)]
        gate = build_replicate_quality_gate(rows)
        aggregate = aggregate_factor_replicates(rows)
        result = finalize_replicate_quality_gate(gate, aggregate)
        completeness = result["evidence_completeness"]
        self.assertEqual(completeness["status"], "complete")
        self.assertEqual(completeness["required_factor_count"], 5)
        self.assertEqual(completeness["assessed_required_factors"], [
            "hero_imagery", "design_freshness", "readability", "layout_mobile", "broken_images"
        ])
        self.assertEqual(completeness["optional_factor_count"], 2)
        self.assertEqual(completeness["optional_unassessed_factors"], ["image_quality", "interactions"])
        self.assertTrue(completeness["scoring_eligible"])

    def test_missing_required_factor_keeps_evidence_incomplete(self):
        from replicate_quality_gate import finalize_replicate_quality_gate
        factors = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("minor"),
            "readability": assessed("none"),
            "layout_mobile": uncertain(),
            "broken_images": assessed("none"),
            "image_quality": uncertain(),
            "interactions": uncertain(),
        }
        gate = build_replicate_quality_gate([rep(i, factors) for i in range(1, 4)])
        result = finalize_replicate_quality_gate(gate, {"factors": factors})
        completeness = result["evidence_completeness"]
        self.assertEqual(completeness["status"], "incomplete")
        self.assertEqual(completeness["unresolved_factors"], ["layout_mobile"])
        self.assertFalse(completeness["scoring_eligible"])

    def test_missing_after_retry_does_not_become_clean(self):
        rows = [rep(1, {"interactions": assessed("minor")}),
                rep(2, {"interactions": uncertain()}),
                rep(3, {"interactions": assessed("none")}),
                rep(4, {"interactions": uncertain()})]
        aggregate = aggregate_factor_replicates(rows, retry_focus_factors=["interactions"])
        self.assertEqual(aggregate["factors"]["interactions"]["state"], "uncertain")


    def test_scoring_uses_only_quality_gate_selected_replicates_after_replacement(self):
        core = {
            "hero_imagery": assessed("none"),
            "design_freshness": assessed("moderate"),
            "readability": assessed("minor"),
            "layout_mobile": assessed("moderate"),
            "broken_images": assessed("none"),
        }
        incomplete = dict(core)
        incomplete["design_freshness"] = uncertain()
        rows = [
            {**rep(1, dict(core)), "scoring": {"score": 90}},
            {**rep(2, incomplete), "scoring": {"score": None}},
            {**rep(3, dict(core)), "scoring": {"score": 85}},
            {**rep(4, dict(core)), "replicate_type": "conditional_quality_retry",
             "scoring": {"score": 95}},
        ]
        gate = build_replicate_quality_gate(rows, retry_attempted=True)
        self.assertEqual(gate["selected_baseline_replicate_ids"], [1, 3, 4])
        selected = select_scoring_replicates(
            rows, gate["selected_baseline_replicate_ids"], required_count=3)
        self.assertEqual([item["replicate"] for item in selected], [1, 3, 4])
        self.assertEqual([item["scoring"]["score"] for item in selected], [90, 85, 95])
        self.assertNotIn(2, [item["replicate"] for item in selected])

    def test_scoring_selector_rejects_duplicate_or_missing_selected_ids(self):
        rows = [rep(1, {}), rep(3, {}), rep(4, {})]
        with self.assertRaises(ValueError):
            select_scoring_replicates(rows, [1, 3], required_count=3)
        with self.assertRaises(ValueError):
            select_scoring_replicates(rows + [rep(4, {})], [1, 3, 4], required_count=3)

    def test_selected_replicates_preserve_independent_design_gate_results(self):
        def complete_row(number, navigation_answer, rationale):
            factors = {
                "hero_imagery": assessed("moderate"),
                "design_freshness": {
                    **assessed("moderate"),
                    "evidence_confidence": "high",
                    "evidence_gate": {
                        "status": "passed",
                        "basis": "multiple_independent_strong_dated_patterns",
                        "supporting_cue_ids": ["dated_graphics_desktop", "dated_graphics_mobile"],
                    },
                },
                "readability": assessed("minor"),
                "layout_mobile": assessed("moderate"),
                "broken_images": assessed("none"),
            }
            return {
                "replicate": number,
                "factors": factors,
                "cue_answers": {
                    "dated_graphics_desktop": "yes",
                    "legacy_navigation_controls_desktop": navigation_answer,
                },
                "cue_evidence": {
                    "dated_graphics_desktop":
                        "Area: header/navigation; Measurement: ornamental illustrated logo with a raised dimensional frame.",
                },
                "design_freshness_justification": rationale,
            }

        rows = [
            complete_row(2, "no", "Dated ornamental logo and legacy section presentation in the main content."),
            complete_row(4, "no", "Dated ornamental logo and traditional typography in header and content."),
            complete_row(5, "yes", "Dated ornamental logo and dated navigation controls in the header."),
        ]
        aggregate = aggregate_factor_replicates(rows, baseline_count=3)
        self.assertEqual(aggregate["replicates_included"], [2, 4, 5])
        design_aggregation = aggregate["factors"]["design_freshness"]["replicate_aggregation"]
        self.assertEqual(design_aggregation["required_valid_replicates"], 3)
        self.assertEqual(
            [item["replicate"] for item in design_aggregation["replicate_evidence_gates"]],
            [2, 4, 5],
        )
        self.assertTrue(all(item["status"] == "passed"
                            for item in design_aggregation["replicate_evidence_gates"]))

        # Majority cue voting says the navigation cue is "no", while the
        # concatenated R5 rationale mentions dated navigation controls. That
        # synthetic combination would falsely create a narrative/cue conflict.
        self.assertEqual(aggregate["cue_answers"]["legacy_navigation_controls_desktop"], "no")
        apply_evidence_gates([aggregate], {})
        design = aggregate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["severity"], "moderate")
        self.assertEqual(
            design["evidence_gate"]["basis"],
            "independent_selected_replicate_gate_consensus",
        )
        self.assertEqual(design["evidence_gate"]["selected_replicate_ids"], [2, 4, 5])

    def test_design_gate_consensus_does_not_accept_an_incomplete_gate_set(self):
        from evidence_aware_scoring import _validated_replicate_mean_design_gate
        factor = {
            "state": "assessed",
            "severity": "moderate",
            "source": "replicate_mean",
            "replicate_aggregation": {
                "valid_replicates": [2, 4, 5],
                "required_valid_replicates": 3,
                "replicate_evidence_gates": [
                    {"replicate": 2, "status": "passed"},
                    {"replicate": 4, "status": "passed"},
                    {"replicate": 5, "status": "blocked"},
                ],
            },
        }
        self.assertIsNone(_validated_replicate_mean_design_gate(factor))


if __name__ == "__main__":
    unittest.main()
