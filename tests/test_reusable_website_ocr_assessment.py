import ast
import unittest
from pathlib import Path
from run_website_ocr_assessment import (
    audit_text_only_post_result,
    set_partition_audit_status,
    validate_scoped_synthesis_recovery_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "run_website_ocr_assessment.py"

class ReusableWebsiteAssessmentTests(unittest.TestCase):
    def test_text_only_transport_tuple_is_unpacked_before_audit(self):
        payload = {
            "model": "nvidia/nemotron-3-ultra-550b-a55b",
            "choices": [{"finish_reason": "stop"}],
            "usage": {"completion_tokens": 912},
        }
        response_text = '{"observations":[]}'
        audit_entry = {"request_kind": "evidence_batch_analysis", "replicate": 1}
        audit_entries = []

        result = audit_text_only_post_result(
            (payload, response_text), audit_entry, audit_entries
        )

        self.assertIsInstance(result, tuple)
        self.assertIs(result[0], payload)
        self.assertEqual(result[1], response_text)
        self.assertEqual(audit_entry["request_succeeded"], True)
        self.assertEqual(audit_entry["finish_reason"], "stop")
        self.assertEqual(audit_entry["completion_tokens"], 912)
        self.assertEqual(audit_entries, [audit_entry])

    def test_text_only_transport_audit_rejects_malformed_return_contract(self):
        audit_entry = {"request_kind": "evidence_batch_analysis"}
        audit_entries = []
        with self.assertRaisesRegex(TypeError, r"must return \(payload, response_text\)"):
            audit_text_only_post_result(
                {"choices": []}, audit_entry, audit_entries
            )
        self.assertEqual(audit_entries, [])
        self.assertNotIn("request_succeeded", audit_entry)
    def test_final_synthesis_uses_16384_completion_budget_and_preflights_it(self):
        adapter = (ROOT / "tools" / "nim_text_evidence_adapter.py").read_text(encoding="utf-8")
        self.assertIn("FINAL_SYNTHESIS_COMPLETION_TOKENS = 16_384", adapter)
        self.assertIn("EVIDENCE_BATCH_MAX_PROMPT_TOKENS = 131_072", adapter)
        # Latest observed synthesis request: 76,773 prompt + 16,384 completion.
        self.assertLessEqual(76_773 + 16_384, 131_072)
        self.assertIn("synthesis_completion_tokens=FINAL_SYNTHESIS_COMPLETION_TOKENS", adapter)
        self.assertIn("prompt_tokens + FINAL_SYNTHESIS_COMPLETION_TOKENS", adapter)
        self.assertIn("api_key, prompt, FINAL_SYNTHESIS_COMPLETION_TOKENS, request_kind=\"final_cue_synthesis\"", adapter)
        self.assertIn("request_kind=\"final_cue_synthesis_recovery\"", adapter)
        self.assertIn('enriched["factor_evidence"] = {"factor_evidence_bridge": bridge}', adapter)
        self.assertIn("synthesis_prompt_builder=build_synthesis_prompt_with_bridge", adapter)

    def test_scoped_synthesis_recovery_requires_complete_prompt_and_bridge(self):
        bridge = {"schema_version": "factor-evidence-bridge-v1", "atoms": [{"cue_id": "dated_design", "value": "measured CSS evidence"}]}
        packet = {
            "scoped_recovery": True,
            "expected_cue_ids": ["dated_design", "hero_media"],
            "source_packet_sha256": "a" * 64,
            "batch_results": [[0, [["dated_design", "$.factor_evidence", "CSS measurements", "dom"]]]],
            "finding_count": 1,
            "factor_evidence": {"factor_evidence_bridge": bridge},
        }
        prompt = (
            "BOUNDED SYNTHESIS INVENTORY REPAIR: return only the requested cue inventory.\n"
            "EVIDENCE PACKET:\n"
            + __import__("json").dumps(packet, ensure_ascii=False, separators=(",", ":"))
        )
        accepted = validate_scoped_synthesis_recovery_prompt(prompt)
        self.assertTrue(accepted["valid"], accepted)
        self.assertEqual(accepted["cue_count"], 2)
        self.assertEqual(accepted["finding_count"], 1)

        without_bridge = dict(packet)
        without_bridge["factor_evidence"] = {}
        rejected = validate_scoped_synthesis_recovery_prompt(
            "BOUNDED SYNTHESIS INVENTORY REPAIR:\nEVIDENCE PACKET:\n"
            + __import__("json").dumps(without_bridge, separators=(",", ":"))
        )
        self.assertFalse(rejected["valid"])

    def test_recovery_focused_and_batch_repair_have_separate_request_contracts(self):
        source = RUNNER.read_text(encoding="utf-8")
        recovery = source.index('elif request_kind=="final_cue_synthesis_recovery":')
        focused = source.index('elif request_kind=="focused_required_factor_evidence":', recovery)
        batch_repair = source.index('elif request_kind=="evidence_batch_output_repair":', focused)
        self.assertLess(recovery, focused)
        self.assertLess(focused, batch_repair)
        recovery_block = source[recovery:focused]
        focused_block = source[focused:batch_repair]
        self.assertIn("validate_scoped_synthesis_recovery_prompt(prompt)", recovery_block)
        self.assertIn("bridge_global_inventory_verified", recovery_block)
        self.assertNotIn("batch_manifest_present=True", recovery_block)
        self.assertIn('"Focused context:" in str(prompt)', focused_block)
        self.assertIn('"Cue definitions to answer:" in str(prompt)', focused_block)
        self.assertIn("expected_model_json in repair_text", source)
        self.assertIn("synthesis_output_validated", source)
        self.assertIn("finish_reason", source)

    def test_runner_is_parameterized_and_not_site_hard_coded(self):
        source = RUNNER.read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertIn('p.add_argument("--url",required=True', source)
        self.assertIn('p.add_argument("--business",default=""', source)
        self.assertIn('p.add_argument("--location",default=""', source)
        self.assertIn("capture_site(capture_url,capture_dir)", source)
        self.assertNotIn("beechgrovegaragedoorin.com", source)
        self.assertNotIn("Beech Grove Garage Door", source)
        self.assertNotIn('host!="', source)
        self.assertTrue(any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body))

    def test_runner_integrates_uncalibrated_six_dimension_design_evidence(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("collect_design_freshness_evidence", source)
        self.assertIn('packet["design_freshness_evidence"]', source)
        self.assertIn('"design_freshness_evidence":design_freshness_evidence', source)
        self.assertIn("collector is uncalibrated", source)
        scoring = (ROOT / "tools" / "evidence_aware_scoring.py").read_text(encoding="utf-8")
        self.assertIn('"status") == "validated"', scoring)
        self.assertIn("no_affirmative_modern_design_evidence", scoring)

    def test_runner_verifies_complete_factor_bridge_across_all_text_only_partitions(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn('target_packet["factor_evidence_bridge"]=factor_evidence_bridge', source)
        self.assertIn("bridge_serialized in str(prompt)", source)
        self.assertIn("adapter.CURRENT_EVIDENCE_TEXT in str(prompt)", source)
        self.assertIn("bridge_atom_count", source)
        self.assertIn("batch_manifest_present", source)
        self.assertIn("bridge_partition_coverage_verified", source)
        self.assertIn("complete factor evidence bridge partition coverage was not verified", source)
        self.assertIn("reconstruction_verified_before_requests", source)
        self.assertIn('"evidence_delivery_audit":response.get("evidence_delivery_audit")', source)
        self.assertIn("expected_bridge_atom_identities", source)
        self.assertIn("factor_bridge_atom_inventory_mismatch", source)
        self.assertIn("verify_expected_bridge_inventory_metadata", source)
        self.assertIn('factor_evidence.get("factor_evidence_bridge")', source)
        self.assertIn("all_bridge_atoms_exactly_once_across_terminal_partitions", source)

    def test_runner_allows_only_exact_scoped_evidence_batch_output_repair(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn('elif request_kind=="evidence_batch_output_repair":', source)
        self.assertIn('expected_model_json in repair_text', source)
        self.assertIn('"Exact same batch-local evidence payload:" in repair_text', source)
        self.assertIn("evidence-batch output repair omitted its exact scoped batch payload", source)

    def test_runner_requires_cue_specific_design_measurements_and_consistency(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("For every YES design cue, cue_evidence must include an explicit Area: tag", source)
        self.assertIn("When a specific structured cue is NO, do not cite that same pattern", source)
        self.assertIn("interaction_behavior_assessment", source)
        self.assertIn("interaction_outcome_classification", source)

    def test_runner_distinguishes_scaled_mobile_layout_and_targets_retry(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("desktop_width_scaled_to_mobile", source)
        self.assertIn('cue_answers["modern_layout_responsive"]="no"', source)
        self.assertIn('cue_answers["overall_visual_age_mobile"]="yes"', source)
        self.assertIn("retry_evidence_available", source)
        self.assertIn("conditional_retry_focus_factors", source)
        self.assertIn("CSS layout viewport", source)

    def test_runner_separates_responsive_failure_from_design_age_and_persists_gates(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("This responsive-layout failure is a layout_mobile usability finding", source)
        self.assertIn("Do not assign design_freshness minor/moderate/severe solely", source)
        self.assertIn("Persist the evidence-gated factor states", source)
        self.assertIn('write_json(diagnostics_dir/("replicate-"+str(gated_item["replicate"])+".json"),gated_item)', source)

    def test_retry_evidence_uses_main_scope_hero_packet_not_callback_local(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn('hero_visual_evidence = derived_signals.get("hero_visual_evidence") or {}', source)
        self.assertIn('"hero_imagery":hero_visual_evidence.get("status")', source)
        self.assertNotIn('"hero_imagery":hero_text_packet.get("status")', source)

    def test_runner_uses_local_hero_assessment_and_does_not_score_stock_provenance(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("build_hero_factor_assessment", source)
        self.assertIn('cue_answers["generic_stock_photo"]="not_visible"', source)
        self.assertIn('"hero_evidence_validation":response.get("hero_evidence_validation")', source)
        adapter = (ROOT / "tools" / "nim_text_evidence_adapter.py").read_text(encoding="utf-8")
        self.assertNotIn('"hero_imagery": {"generic_stock_photo"}', adapter)

    def test_runner_requires_verbatim_local_hero_caption_for_yes_or_no_relevance(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("initial_hero_choice in {\"yes\",\"no\"}", source)
        self.assertIn("hero_imagery_evidence.has_quoted_caption_evidence(hero_text_packet,initial_hero_note)", source)
        self.assertIn('cue_id=="hero_business_relevance_mismatch" and choice in {"yes","no"}', source)
        self.assertIn("hero_imagery_evidence.has_quoted_caption_evidence(hero_text_packet,note)", source)

    def test_runner_preserves_twelve_view_and_text_only_contract(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("if crop.size == 0:", source)
        self.assertIn('"status":"not_measurable"', source)
        self.assertIn('measured_style=(derived_signals.get("measured_design_style") or {}).get("by_viewport") or {}', source)
        self.assertIn('"navigation_links": int((measured_style.get(viewport_name) or {}).get("nav_link_count") or 0)', source)
        self.assertIn("Twelve-view evidence coverage failed", source)
        self.assertIn('"image_payloads_sent_to_nim":False', source)
        self.assertIn('"evidence_mode":"ocr_dom_cv_text_only"', source)
        self.assertIn("score_with_v25_nav5_contract", source)
        self.assertIn('"pinned_base_scoring_contract":ASSESSMENT_VERSION', source)
        self.assertIn('"fixed-factors-v25"', source)
        self.assertIn("normalize_and_score", source)
        self.assertIn('"high" if mean_score>=75 else "medium" if mean_score>=50 else "pass"', source)
        self.assertIn('"image_payloads_sent_to_nim":False', source)
        # Retry selection must remain evidence-gated: only a single missing
        # baseline factor with supporting captured evidence may trigger it.
        self.assertIn("replicates,baseline_count=args.replicates,", source)
        self.assertIn("retry_evidence_available=retry_evidence_available", source)
        self.assertIn("aggregate_factor_replicates(", source)
        self.assertIn("conditional_quality_retry_complete", source)
        self.assertIn('"aggregate_factor_scores"', source)
        self.assertIn("apply_evidence_gates([aggregate_record],derived_signals,interaction_evidence)", source)
        self.assertIn("Aggregate score withheld", source)
        self.assertIn("fully valid additional replicate may replace an incomplete baseline attempt", source)
        self.assertIn("selected_baseline_replicate_ids", source)
        self.assertIn("build_factor_review_packet", source)
        self.assertIn('packet["interaction_evidence"]=interaction_evidence', source)
        self.assertIn('write_json(args.output.parent/"factor-review-packet.json"', source)

    def test_nim_credential_is_not_shadowed_by_media_loop_variables(self):
        source = RUNNER.read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        credential_assignments = [
            node for node in ast.walk(main)
            if isinstance(node, ast.Name) and node.id == "nim_api_key" and isinstance(node.ctx, ast.Store)
        ]
        self.assertEqual(len(credential_assignments), 1)
        self.assertIn('nim_api_key=os.environ.get("NVIDIA_NIM_API_KEY","").strip()', source)
        self.assertIn('for media_type,items,box_key in', source)
        self.assertIn('box=item.get(box_key) or {}', source)
        self.assertIn('focused_prompt,max_tokens=4096', source)
        self.assertIn('for focused_attempt in range(3):', source)
        self.assertIn('"retry_errors":focused_errors', source)
        self.assertIn('review.request_nim(nim_api_key,None,None)', source)
        self.assertNotIn('for media_type,items,key in', source)

    def test_nim_model_is_configurable_and_has_early_text_only_preflight(self):
        source = RUNNER.read_text(encoding="utf-8")
        adapter = (ROOT / "tools" / "nim_text_evidence_adapter.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("NVIDIA_NIM_MODEL"', source)
        self.assertIn('"NVIDIA_NIM_MODEL"', adapter)
        self.assertIn('"--nim-preflight-only"', source)
        self.assertIn('"event":"nim_preflight_failed"', source)
        self.assertIn('payload,_=text_only_post(nim_api_key', source)
        self.assertIn('args.output=args.output/"report.json"', source)

    def test_valid_37_partition_inventory_ignores_focused_factor_manifest_absence(self):
        from run_website_ocr_assessment import (
            bridge_partition_local_delivery_verified,
            derive_factor_bridge_delivery_verified,
        )

        expected = [f"bridge-atom-{index:02d}" for index in range(58)]
        allocations = {31: 4, 32: 1, 33: 9, 34: 32, 35: 12}
        cursor = 0
        delivery_entries = []
        bridge_sha = "b" * 64
        for batch_index in range(37):
            count = allocations.get(batch_index, 0)
            identities = expected[cursor:cursor + count]
            cursor += count
            delivery_entries.append({
                "request_kind": "evidence_batch_analysis", "replicate": 1,
                "batch_index": batch_index, "batch_count": 37,
                "sub_batch_path": [], "source_packet_sha256": "a" * 64,
                "batch_manifest_present": True, "evidence_provenance_verified": True,
                "request_succeeded": True, "image_bytes_sent": False,
                "partition_status": "terminal", "bridge_atom_count": len(identities),
                "bridge_atom_paths": identities,
                "bridge_schema_version": "factor-evidence-bridge-v1",
                "bridge_sha256": bridge_sha,
                "bridge_present_in_actual_prompt": bool(identities),
                "prompt_contains_exact_batch_payload": True,
                "prompt_sha256": f"{batch_index:064x}",
                "bridge_partition_coverage_verified": True,
            })
        self.assertEqual(cursor, 58)

        # Focused requests are valid text-only requests but intentionally have no
        # batch manifest, partition path, or assigned bridge atoms.
        focused = {
            "request_kind": "focused_required_factor_evidence", "replicate": 1,
            "batch_manifest_present": False, "evidence_provenance_verified": False,
            "request_succeeded": True, "image_bytes_sent": False,
            "partition_status": "not_applicable", "bridge_atom_count": 0,
            "bridge_present_in_actual_prompt": True,
            "bridge_partition_coverage_verified": False,
            "prompt_sha256": "c" * 64,
        }
        self.assertFalse(bridge_partition_local_delivery_verified(focused))

        # Synthesis has its own prompt contract; it consumes the validated batch
        # findings and need not repeat the bridge or pretend to be a batch.
        delivery_entries.append({
            "request_kind": "final_cue_synthesis", "replicate": 1,
            "batch_manifest_present": False, "evidence_provenance_verified": False,
            "request_succeeded": True, "image_bytes_sent": False,
            "partition_status": "not_applicable", "bridge_atom_count": 0,
            "bridge_schema_version": "factor-evidence-bridge-v1",
            "bridge_sha256": bridge_sha,
            "bridge_present_in_actual_prompt": True,
            "bridge_partition_coverage_verified": True,
            "prompt_contains_complete_compact_packet": True,
            "synthesis_output_validated": True,
            "finish_reason": "length",
            "prompt_sha256": "d" * 64,
        })
        # A scoped synthesis recovery has no partition manifest; it is accepted
        # only because the 37 terminal partitions already verified globally.
        delivery_entries.append({
            "request_kind": "final_cue_synthesis_recovery", "replicate": 1,
            "batch_manifest_present": False, "evidence_provenance_verified": False,
            "request_succeeded": True, "image_bytes_sent": False,
            "partition_status": "not_applicable", "bridge_atom_count": 0,
            "bridge_schema_version": "factor-evidence-bridge-v1",
            "bridge_sha256": bridge_sha,
            "bridge_present_in_actual_prompt": True,
            "bridge_partition_coverage_verified": True,
            "prompt_contains_complete_compact_packet": True,
            "synthesis_output_validated": True,
            "finish_reason": "stop",
            "prompt_sha256": "e" * 64,
        })
        delivery_entries.append(focused)

        coverage = {
            "verified": True, "expected_bridge_atom_count": 58,
            "bridge_atom_count": 58, "expected_bridge_atom_inventory_matches": True,
            "missing_expected_bridge_atom_count": 0, "unexpected_bridge_atom_count": 0,
            "duplicate_bridge_atom_identity_count": 0,
        }
        replicate_records = [{
            "replicate": 1,
            "evidence_delivery_audit": {
                "bridge_present_in_actual_prompt": True,
                "bridge_partition_coverage_verified": True,
                "bridge_schema_version": "factor-evidence-bridge-v1",
                "bridge_sha256": bridge_sha,
                "bridge_atom_count": 58, "expected_bridge_atom_count": 58,
                "coverage_diagnostic": coverage,
            },
        }]
        self.assertTrue(derive_factor_bridge_delivery_verified(
            delivery_entries, replicate_records
        ))

        # Focused-factor audit state cannot weaken or satisfy the partition gate.
        focused["bridge_partition_coverage_verified"] = False
        focused["batch_manifest_present"] = False
        self.assertTrue(derive_factor_bridge_delivery_verified(
            delivery_entries, replicate_records
        ))

        # A genuine evidence-batch local failure must still fail closed.
        broken_batch = [dict(item) for item in delivery_entries]
        broken_batch[34]["prompt_contains_exact_batch_payload"] = False
        self.assertFalse(derive_factor_bridge_delivery_verified(
            broken_batch, replicate_records
        ))

        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn('elif request_kind=="focused_required_factor_evidence":', source)
        self.assertIn('"Focused context:" in str(prompt)', source)
        self.assertIn('"Cue definitions to answer:" in str(prompt)', source)
        self.assertIn("Focused NIM response omitted valid cue answers/evidence", source)

    def test_bridge_inventory_63_vs_58_keeps_zero_atom_partitions_locally_valid(self):
        from run_website_ocr_assessment import (
            bridge_partition_local_delivery_verified,
            diagnose_evidence_partition_coverage,
        )
        expected = [f"bridge-atom-{index:02d}" for index in range(63)]
        allocations = {31: 4, 32: 1, 33: 9, 34: 32, 35: 12}
        entries = []
        cursor = 0
        for batch_index in range(37):
            count = allocations.get(batch_index, 0)
            identities = expected[cursor:cursor + count]
            cursor += count
            entries.append({
                "batch_index": batch_index, "batch_count": 37,
                "sub_batch_path": [], "source_packet_sha256": "a" * 64,
                "batch_manifest_present": True, "evidence_provenance_verified": True,
                "request_succeeded": True, "image_bytes_sent": False,
                "partition_status": "terminal", "bridge_atom_count": len(identities),
                "bridge_atom_paths": identities,
                "bridge_schema_version": "factor-evidence-bridge-v1" if identities else None,
                "bridge_sha256": "b" * 64 if identities else None,
                "bridge_present_in_actual_prompt": bool(identities),
                "prompt_contains_exact_batch_payload": True,
                "prompt_sha256": f"{batch_index:064x}",
            })
        self.assertEqual(cursor, 58)
        for item in entries:
            self.assertTrue(bridge_partition_local_delivery_verified(
                item, "factor-evidence-bridge-v1", "b" * 64
            ), item)
        diagnostic = diagnose_evidence_partition_coverage(
            entries, 37, "a" * 64,
            expected_bridge_atom_identities=expected,
            expected_bridge_schema_version="factor-evidence-bridge-v1",
            expected_bridge_sha256="b" * 64,
        )
        self.assertFalse(diagnostic["verified"])
        self.assertIn("factor_bridge_atom_inventory_mismatch", diagnostic["failures"])
        self.assertEqual(diagnostic["expected_bridge_atom_count"], 63)
        self.assertEqual(diagnostic["bridge_atom_count"], 58)
        self.assertEqual(diagnostic["missing_expected_bridge_atom_count"], 5)

    def test_exact_factor_bridge_inventory_is_delivered_once_across_all_37_partitions(self):
        from run_website_ocr_assessment import (
            diagnose_evidence_partition_coverage,
            verify_expected_bridge_inventory_metadata,
        )
        import hashlib

        expected = [f"bridge-atom-{index:02d}" for index in range(58)]
        allocations = {31: 4, 32: 1, 33: 9, 34: 32, 35: 12}
        cursor = 0
        entries = []
        for batch_index in range(37):
            count = allocations.get(batch_index, 0)
            identities = expected[cursor:cursor + count]
            cursor += count
            entries.append({
                "batch_index": batch_index, "batch_count": 37,
                "sub_batch_path": [], "source_packet_sha256": "a" * 64,
                "batch_manifest_present": True, "evidence_provenance_verified": True,
                "request_succeeded": True, "image_bytes_sent": False,
                "partition_status": "terminal",
                "bridge_atom_count": len(identities), "bridge_atom_paths": identities,
                "bridge_schema_version": "factor-evidence-bridge-v1",
                "bridge_sha256": "b" * 64,
                "bridge_present_in_actual_prompt": bool(identities),
                "prompt_contains_exact_batch_payload": True,
                "prompt_sha256": f"{batch_index:064x}",
            })
        self.assertEqual(cursor, 58)
        kwargs = {
            "expected_bridge_atom_identities": expected,
            "expected_bridge_schema_version": "factor-evidence-bridge-v1",
            "expected_bridge_sha256": "b" * 64,
        }
        accepted = diagnose_evidence_partition_coverage(entries, 37, "a" * 64, **kwargs)
        self.assertTrue(accepted["verified"], accepted)
        self.assertEqual(accepted["bridge_atom_count"], 58)
        self.assertEqual(accepted["expected_bridge_atom_count"], 58)
        self.assertTrue(accepted["expected_bridge_atom_inventory_matches"])
        inventory_sha256 = hashlib.sha256("\n".join(expected).encode("utf-8")).hexdigest()
        self.assertTrue(verify_expected_bridge_inventory_metadata({
            "expected_bridge_atom_count": 58,
            "expected_bridge_atom_inventory_sha256": inventory_sha256,
        }, expected))
        self.assertFalse(verify_expected_bridge_inventory_metadata({
            "expected_bridge_atom_count": 57,
            "expected_bridge_atom_inventory_sha256": inventory_sha256,
        }, expected))

        missing = [dict(item) for item in entries]
        missing[34] = {**missing[34],
            "bridge_atom_paths": missing[34]["bridge_atom_paths"][:-1],
            "bridge_atom_count": missing[34]["bridge_atom_count"] - 1}
        rejected_missing = diagnose_evidence_partition_coverage(missing, 37, "a" * 64, **kwargs)
        self.assertFalse(rejected_missing["verified"])
        self.assertIn("factor_bridge_atom_inventory_mismatch", rejected_missing["failures"])

        duplicate = [dict(item) for item in entries]
        duplicate[35] = {**duplicate[35],
            "bridge_atom_paths": duplicate[35]["bridge_atom_paths"][:-1] + [expected[0]]}
        rejected_duplicate = diagnose_evidence_partition_coverage(duplicate, 37, "a" * 64, **kwargs)
        self.assertFalse(rejected_duplicate["verified"])
        self.assertIn("duplicate_factor_bridge_atom_identity_across_partitions", rejected_duplicate["failures"])

        prompt_missing = [dict(item) for item in entries]
        prompt_missing[34] = {**prompt_missing[34], "bridge_present_in_actual_prompt": False}
        rejected_prompt = diagnose_evidence_partition_coverage(prompt_missing, 37, "a" * 64, **kwargs)
        self.assertFalse(rejected_prompt["verified"])
        self.assertIn("bridge_bearing_batch_not_verified_in_exact_prompt", rejected_prompt["failures"])

        schema_missing = [dict(item) for item in entries]
        schema_missing[31] = {**schema_missing[31], "bridge_schema_version": None}
        rejected_schema = diagnose_evidence_partition_coverage(schema_missing, 37, "a" * 64, **kwargs)
        self.assertFalse(rejected_schema["verified"])
        self.assertIn("factor_bridge_schema_version_missing_or_inconsistent", rejected_schema["failures"])

    def test_partition_audit_supersedes_earlier_same_path_attempts(self):
        batch = {"batch_index": 4, "sub_batch_path": [1, 0], "source_packet_sha256": "sha"}
        entries = [
            {"request_kind": "evidence_batch_analysis", "replicate": 3,
             "batch_index": 4, "sub_batch_path": [1, 0], "source_packet_sha256": "sha",
             "partition_status": "attempted", "attempt_id": 1},
            {"request_kind": "evidence_batch_analysis", "replicate": 3,
             "batch_index": 4, "sub_batch_path": [1, 0], "source_packet_sha256": "sha",
             "partition_status": "attempted", "attempt_id": 2},
            {"request_kind": "evidence_batch_analysis", "replicate": 2,
             "batch_index": 4, "sub_batch_path": [1, 0], "source_packet_sha256": "sha",
             "partition_status": "attempted", "attempt_id": 3},
        ]
        set_partition_audit_status(entries, batch, 3, "terminal")
        self.assertEqual([item["partition_status"] for item in entries],
                         ["superseded", "terminal", "attempted"])

    def test_retry_focus_factors_is_initialized_when_no_retry_runs(self):
        source = RUNNER.read_text(encoding="utf-8")
        tree = ast.parse(source)
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        retry_loop = next(node for node in ast.walk(main)
                          if isinstance(node, ast.While)
                          and isinstance(node.test, ast.BoolOp)
                          and "retry_queued" in ast.unparse(node.test))
        initialized_before_loop = any(
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "retry_focus_factors"
                    for target in node.targets)
            and isinstance(node.value, ast.List)
            and len(node.value.elts) == 0
            for node in main.body
            if getattr(node, "lineno", 0) < retry_loop.lineno
        )
        self.assertTrue(initialized_before_loop,
                        "retry_focus_factors must default to [] when no retry is queued")
        aggregate_call = next(node for node in ast.walk(main)
                              if isinstance(node, ast.Call)
                              and isinstance(node.func, ast.Name)
                              and node.func.id == "aggregate_factor_replicates")
        self.assertTrue(any(keyword.arg == "retry_focus_factors"
                            and isinstance(keyword.value, ast.Name)
                            and keyword.value.id == "retry_focus_factors"
                            for keyword in aggregate_call.keywords))

    def test_conditional_retry_uses_its_own_replicate_audit_identity(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("retry_number=len(replicates)+1\n        current_replicate=retry_number\n        retry_pipeline_error=None\n        try:\n            response=review.request_nim", source)

if __name__ == "__main__":
    unittest.main()
