import unittest

from design_rationale_consistency import (
    append_missing_dated_visual_evidence,
    guard_unmeasured_mobile_scaling_claims,
)


class DesignRationaleConsistencyTests(unittest.TestCase):
    def test_keeps_scaling_claim_when_capture_measures_it(self):
        text = "Fixed-width desktop layout is scaled down to fit the mobile viewport."
        cleaned, removed = guard_unmeasured_mobile_scaling_claims(text, True)
        self.assertEqual(cleaned, text)
        self.assertEqual(removed, 0)

    def test_replaces_unmeasured_fixed_width_scaling_claim(self):
        text = (
            "The logo is ornamental. Desktop-width layout is scaled down to fit mobile. "
            "Area: header/navigation; Measurement: 508x200px crop."
        )
        cleaned, removed = guard_unmeasured_mobile_scaling_claims(text, False)
        self.assertEqual(removed, 1)
        self.assertIn("The logo is ornamental.", cleaned)
        self.assertIn("Measurement: 508x200px crop.", cleaned)
        self.assertIn("desktop_width_scaled_to_mobile=false", cleaned)
        self.assertNotIn("scaled down to fit mobile", cleaned)

    def test_does_not_remove_fixed_width_without_a_scaling_claim(self):
        text = "DOM measured a fixed-width wrapper at 1440px."
        cleaned, removed = guard_unmeasured_mobile_scaling_claims(text, False)
        self.assertEqual(cleaned, text)
        self.assertEqual(removed, 0)

    def test_adds_indicator_when_area_and_measurement_tags_already_exist(self):
        existing = "Area: header/navigation; Measurement: logo crop 508x200px."
        note = (
            "Area: desktop header brand/logo; Measurement: local crop 508x200px; "
            "Dated visual indicator: ornamental illustrated logo."
        )
        cleaned, changed = append_missing_dated_visual_evidence(existing, note)
        self.assertTrue(changed)
        self.assertIn("Dated visual indicator: ornamental illustrated logo.", cleaned)

    def test_does_not_duplicate_complete_dated_evidence_tags(self):
        existing = (
            "Area: header; Measurement: crop 508x200px; "
            "Dated visual indicator: ornamental illustrated logo."
        )
        cleaned, changed = append_missing_dated_visual_evidence(existing, "duplicate note")
        self.assertFalse(changed)
        self.assertEqual(cleaned, existing)


if __name__ == "__main__":
    unittest.main()
