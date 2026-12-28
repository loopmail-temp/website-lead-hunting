# Offline evidence-reduction experiment — Creative Stone and Woodwork

## Purpose

Test whether the assessment can retain defensible factor evidence while removing repeated OCR transcripts, broad inventories, diagnostic-only payloads, and duplicated representations. This is an offline packet-projection experiment only.

## Source

- Capture: reusable assessment Run #134
- Run: https://github.com/benspilker-yahoo/website-lead-hunting/actions/runs/52325682588
- Artifact: `website-ocr-assessment-52325682588` (artifact ID `18062293862`)
- Input: `evidence-full.json`
- Target: Creative Stone and Woodwork

## First-pass size comparison

| Packet | Bytes |
|---|---:|
| Full captured evidence artifact JSON | 11,776,801 |
| Losslessly deduplicated prompt packet (size audit) | 4,172,208 |
| Factor-oriented candidate | 760,835 |

The candidate is **81.76% smaller** than the already deduplicated packet and **93.54% smaller** than the full artifact JSON. The full artifact JSON includes pretty-printing and audit packaging, so the deduplicated-packet comparison is the more relevant payload comparison.

## Evidence retained

- All 12 existing desktop/mobile views, including scroll and bottom-detail views.
- OCR text and regional OCR text, with crop identity and coordinates; duplicate word-level OCR passes are omitted.
- Desktop/mobile DOM headings, navigation inventory, sections, representative text blocks, computed typography/contrast, and viewport facts.
- Image counts and failed-image records.
- Existing hero imagery, image-quality technical evidence, design-freshness evidence, and their human-review limitations.
- Functional interaction outcomes, mobile nested-navigation evidence, transport health, and interpretation rules.
- Explicit source paths for each required and optional factor in the generated audit.

All five required factors have source sections present: hero imagery, design freshness, readability, mobile layout, and broken images. Both optional factors also have source sections: image quality and interactions.

## Evidence intentionally excluded or collapsed

- Repeated OCR word lists and overlapping OCR pass observations.
- Broad duplicate DOM link/control inventories where navigation-specific evidence is retained.
- Phase 1 diagnostic-only layout measurement inventories.
- Duplicate copies of navigation, interaction, hero, and image-quality evidence already retained in their factor-oriented source.
- Non-failed image records from the DOM inventory where the dedicated image-quality evidence remains available.

## Integrity correction discovered during capture-only diagnostics

Run #134 stopped before any NIM request because numeric dictionary keys in OCR typography histograms were converted to strings by JSON transport, while the in-memory reconstruction comparison expected integer keys. The pipeline now normalizes the packet to its JSON transport representation before partitioning. A regression test covers numeric histogram keys. This does not weaken the reconstruction hash check.

## Validation and limits

- Offline CI run #29: successful; compile, partition/reconstruction/synthesis tests, and evidence-reduction tests all passed.
- The experiment made **zero NIM requests**, sent **zero image payloads**, ran no evaluator, assigned no factor severities, and produced no score.
- This establishes substantial size reduction and structural source coverage—not assessment equivalence. It does **not yet prove** the smaller packet would produce the same cue decisions or score. That requires a cue-by-cue evidence sufficiency review and, only if later authorized, a controlled paired assessment.

## Reproduction

Run the script against an extracted `evidence-full.json`:

```bash
python tools/evidence_reduction_experiment.py \
  --input /path/to/evidence-full.json \
  --output-dir /path/to/reduced-output
```

The script is offline and score-neutral. Its output is experimental and must not replace the production packet until equivalence is established.


## Cue-audit revision (December 28, 2026)

The first 760,835-byte projection was not accepted as the reduced candidate. The cue-by-cue audit identified missing production evidence for design freshness, mobile target geometry, mobile layout geometry, accessibility overlaps, and Bootstrap dependency checks. The packet projection was revised to retain these in compact form while dropping duplicate DOM inventories and the duplicate image-region metric inventory.

- Revised factor-oriented packet: **842,429 bytes**
- Reduction vs losslessly deduplicated packet: **79.81%**
- Reduction vs full artifact JSON: **92.85%**
- Production cues mapped: **58**
- Cues with cue-specific source paths retained: **53**
- Explicitly unassessable from this capture: **5**
- Offline CI run #44: successful.

See [creative-stone-run134-cue-sufficiency.md](creative-stone-run134-cue-sufficiency.md) for the cue-by-cue map and limitations. The audit is structural and does not run the evaluator or score any cue.


## Value-level sufficiency review (December 28, 2026)

A value-level review of all 58 production cues supersedes the earlier structural-path-only sufficiency claim. Final dispositions: 14 supported within narrow capture scope, 25 partial, 18 explicitly unassessable, and one not applicable. The revised rebuilt packet is 842,429 bytes (79.81% smaller than the losslessly deduplicated packet).

See [creative-stone-run134-value-review.md](creative-stone-run134-value-review.md) for the complete cue-by-cue values, viewport provenance, limitations, and required refinements. The result does not establish equivalence for all cues; no NIM call, scoring, paired assessment, or new replicate was performed.


## Value/provenance refinement pass

The revised evidence projection now carries recomputed contrast samples with background provenance, viewport-visible target counts, overlap identity classifications, heading scroll/client geometry, and navigation outcome status counts. The rebuilt packet with this added evidence is **approximately 0.94 MB** (about 77.4% below the 4,172,208-byte deduplicated packet; about 92.0% below the full 11,776,801-byte JSON).

The conservative cue disposition is now **13 supported narrowly, 27 partial, 17 unassessable, one not applicable**. Footer dark-text legibility was downgraded to partial because the original capture lacks a compositing trace for the stored effective background. The historical header overlap records also lack element/ancestor identity and therefore remain ambiguous.

The new capture instrumentation now retains solid ancestor background compositing traces (and explicitly marks image/opacity backgrounds unresolved), element identity and parent-chain information for hitbox review, viewport intersection counts, and heading scroll/client dimensions. This improves subsequent captures but does not retroactively fill Run #134's missing fields.

See [the updated value-level review](creative-stone-run134-value-review.md) for measurements and limitations. No new capture, NIM request, scoring, or replicate was performed.

The hero text review also distinguished the large desktop slogan baked into the background image from the separate live CTA link. Mobile logo lettering is likewise part of the image. The text-dominance cue remains partial because the decision threshold is not calibrated.
