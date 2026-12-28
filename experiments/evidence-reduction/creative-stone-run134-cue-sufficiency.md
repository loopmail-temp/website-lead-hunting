# Structural cue-path audit — superseded by value-level review

> This earlier document reports field/path presence only. It is not a cue-sufficiency verdict. See [the value-level review](creative-stone-run134-value-review.md) for the authoritative 58-cue disposition.

## Scope and guardrails

- Source capture: reusable assessment Run #134, artifact `18062293862`
- Source packet: `evidence-full.json`
- Pinned base evaluator checkout observed in the run log: `cfffb542507a760ae525ee70949b50b8bdbd96c9`
- Active overlay inventory: `nim_visual_cue_calibration_v9.py`, `nim_visual_cue_calibration_v10.py`, and `nim_ocr_text_rubric_v1.py`
- Audit implementation: `tools/evidence_cue_sufficiency_audit.py`
- Reduced packet implementation: `tools/evidence_reduction_experiment.py`

No NIM requests, score generation, evaluator execution, or new assessment replicate occurred. The audit compares source-path availability and records semantic limitations; it does not treat path presence as proof of a YES/NO decision.

## Size comparison

| Packet | UTF-8 bytes |
|---|---:|
| Full captured evidence artifact JSON | 11,776,801 |
| Losslessly deduplicated packet | 4,172,208 |
| Revised factor-oriented packet | **842,429** |

The revised packet is **79.81% smaller** than the deduplicated packet and **92.85% smaller** than the full artifact JSON. It is slightly larger than the first 761 KB projection because it restores small, cue-critical evidence summaries that the first projection discarded.

## Audit outcome

- Production cue inventory mapped: **58 of 58**
- Cue-specific source paths retained in the revised packet: **53**
- Explicitly unassessable from this capture, even in the full packet: **5**
- Required cues silently inferred from missing data: **0**
- NIM requests: **0**
- Scores produced: **0**

"Retained" means the mapped source evidence and provenance fields are present in the reduced packet. It does not mean a cue was scored or that every possible website condition is observable.

## Cue-by-cue map

### Design freshness — desktop

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `overall_visual_age_desktop` | Six-dimension measured design evidence; desktop text and navigation styles | Retained |
| `legacy_typography_branding_desktop` | Typography measurements; desktop computed font and text-block properties | Retained |
| `legacy_navigation_controls_desktop` | Desktop navigation item styles and measured component evidence | Retained |
| `legacy_section_presentation_desktop` | Desktop section geometry, presentation-dimension observations, hero/image evidence | Retained |
| `legacy_color_surface_desktop` | Foreground/background/contrast measurements and color-dimension observations | Retained |
| `visual_inconsistency_desktop` | Repeated component-style measurements and desktop text/navigation properties | Retained |
| `multiple_areas_dated_desktop` | Distinct design-dimension observations with desktop viewport/area context | Retained |

### Design freshness — mobile

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `overall_visual_age_mobile` | Six-dimension measured design evidence; mobile text and navigation styles | Retained |
| `legacy_typography_branding_mobile` | Mobile typography measurements and computed text-block properties | Retained |
| `legacy_navigation_controls_mobile` | Mobile navigation inventory and measured component evidence | Retained |
| `legacy_section_presentation_mobile` | Mobile section geometry and presentation-dimension observations | Retained |
| `legacy_color_surface_mobile` | Mobile foreground/background/contrast measurements | Retained |
| `visual_inconsistency_mobile` | Repeated mobile component-style measurements | Retained |
| `multiple_areas_dated_mobile` | Distinct mobile design-dimension observations and named areas | Retained |

### Readability

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `small_body_text` | Per-view OCR/typography summaries and DOM font-size measurements | Retained |
| `low_contrast_text` | Bottom-detail OCR plus computed foreground/background and contrast ratios | Retained |
| `dense_paragraphs` | Per-view OCR text and section-scoped DOM text blocks | Retained |
| `recurring_readability_problem` | OCR and text-block evidence across distinct page sections and views | Retained |
| `bottom_dark_text_legibility` | Desktop/mobile bottom-detail OCR and computed text/background evidence | Retained |
| `mobile_headline_clipping` | Mobile heading bounds, scroll/client dimensions, and clipping candidates | Retained |
| `accessibility_widget_obstruction` | Floating-widget candidates and explicit widget/content overlap rectangles | Retained |
| `primary_content_substantially_unreadable` | Primary-area OCR, section identity, font and contrast measurements | Retained |
| `prominent_content_readability_problem` | Prominent-area text blocks, OCR, viewport, and section provenance | Retained |

### Layout and mobile use

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `mobile_horizontal_clipping` | Mobile layout geometry and document/viewport widths | Retained |
| `small_tap_targets` | Phase 1 touch-target summaries plus compact examples of targets below 44×44 CSS px | Retained |
| `horizontal_scroll_needed` | Explicit mobile horizontal-overflow measurement and document width | Retained |
| `navigation_usability_failure` | Ordered desktop/mobile scroll-sequence OCR panels | Retained |
| `scroll_navigation_glitch` | Ordered scroll-sequence panels and viewport-specific OCR evidence | Retained |
| `mobile_navigation_clipped` | The captured mobile navigation remained collapsed; expanded link geometry was not verified | **Unassessable** |
| `responsive_header_hitbox_overlap` | Compact header target geometry and indexed overlap samples across tested viewports | Retained |
| `mobile_menu_layout_failure` | Expanded state and submenu geometry were not captured reliably | **Unassessable** |
| `severe_mobile_failure` | Mobile top/mid OCR, heading and primary-content geometry, and Phase 1 landmarks | Retained |
| `mobile_headline_clipping_layout` | Mobile heading geometry and clipping-candidate measurements | Retained |
| `accessibility_widget_obstruction_layout` | Mobile widget candidates and explicit overlap rectangles | Retained |
| `bootstrap_integrity_failure` | Dependency-presence evidence, resource status, and runtime/request failures | Retained |

### Hero imagery

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `generic_stock_photo` | Captions do not establish stock-photo provenance; no independent source or human reference is available | **Unassessable** |
| `no_hero_image` | Desktop/mobile hero presence, rendered geometry, captions, and hero-render measurements | Retained |
| `hero_promo_overlay` | Top-view OCR and hero OCR text for desktop/mobile | Retained |
| `dated_nav_buttons` | Desktop navigation item styles, borders, shadows, and control geometry | Retained |
| `image_text_obstruction` | Hero OCR and Phase 1 form/landmark geometry to distinguish hero overlay from a separate form | Retained |
| `hero_business_relevance_mismatch` | Desktop/mobile hero captions plus explicit service-context alignment evidence | Retained |
| `hero_composition_fragmented` | Whole/left/right desktop captions and panel-comparison evidence | Retained |
| `hero_embedded_text_dominant` | Hero OCR text and measured OCR word-box area by viewport | Retained |

### Page flow

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `large_blank_section_gap` | Desktop/mobile semantic section boxes and named page landmarks | Retained |

### Image quality

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `blurry_images` | Eligible content-asset technical measurements and rendered-region CV metrics | Retained |
| `inconsistent_imagery` | Eligible asset captions, roles, and per-asset technical evidence | Retained |
| `blank_logo_content_placeholders` | No explicit empty-slot detector or screenshot payload is available to prove placeholder slots | **Unassessable** |
| `large_blank_placeholder_module` | No explicit empty-media-module measurement is present in the text-only evidence | **Unassessable** |
| `dominant_blank_hero_placeholder` | Hero render box, background-image presence, flatness measurement, and desktop/mobile captions | Retained |

### Broken images

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `visible_broken_images` | Failed-image records, source URL, visibility/load state, and viewport counts | Retained |
| `multiple_visible_broken_images` | Same source-attributed failed-image records and counts | Retained |

### Screenshot freshness

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `outdated_copyright_footer_visual` | Desktop/mobile footer OCR and DOM footer text | Retained |

### Modern design evidence

| Production cue | Supporting evidence retained | Status |
|---|---|---|
| `modern_hierarchy_coherent` | Hierarchy dimension observations, heading/body ratios, named section geometry | Retained |
| `modern_typography_coherent` | Typography dimension observations and computed font/size/weight/line-height values | Retained |
| `modern_component_system_consistent` | Component-consistency measurements and repeated control-style signatures | Retained |
| `modern_layout_responsive` | Desktop/mobile viewport and document geometry plus layout-dimension observations | Retained |
| `modern_color_system_coherent` | Computed color distribution, foreground/background measurements, and contrast ratios | Retained |
| `modern_presentation_coherent` | Presentation-dimension observations, semantic sections, navigation, and image placement evidence | Retained |

## Value-level observations and limitations

- The capture contains six-dimension design evidence for both viewports; the reduced packet now preserves the dimension observations rather than only a summary.
- Phase 1 measured five viewport profiles. The 390px mobile profile recorded 52 of 117 discovered targets below 44×44 CSS px. The reduced packet preserves the aggregate and compact target examples, not the full per-target hit-test traces.
- The apparent mobile header overlap sample at the 390px viewport is an anchor wrapper and its nested image at the same coordinates, not two independent controls. It must not be counted as a proven control collision.
- The mobile menu tap did not produce a verified expanded state. Both menu-layout and mobile-navigation-clipping cues therefore remain unassessable for this capture.
- No floating accessibility-widget candidate or overlap was detected. This is a scoped detector result, not proof that every third-party widget on the site is absent.
- The hero is a measured CSS background occupying about 79.7% of the desktop viewport and 32.35% of the mobile viewport. The desktop render is not classified as a flat color panel; captions describe a pool and stone patio and align with the hardscape service context.
- Image-quality evidence reports 13 review-eligible assets and 46 rendered regions. Technical measurements are screening evidence, not an aesthetic-quality verdict.
- The functional audit reports 12 verified click successes, 0 verified click failures, 12 inconclusive timeouts, and 0 other inconclusive results. Untested controls remain unverified.

## Evidence deliberately removed

- Duplicate OCR word-level records and repeated OCR pass observations.
- Repeated navigation inventories already represented by the navigation-quality evidence.
- Broad duplicate DOM link and loaded-image inventories where the targeted Phase 1, navigation, image-quality, and failed-image evidence is retained.
- Repeated DOM text style properties already represented in the six-dimension design evidence; the reduced DOM text blocks retain the typography, contrast, text, bounds, and section fields needed for cue provenance.
- Full Phase 1 hit-test traces and repeated per-control sample points; compact viewport summaries, below-threshold target examples, header geometry, and overlap samples remain.
- A second copy of interaction outcomes; the factor evidence bridge is the retained source of truth.
- The separate image-region metric inventory where the factor bridge already retains per-asset and rendered-region CV measurements and the hero render summary retains the hero placeholder evidence.

## Decision

The first 761 KB projection was too aggressive. The revised 842 KB packet restores the measurements needed by the production cue inventory while remaining about 80% smaller than the losslessly deduplicated packet.

The structural path check found mapped source paths for 53 cues and five known gaps. Subsequent value-level review found that path presence overstated decision readiness: the authoritative disposition is 14 supported, 25 partial, 18 explicitly unassessable, and one not applicable. This is the appropriate stopping point for the offline sufficiency stage; a controlled paired assessment is a separate future decision and has not been authorized or started.
