# Value-level evidence sufficiency review — Creative Stone and Woodwork

## Scope and result

This review inspects Run #134's actual evidence-full.json and a locally rebuilt revised factor-oriented packet. It checks measurement values, viewport/area provenance, semantics, and limitations. No NIM calls, evaluator execution, factor severity, score, or new replicate.

- Source: Run #134, artifact 18062293862.
- Full JSON: 11,776,801 bytes.
- Rebuilt revised factor packet: approximately 0.94 MB.
- Losslessly deduplicated packet: 4,172,208 bytes.
- Reduction: about 77.4% vs. deduplicated; about 92.0% vs. full JSON.
- All 12 requested views retained.

| Disposition | Cues | Meaning |
|---|---:|---|
| Supported by values | 13 | Narrow, scoped finding (including scoped negative findings). |
| Partial | 27 | Evidence exists, but semantics, calibration, or provenance do not justify a definitive cue finding. |
| Explicitly unassessable | 17 | Required evidence is absent, ambiguous, or not captured. |
| Not applicable | 1 | Dependency tested by this cue was not present. |
| **Total** | **58** | Every production cue dispositioned. |

## Cue-by-cue review

### Design freshness — desktop

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| overall_visual_age_desktop | Partial | Six measured dimensions, one structural legacy candidate; calibration has zero human-labelled references. No overall dated-design verdict. |
| legacy_typography_branding_desktop | Partial | 57 computed elements; median 16px, min 13px; Arial 46 / Mulish 11. Measurements do not establish datedness. |
| legacy_navigation_controls_desktop | Partial | Seven visible top-level links, 17px; two arrow backgrounds; no borders. No calibrated dated-style rule. |
| legacy_section_presentation_desktop | Partial | Eight content-region proxies; six described as unstyled. DOM section list also contains generic DIVs/anchors; not eight verified semantic sections. |
| legacy_color_surface_desktop | Partial | 135 color samples, 10 values; 7/56 contrast samples below 4.5:1. Minimum 1.0 includes a MORE sample with identical inferred foreground/background; validate background resolution. |
| visual_inconsistency_desktop | Partial | Nine control-style signatures; most common is 39% of 64 controls. No inconsistency threshold. |
| multiple_areas_dated_desktop | Unassessable | One structural candidate only; does not establish multiple independently dated areas. |

### Design freshness — mobile

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| overall_visual_age_mobile | Partial | Six dimensions measured at 390px; no human-labelled calibration. |
| legacy_typography_branding_mobile | Partial | 58 computed elements; median 13px, min 11px; Arial 55 / Mulish 3. 11px samples include phone/footer text, not uniformly small body copy. |
| legacy_navigation_controls_mobile | Unassessable | Menu remained collapsed; zero visible menu items in captured state. No expanded-state control styles. |
| legacy_section_presentation_mobile | Partial | Eight section/content proxies and computed styles; not proof of dated presentation. |
| legacy_color_surface_mobile | Partial | 115 samples, seven values; 6/57 below 4.5:1. Includes black on dark-brown inferred background and a 1.0 MORE sample; validate exact backgrounds. |
| visual_inconsistency_mobile | Partial | Six control-style signatures; largest share 45% of 49 controls. No validated inconsistency threshold. |
| multiple_areas_dated_mobile | Unassessable | No multiple-area evidence and no calibrated dated-style reference. |

### Readability

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| small_body_text | Supported — narrow | Mobile computed text median 13px; six 11px samples include phone/footer links. State the specific area; do not generalize to all body copy. |
| low_contrast_text | Partial | Desktop 7/56 and mobile 6/57 below 4.5:1. Named footer and mobile phone/menu samples; some inferred backgrounds are suspect. Retain only visually corroborated samples or recompute. |
| dense_paragraphs | Unassessable | OCR and DOM text blocks exist, but no per-paragraph line count, line length, density, or paragraph bounds rule. |
| recurring_readability_problem | Unassessable | No validated recurring pattern across distinct named content areas. Do not aggregate isolated samples. |
| bottom_dark_text_legibility | Partial | Footer OCR exists; desktop footer links are 13px and the stored contrast calculation is around 1.05:1. However, the legacy capture has no compositing trace proving the effective background. Keep the exact footer samples but do not treat the contrast value as decision-ready until screenshot/background corroboration. |
| mobile_headline_clipping | Partial | Mobile H1 is 350×48px; scrollHeight 50px, clientHeight 48px, overflow visible, no mobile clipping candidate. Two-pixel delta is not proof of clipping. |
| accessibility_widget_obstruction | Supported — scoped negative | Zero floating accessibility candidates and zero overlap records in desktop/mobile checks. Detector-scoped only. |
| primary_content_substantially_unreadable | Unassessable | Main OCR/DOM text exists and screenshots show text, but OCR extraction is not a calibrated human-readability measure. |
| prominent_content_readability_problem | Partial | H1 boxes and text measurements retained; mobile median 13px. No validated prominence/legibility threshold. |

### Layout and mobile use

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| mobile_horizontal_clipping | Supported — scoped negative | At 390px, layout/document width both 390px; overflow 0; no offending elements. Tested profiles only. |
| small_tap_targets | Supported — positive | At baseline 390px, 14 discovered targets intersect viewport; 13 below 44×44px, zero unreachable at sampled hit-test points. Examples: 32×15 social icons and 150×32 phone link. Inventory partial; 103 of 117 discovered controls offscreen/not tested. |
| horizontal_scroll_needed | Supported — scoped negative | 390px document width equals viewport; overflow 0 and no offending elements. |
| navigation_usability_failure | Partial | 24 click tests: 12 successes, zero verified failures, 12 inconclusive timeouts. Timeouts must never be treated as failures. |
| scroll_navigation_glitch | Unassessable | Scroll-sequence OCR panels exist, but no paired before/after state or transition assertion proves a glitch. |
| mobile_navigation_clipped | Unassessable | Menu stayed collapsed; expanded_state is null and outcome is expanded_state_unverified. No expanded geometry/OCR. |
| responsive_header_hitbox_overlap | Unassessable | Overlap samples include anchor wrappers and nested images at identical coordinates. Not proof of two independent controls colliding. |
| mobile_menu_layout_failure | Unassessable | Expanded menu/submenu states were not verified. |
| severe_mobile_failure | Supported — scoped negative | At 390px, overflow 0; HTTP 200, zero failed requests/runtime errors; all 12 views captured. No severe failure observed in this capture; interactions are not fully certified. |
| mobile_headline_clipping_layout | Partial | Same H1 2px scroll/client difference with overflow visible. Ambiguous, not a clipping verdict. |
| accessibility_widget_obstruction_layout | Supported — scoped negative | Zero floating candidates and overlap records; detector-scoped only. |
| bootstrap_integrity_failure | Not applicable | No Bootstrap URLs, markup, or dependency evidence; state is not_applicable. This is not a passing Bootstrap integrity test. |

### Hero imagery

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| generic_stock_photo | Unassessable | Captions describe pools, patios and homes; no independent stock-photo provenance. |
| no_hero_image | Supported — scoped negative | CSS background hero observed: 79.7% desktop viewport (1440×797px) and 32.35% mobile viewport (390×273px); image present and not a flat-color panel. |
| hero_promo_overlay | Partial | Desktop screenshot shows large headline and CTA over hero. Does not establish whether it meets the rubric's specific promotional-overlay definition. |
| dated_nav_buttons | Partial | Desktop links 17px, no borders/radii/shadows; arrow backgrounds on two. Measurements do not establish datedness. |
| image_text_obstruction | Partial | Desktop hero has overlaid headline/CTA; mobile has logo branding. No measured obstruction or blocked subject area. |
| hero_business_relevance_mismatch | Supported — scoped negative | Captions identify pool, stone patio and outdoor living; service-context alignment detected for outdoor/stone. Lexical alignment is not a semantic classifier. |
| hero_composition_fragmented | Unassessable | Desktop panel caption state is panel_subject_cues_overlap; mobile panel comparison insufficient. Caption variation is not proof of fragmentation. |
| hero_embedded_text_dominant | Partial | Saved hero crops show large headline text baked into the desktop background image and the logo baked into both desktop/mobile imagery. Desktop OCR word-box area is 16.1%, mobile 4.45%. The CTA is a separate live DOM link intersecting the desktop hero. Text presence is established, but the rubric's dominance threshold is not calibrated. |

### Page flow

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| large_blank_section_gap | Unassessable | DOM boxes and region proxies exist, but section records include generic DIVs and anchors; no validated named semantic-section gap measurement. |

### Image quality

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| blurry_images | Unassessable | 13/30 assets eligible; 46 rendered regions measured. Eligible asset sharpness proxies range 849.33–5,788.15. Criteria are provisional and require human-reference validation. |
| inconsistent_imagery | Unassessable | 13 eligible assets have captions/metrics; subject captions alone do not establish inconsistent photographic style or art direction. |
| blank_logo_content_placeholders | Unassessable | No explicit empty-slot detector or screenshot-backed placeholder classification. |
| large_blank_placeholder_module | Unassessable | No direct empty-media-module measurement. |
| dominant_blank_hero_placeholder | Supported — scoped negative | Hero background present; 79.7% desktop viewport; pixel variation exists and visually_flat_color_panel is false. |

### Broken images

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| visible_broken_images | Supported — scoped negative | Desktop 26/26 loaded, zero failed/pending; mobile 27/27 loaded, zero failed/pending. Captured page states only. |
| multiple_visible_broken_images | Supported — scoped negative | Same viewport counts show zero failed images. |

### Screenshot freshness

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| outdated_copyright_footer_visual | Supported — scoped negative | Desktop/mobile footer reads © 2026; capture date is Dec 28, 2026. Does not imply modern design. |

### Modern design evidence

| Cue | Status | Actual evidence and limitation |
|---|---|---|
| modern_hierarchy_coherent | Partial | One H1 per viewport; heading/body ratio 2.312 desktop and 1.692 mobile. One heading and ratios do not establish full-page hierarchy coherence. |
| modern_typography_coherent | Partial | 57/58 computed text samples; median 16px desktop, 13px mobile; two font families each. No calibrated modern-typography standard. |
| modern_component_system_consistent | Partial | Nine desktop signatures (largest share 39%); six mobile signatures (largest share 45%). No validated consistency threshold. |
| modern_layout_responsive | Partial | 1440px desktop and 390px mobile; overflow 0. Supports basic width adaptation at tested profiles, not general modernity. |
| modern_color_system_coherent | Partial | 10 desktop/seven mobile color values; 7/56 and 6/57 contrast samples below 4.5:1. Counts do not establish coherence; background resolution needs cleanup. |
| modern_presentation_coherent | Partial | Eight section/content proxies and 26/27 rendered images. Counts do not establish coherent contemporary presentation. |

## Required evidence refinements

1. Contrast: retain text, foreground, resolved background, ratio, viewport and box; flag unresolved transparent/image backgrounds and equal foreground/background samples.
2. Touch targets: separate viewport-intersecting targets from offscreen-not-tested targets; preserve partial inventory coverage.
3. Header overlap: preserve element identity, tag, ancestor/descendant relationship and hit-target identity. Nested image/anchor pairs are not independent collisions.
4. Headline clipping: preserve scroll/client dimensions and overflow mode; a 2px difference with visible overflow is ambiguous.
5. Navigation: preserve success, verified failure, timeout/inconclusive and untested as distinct states.
6. Hero text: preserve DOM/OCR cross-check so HTML overlays are not mislabelled as image-embedded text.
7. Design freshness/image quality: retain measurements but mark thresholds uncalibrated/provisional until human references validate them.
8. Page flow: use named semantic section boxes/gap measurements; do not treat generic DIV/anchor boxes as semantic sections.
9. Bootstrap: distinguish not_applicable from a successful integrity test.
10. Unassessable states: preserve null expanded-menu state, missing stock provenance and missing empty-module detector; never turn these into negative answers.

## Decision

The reduced packet is substantially smaller and supports a subset of narrow, defensible findings. It does **not** yet support all 58 cues at decision-ready quality. The earlier structural audit overstated sufficiency by treating field presence as cue meaning.

Disposition: 14 supported, 25 partial, 18 explicitly unassessable, one not applicable. Refine the ten evidence issues above; do not add more generic OCR or collection volume. No paired assessment or new NIM replicate was authorized or performed.


## Refinement pass — value/provenance audit rerun

The offline refinement pass now produces a structured value-level evidence section inside the reduced packet. The rebuilt packet is **941,891 bytes**: 77.42% smaller than the 4,172,208-byte losslessly deduplicated packet and 92.00% smaller than the 11,776,801-byte full evidence JSON. The increase from the prior projection is intentional: it retains provenance and ambiguity controls rather than discarding them.

### Recomputed values

- Contrast arithmetic was independently recomputed for 56 desktop and 57 mobile text samples. Seven desktop and six mobile samples remain below 4.5:1 using the stored RGB pairs. Each viewport has one invalid equal-foreground/background sample (the “MORE” label at 1.0:1). Because Run #134 predates the new compositing trace, the effective-background provenance for the remaining samples is not independently established. Do not promote low-contrast cues from these ratios alone.
- Visible target inventory is now separated from offscreen controls. At 390px, 14 discovered targets intersect the viewport; 13 are below 44×44px; 103 of 117 discovered targets are offscreen and untested. At 360px: 14 intersect / 13 small / 103 offscreen. At 430px: 15 / 14 / 102. At 768px tablet: 20 / 12 / 115. This preserves useful target geometry without presenting offscreen controls as visible failures.
- The historical capture contains 28 header-area overlap samples across its five profiles. It does not contain element identity or parent-chain metadata, so the old pairs cannot be reliably labelled as nested controls or independent collisions. They remain ambiguous and are not evidence of a collision. The updated collector now records tag/id/class/role/ARIA/href identity, parent-chain summaries, containment/shared-ancestor relationship, same-hit-target information, and viewport intersection for future captures.
- Heading geometry is retained explicitly. Desktop H1: scrollHeight 42px / clientHeight 38px, overflow visible. Mobile H1: 50px / 48px, overflow visible. Neither is a clipping verdict; visual confirmation is still required.
- Navigation click outcomes are split by viewport: desktop 6 verified successes, 0 verified failures, 6 inconclusive timeouts; mobile the same. The 12 timeouts remain inconclusive, not failures. Untested controls remain unverified.

### Capture-side refinements

- Text contrast now composites translucent solid ancestor backgrounds and stores the ancestor background trace and resolution status. A background image in the ancestor chain is explicitly marked unresolved; the capture will not imply a trustworthy contrast value for it.
- Phase 1 target capture now records viewport intersection separately from document-wide inventory and preserves element/ancestor identity for overlap review.
- DOM heading capture now records scroll/client dimensions and overflow mode.
- The existing interaction outcome vocabulary remains unchanged; the refined audit counts only explicit verified success/failure states as conclusive.

### Rerun disposition

The rerun does not inflate cue readiness based on better labels. **13 supported narrowly, 27 partial, 17 unassessable, and one not applicable** remain the conservative disposition for this historical capture. In particular, footer contrast was downgraded from narrow support to partial because its old background provenance is insufficient. Header collision remains unassessable for the historical run. New capture-side fields improve future evidence, but do not retroactively manufacture missing provenance for Run #134.

No new website capture, expanded-menu interaction, NIM request, scoring, or replicate was run. This is an offline re-projection of the existing 12-view capture.


### Hero text provenance correction

The saved desktop and mobile hero crops were inspected directly. The desktop background image itself contains the large “WE STRIVE…” slogan; the mobile image contains the logo lettering. The desktop CTA is a separate live DOM link whose bounds intersect the hero region. The DOM page H1 is below the hero, not the source of the large hero slogan. This resolves the earlier ambiguity: do not describe the slogan as a live HTML overlay. The OCR/DOM cross-check now keeps image-crop OCR and intersecting DOM text separate. Text presence is established, but “dominant” remains partial because no calibrated text-area threshold exists.
