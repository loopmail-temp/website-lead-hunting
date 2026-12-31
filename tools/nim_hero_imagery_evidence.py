#!/usr/bin/env python3
"""Convert rendered hero-image pixels into compact text evidence before NIM."""
from __future__ import annotations
import os
import re
import hashlib
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from PIL import Image

MODEL_ID = "Salesforce/blip-image-captioning-base"

class CaptionerStageError(RuntimeError):
    """A captioner exception annotated with the local operation that failed."""
    def __init__(self, stage: str, cause: Exception):
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


def _captioner_error_record(exc: Exception, default_stage: str) -> dict:
    """Return useful local-caption diagnostics without leaking credentials or paths."""
    cause = exc.cause if isinstance(exc, CaptionerStageError) else exc
    stage = exc.stage if isinstance(exc, CaptionerStageError) else default_stage
    message = " ".join(str(cause).split())
    message = re.sub(r"(?i)\bnvapi-[a-z0-9_-]{12,}\b", "<redacted-api-key>", message)
    message = re.sub(r"(?i)\bbearer\s+[a-z0-9._~+/-]+=*", "Bearer <redacted>", message)
    message = re.sub(r"(?i)https?://[^\s/@:]+:[^\s/@]+@", "<redacted-url-credentials>@", message)
    message = re.sub(r"\b[A-Za-z]:\\(?:[^\\\s]+\\)*[^\\\s]*", "<local-path>", message)
    message = re.sub(r"(?<!:)\/(?:home|mnt|tmp|var|opt|workspace)\/[^\s,;]+", "<local-path>", message)
    return {
        "stage": stage,
        "error_type": type(cause).__name__,
        "message": (message[:320] if message else "No exception message supplied."),
    }


class LocalBlipCaptioner:
    """Small CPU captioner; image bytes never leave this process."""
    def __init__(self, model_id: str = MODEL_ID):
        try:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except Exception as exc:
            raise CaptionerStageError("dependency_import", exc) from exc
        # Keep local CPU captioning predictable on WSL and GitHub runners.
        # Captioning stays sequential; a single Torch worker avoids bursty CPU use.
        torch.set_num_threads(1)
        try:
            self.processor = BlipProcessor.from_pretrained(model_id)
        except Exception as exc:
            raise CaptionerStageError("processor_load", exc) from exc
        try:
            self.model = BlipForConditionalGeneration.from_pretrained(model_id)
        except Exception as exc:
            raise CaptionerStageError("model_load", exc) from exc
        self.model.eval()
        self.torch = torch
    def __call__(self, image: Image.Image) -> str:
        try:
            inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        except Exception as exc:
            raise CaptionerStageError("image_preprocess", exc) from exc
        try:
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=40, num_beams=3)
        except Exception as exc:
            raise CaptionerStageError("model_inference", exc) from exc
        try:
            return self.processor.decode(output[0], skip_special_tokens=True).strip()
        except Exception as exc:
            raise CaptionerStageError("caption_decode", exc) from exc

def _box(item: dict, key: str) -> dict:
    value = item.get(key) or {}
    return {k: int(value.get(k) or 0) for k in ("x", "y", "width", "height")}

def _ocr_crop(image: Image.Image) -> dict:
    try:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(image.convert("L"), output_type=Output.DICT,
                                         config="--psm 6 preserve_interword_spaces=1")
        words, covered = [], 0
        area = max(1, image.width * image.height)
        for i, raw in enumerate(data.get("text", [])):
            token = str(raw or "").strip()
            try: confidence = float(data["conf"][i])
            except (ValueError, TypeError): confidence = -1
            if not token or confidence < 35: continue
            x, y, w, h = (int(data[k][i]) for k in ("left", "top", "width", "height"))
            covered += max(0, w) * max(0, h)
            words.append({"text": token, "confidence": round(confidence, 1), "box_px": [x, y, w, h]})
        return {"text": " ".join(x["text"] for x in words)[:1200], "words": words[:80],
                "word_box_area_percent": round(min(100.0, covered * 100 / area), 2), "status": "complete"}
    except Exception as exc:
        return {"text": "", "words": [], "word_box_area_percent": None,
                "status": "unavailable", "error_type": type(exc).__name__}


def _perimeter_band_profile(pixels: np.ndarray) -> dict:
    """Measure local RGB transitions near crop edges without labeling style.

    Multiple sharp light/dark transitions around a logo crop can help a text
    reviewer distinguish a framed or dimensional treatment from a flat mark.
    This is only a measurement; it does not classify beveling or design age.
    """
    height, width = pixels.shape[:2]
    if min(height, width) < 48:
        return {"status": "insufficient_crop_size"}
    arr = pixels.astype(np.float32)
    depth = min(40, max(8, min(height, width) // 4))
    inset_x = min(width // 4, max(2, height // 10))
    inset_y = min(height // 4, max(2, width // 10))
    profiles = {
        "top": [arr[offset:offset + 2, inset_x:width - inset_x].mean(axis=(0, 1))
                for offset in range(depth)],
        "bottom": [arr[height - offset - 2:height - offset, inset_x:width - inset_x].mean(axis=(0, 1))
                   for offset in range(depth)],
        "left": [arr[inset_y:height - inset_y, offset:offset + 2].mean(axis=(0, 1))
                 for offset in range(depth)],
        "right": [arr[inset_y:height - inset_y, width - offset - 2:width - offset].mean(axis=(0, 1))
                  for offset in range(depth)],
    }
    result = {}
    for side, values in profiles.items():
        values = np.asarray(values)
        deltas = np.linalg.norm(np.diff(values, axis=0), axis=1)
        transitions = [(index, float(value)) for index, value in enumerate(deltas) if value >= 25]
        luma = values @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
        highlight_bands = []
        for index in range(1, len(luma) - 1):
            neighbor_luma = max(float(luma[index - 1]), float(luma[index + 1]))
            contrast = float(luma[index]) - neighbor_luma
            if contrast >= 20 and luma[index] >= luma[index - 1] and luma[index] >= luma[index + 1]:
                highlight_bands.append({
                    "offset_px": index,
                    "peak_luma": round(float(luma[index]), 1),
                    "darker_adjacent_luma": round(neighbor_luma, 1),
                    "minimum_adjacent_contrast": round(contrast, 1),
                })
        result[side] = {
            "transitions_ge_25_rgb": len(transitions),
            "max_adjacent_band_rgb_delta": round(float(deltas.max()), 1) if deltas.size else 0.0,
            "strongest_transition_offset_px": int(deltas.argmax()) if deltas.size else None,
            "highlight_bands_with_darker_adjacent_strips": highlight_bands,
        }
    return {"status": "measured", "edge_profile_depth_px": depth,
            "rgb_delta_threshold": 25, "sides": result}

def _caption_regions(image: Image.Image):
    regions = [("whole", image)]
    # Compare overlapping panels for wide and landscape hero regions. The overlap
    # helps distinguish a coherent single subject from unrelated banner panels.
    if image.width >= 700 and image.width / max(1, image.height) >= 1.5:
        regions.extend([
            ("left_panel", image.crop((0, 0, min(image.width, int(image.width * .62)), image.height))),
            ("right_panel", image.crop((max(0, int(image.width * .38)), 0, image.width, image.height))),
        ])
    return regions


def collect_local_design_visual_evidence(screenshot_dir: Path, packet: dict,
                                         captioner: Callable[[Image.Image], str] | None = None) -> dict:
    """Describe header/navigation/logo crops locally and return text only.

    Crop pixels are kept beside the capture for human review. The returned
    record contains OCR, optional local captions, geometry and simple CV
    descriptors; callers may place those strings in a text-only NIM packet.
    """
    screenshots = Path(screenshot_dir)
    dom = (packet or {}).get("browser_dom_ground_truth") or {}
    records = []
    for viewport in ("desktop", "mobile"):
        shot_path = screenshots / f"{viewport}_top.jpg"
        if not shot_path.is_file():
            continue
        snapshot = dom.get(viewport) or {}
        with Image.open(shot_path) as source:
            frame = source.convert("RGB")
        vw, vh = frame.size
        capture = snapshot.get("capture_viewport") or snapshot.get("viewport") or {}
        layout = snapshot.get("layout_viewport") or snapshot.get("viewport") or capture
        layout_w = max(1, int(layout.get("width") or vw))
        layout_h = max(1, int(layout.get("height") or vh))
        scale_x, scale_y = vw / layout_w, vh / layout_h
        regions = []
        for nav_index, nav in enumerate(snapshot.get("navs") or []):
            nav_box = nav.get("box") or {}
            if not nav_box:
                nav_box = nav.get("bounds") or {}
            if nav_box:
                regions.append((f"{viewport} navigation", nav_box))
        if not regions:
            nav_boxes = [
                link.get("box") or {} for nav in (snapshot.get("navigation_inventory") or [])
                for link in (nav.get("items") or []) if link.get("visible")
            ]
            nav_boxes = [box for box in nav_boxes if box]
            if nav_boxes:
                x0 = min(int(box.get("x") or 0) for box in nav_boxes)
                y0 = min(int(box.get("y") or 0) for box in nav_boxes)
                x1 = max(int(box.get("x") or 0) + int(box.get("width") or 0) for box in nav_boxes)
                y1 = max(int(box.get("y") or 0) + int(box.get("height") or 0) for box in nav_boxes)
                regions.append((f"{viewport} navigation", {"x":x0,"y":y0,"width":x1-x0,"height":y1-y0}))
        for image in snapshot.get("images") or []:
            label = (str(image.get("alt") or "") + " " + str(image.get("src") or "")).casefold()
            if not re.search(r"\b(logo|brand)\b|logo", label):
                continue
            box = image.get("rendered") or image.get("box") or {}
            if int(box.get("y") or 0) < layout_h * 0.35 and int(box.get("width") or 0) >= 60:
                regions.append((f"{viewport} brand/logo", box))
        for label, layout_box in regions:
            x0 = max(0, int(round(int(layout_box.get("x") or 0) * scale_x)))
            y0 = max(0, int(round(int(layout_box.get("y") or 0) * scale_y)))
            x1 = min(vw, int(round((int(layout_box.get("x") or 0) + int(layout_box.get("width") or 0)) * scale_x)))
            y1 = min(vh, int(round((int(layout_box.get("y") or 0) + int(layout_box.get("height") or 0)) * scale_y)))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = frame.crop((x0, y0, x1, y1))
            crop_dir = screenshots / "design-freshness-local-evidence"
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_name = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-") + ".jpg"
            crop_path = crop_dir / crop_name
            crop.save(crop_path, format="JPEG", quality=92, optimize=True)
            ocr = _ocr_crop(crop)
            pixels = np.asarray(crop.convert("RGB"), dtype=np.uint8)
            gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 80, 160)
            caption = ""
            caption_status = "unavailable"
            caption_error = None
            if captioner is not None:
                try:
                    caption = str(captioner(crop) or "").strip()[:500]
                    caption_status = "complete" if caption else "empty"
                except Exception as exc:
                    failure = _captioner_error_record(exc, "design_region_caption")
                    caption_status = "error"
                    caption_error = failure
            records.append({
                "area": label,
                "capture_box_px": {"x":x0,"y":y0,"width":x1-x0,"height":y1-y0},
                "crop_dimensions_px": {"width":crop.width,"height":crop.height},
                "crop_file": str(crop_path.relative_to(screenshots)),
                "crop_sha256": hashlib.sha256(crop_path.read_bytes()).hexdigest(),
                "ocr_text": ocr.get("text") or "",
                "ocr_status": ocr.get("status"),
                "local_caption": caption,
                "caption_status": caption_status,
                "caption_error": caption_error,
                "cv_measurements": {
                    "mean_rgb": [round(float(value), 1) for value in pixels.mean(axis=(0, 1))],
                    "stddev_rgb": [round(float(value), 1) for value in pixels.std(axis=(0, 1))],
                    "edge_pixel_percent": round(float(np.count_nonzero(edges) * 100 / max(1, edges.size)), 2),
                    "perimeter_band_profile": _perimeter_band_profile(pixels),
                },
            })
    return {
        "status": "complete" if records else "unavailable",
        "regions": records,
        "execution": "local_cpu",
        "image_bytes_sent_to_nim": False,
        "interpretation_limit": "OCR, captions and CV values are observations; they do not assign design age or severity.",
    }


def has_quoted_caption_evidence(hero_evidence: dict, evidence_note: str) -> bool:
    """Require a verbatim local caption in a focused hero-relevance evidence note.

    The collector's canonical schema uses images[].captions[].caption. The
    captions_by_region form is accepted only for compatibility with older
    stored evidence packets.
    """
    note = str(evidence_note or "").casefold()
    if not note:
        return False
    for image in (hero_evidence or {}).get("images") or []:
        captions = image.get("captions") or image.get("captions_by_region") or []
        for item in captions:
            caption = str(item.get("caption") or "").strip()
            if caption and caption.casefold() in note:
                return True
    return False

def build_hero_factor_assessment(hero_visual_evidence: dict,
                                 image_evidence_review: dict) -> dict:
    """Validate observable hero presence/relevance from local OCR and caption evidence.

    This does not classify stock-photo provenance or aesthetic quality. It only
    resolves the observable presence/relevance questions when both desktop and
    mobile evidence are complete and independently correlated with page context.
    """
    visual = hero_visual_evidence or {}
    review = (image_evidence_review or {}).get("hero_imagery") or {}
    if visual.get("status") != "captioned":
        return {"status": "insufficient", "reason": "hero_not_fully_captioned"}
    sources = {str(item.get("viewport")): item for item in visual.get("images") or []}
    measured = review.get("by_viewport") or {}
    evidence = {}
    for viewport in ("desktop", "mobile"):
        source = sources.get(viewport) or {}
        row = measured.get(viewport) or {}
        captions = [item for item in source.get("captions") or []
                    if item.get("status") == "complete" and str(item.get("caption") or "").strip()]
        whole = next((item for item in captions if item.get("region") == "whole"), None)
        relevance = row.get("service_relevance_evidence") or {}
        matched = relevance.get("matched_context_terms") or []
        area = row.get("rendered_area_percent_of_viewport")
        if (source.get("capture_status") != "complete"
                or source.get("caption_status") != "complete"
                or row.get("status") != "observed"
                or not whole
                or row.get("ocr_status") != "complete"
                or not isinstance(area, (int, float)) or area < 4
                or relevance.get("state") != "service_context_alignment_detected"
                or not matched):
            return {"status": "insufficient", "reason": "desktop_mobile_evidence_not_conclusive",
                    "viewport": viewport}
        evidence[viewport] = {
            "caption": str(whole.get("caption")).strip(),
            "rendered_area_percent": area,
            "ocr_word_box_area_percent": row.get("ocr_word_box_area_percent"),
            "matched_context_terms": list(matched),
        }
    return {
        "status": "assessed", "severity": "none",
        "basis": "current_run_desktop_mobile_caption_ocr_dom_context",
        "supporting_viewports": evidence,
        "evidence": (
            "Current-run desktop and mobile hero regions were both rendered, locally captioned, "
            "OCR-processed, and measured against the page's service context. "
            f'Desktop caption: "{evidence["desktop"]["caption"]}" '
            f'(rendered area {evidence["desktop"]["rendered_area_percent"]}% of viewport; '
            f'OCR word-box coverage {evidence["desktop"]["ocr_word_box_area_percent"]}%). '
            f'Mobile caption: "{evidence["mobile"]["caption"]}" '
            f'(rendered area {evidence["mobile"]["rendered_area_percent"]}% of viewport; '
            f'OCR word-box coverage {evidence["mobile"]["ocr_word_box_area_percent"]}%). '
            "Both captions have measured lexical alignment with visible business/service terms. "
            "This supports hero presence and relevance only; stock-photo provenance and aesthetic "
            "quality are not inferred from OCR/DOM/captions."
        ),
    }


def classify_hero_composition_from_captions(hero_visual_evidence: dict) -> dict:
    """Resolve only clear non-fragmentation from paired, specific desktop panel captions.

    A lexical match is conservative evidence of a shared subject. Low overlap is
    never treated as proof of fragmentation because captions can describe
    complementary parts of a scene using different words.
    """
    import re
    images = [item for item in (hero_visual_evidence or {}).get("images", [])
              if item.get("viewport") == "desktop"]
    desktop = next(iter(images), {})
    captions = {str(item.get("region")): str(item.get("caption") or "").strip()
                for item in desktop.get("captions", [])
                if item.get("status") == "complete" and str(item.get("caption") or "").strip()}
    left, right = captions.get("left_panel", ""), captions.get("right_panel", "")
    if not left or not right:
        return {"status": "not_visible", "reason": "paired_desktop_panel_captions_unavailable"}
    stop = {"a", "an", "the", "and", "or", "with", "of", "in", "on", "at", "by",
            "to", "for", "from", "is", "are", "this", "that", "image", "photo",
            "picture", "view", "showing", "shows", "scene", "area", "background"}
    def terms(value):
        return {word for word in re.findall(r"[a-z]{3,}", value.casefold()) if word not in stop}
    left_terms, right_terms = terms(left), terms(right)
    shared = sorted(left_terms & right_terms)
    if len(left_terms) < 3 or len(right_terms) < 3:
        return {"status": "not_visible", "reason": "panel_captions_too_vague",
                "left_caption": left, "right_caption": right,
                "left_terms": sorted(left_terms), "right_terms": sorted(right_terms)}
    # A single shared, concrete scene anchor can be stronger evidence than two
    # generic lexical overlaps. This controlled vocabulary excludes adjectives
    # such as "stone" and generic terms such as "outdoor" or "background".
    concrete_scene_anchors = {
        "pool", "patio", "house", "home", "building", "garden", "yard", "lawn",
        "driveway", "roof", "deck", "porch", "fence", "wall", "fireplace",
        "room", "kitchen", "bathroom", "vehicle", "car", "truck", "tree", "plant",
        "flower", "furniture", "chair", "table", "sofa", "couch", "bed", "window",
        "door", "garage", "walkway", "path", "road", "sidewalk", "steps", "stairs",
    }
    shared_anchors = sorted(set(shared) & concrete_scene_anchors)
    if shared_anchors:
        return {"status": "no", "basis": "paired_panel_caption_concrete_scene_anchor",
                "shared_subject_terms": shared_anchors, "shared_lexical_terms": shared,
                "left_terms": sorted(left_terms), "right_terms": sorted(right_terms),
                "left_caption": left, "right_caption": right,
                "evidence": (f'Desktop left-panel caption: "{left}". Desktop right-panel caption: '
                             f'"{right}". Both independently identify the same concrete scene '
                             f'anchor ({", ".join(shared_anchors)}). This supports one coherent/'
                             "complementary hero scene; it does not infer stock-photo provenance "
                             "or image quality.")}
    return {"status": "not_visible", "reason": "panel_captions_do_not_establish_shared_concrete_scene_anchor",
            "left_caption": left, "right_caption": right,
            "left_terms": sorted(left_terms), "right_terms": sorted(right_terms),
            "shared_lexical_terms": shared}


def classify_image_text_obstruction(hero_visual_evidence: dict,
                                    browser_dom_ground_truth: dict,
                                    minimum_fields: int = 3) -> dict:
    """Resolve the form-overlay cue against each captured hero and its DOM.

    The cue requires at least three visible text-entry fields on the same hero.
    Canonical hero boxes include CSS backgrounds, which may be absent from the
    separate image-region CV list.
    """
    if (hero_visual_evidence or {}).get("status") != "captioned":
        return {"status": "not_visible", "reason": "hero_capture_not_complete"}
    images = {
        str(item.get("viewport")): item
        for item in (hero_visual_evidence or {}).get("images") or []
        if isinstance(item, dict) and item.get("viewport") in {"desktop", "mobile"}
    }
    snapshots = browser_dom_ground_truth or {}
    observations, incomplete = [], []
    for viewport in ("desktop", "mobile"):
        image = images.get(viewport)
        snapshot = snapshots.get(viewport) if isinstance(snapshots, dict) else None
        if (not image or image.get("capture_status") != "complete"
                or not isinstance(snapshot, dict) or not isinstance(snapshot.get("links"), list)):
            incomplete.append(viewport)
            continue
        box = image.get("box") or image.get("layout_box") or {}
        hx, hy, hw, hh = [float(box.get(key) or 0) for key in ("x", "y", "width", "height")]
        if hw <= 0 or hh <= 0:
            incomplete.append(viewport)
            continue
        fields = []
        for element in snapshot.get("links") or []:
            if not isinstance(element, dict):
                continue
            tag = str(element.get("tag") or "").upper()
            if tag not in {"INPUT", "TEXTAREA", "SELECT"}:
                continue
            if str(element.get("type") or "").casefold() == "hidden":
                continue
            field = element.get("box") or {}
            x, y, width, height = [float(field.get(key) or 0)
                                   for key in ("x", "y", "width", "height")]
            intersection = max(0.0, min(x + width, hx + hw) - max(x, hx)) * max(
                0.0, min(y + height, hy + hh) - max(y, hy))
            if width > 0 and height > 0 and intersection > 0:
                fields.append({"tag": tag, "type": str(element.get("type") or ""),
                               "box": {"x": x, "y": y, "width": width, "height": height}})
        observations.append({"viewport": viewport, "hero_kind": image.get("kind"),
                             "hero_box": {"x": hx, "y": hy, "width": hw, "height": hh},
                             "intersecting_text_entry_field_count": len(fields), "fields": fields})
    if any(item["intersecting_text_entry_field_count"] >= minimum_fields for item in observations):
        status, reason = "yes", "three_or_more_text_entry_fields_intersect_hero"
    elif incomplete:
        return {"status": "not_visible", "reason": "same_viewport_hero_or_dom_evidence_incomplete",
                "minimum_fields": minimum_fields, "observations": observations,
                "incomplete_viewports": incomplete}
    else:
        status, reason = "no", "no_captured_hero_intersects_three_text_entry_fields"
    return {"status": status, "reason": reason, "minimum_fields": minimum_fields,
            "observations": observations, "incomplete_viewports": incomplete}


def collect_hero_visual_evidence(screenshot_dir: Path, packet: dict, business_name: str,
                                 captioner: Callable[[Image.Image], str] | None = None) -> dict:
    """Find first-viewport hero media, crop it locally, and convert pixels to text."""
    screenshots = Path(screenshot_dir)
    dom = packet.get("browser_dom_ground_truth") or {}
    candidates = []
    for viewport in ("desktop", "mobile"):
        snapshot = dom.get(viewport) or {}
        vp = snapshot.get("capture_viewport") or snapshot.get("viewport") or {}
        layout_vp = snapshot.get("layout_viewport") or snapshot.get("viewport") or vp
        shot_path = screenshots / f"{viewport}_top.jpg"
        if shot_path.is_file():
            with Image.open(shot_path) as shot_meta:
                vw, vh = shot_meta.size
        else:
            vw = int(vp.get("width") or (1440 if viewport == "desktop" else 390))
            vh = int(vp.get("height") or (900 if viewport == "desktop" else 844))
        layout_w = max(1, int(layout_vp.get("width") or vw))
        layout_h = max(1, int(layout_vp.get("height") or vh))
        scale_x, scale_y = vw / layout_w, vh / layout_h
        for kind, items, key in (("img", snapshot.get("images") or [], "rendered"),
                                 ("css_background", snapshot.get("css_background_images") or [], "box")):
            for index, item in enumerate(items):
                layout_box = _box(item, key)
                b = {k: int(round(layout_box[k] * (scale_x if k in ("x", "width") else scale_y)))
                     for k in ("x", "y", "width", "height")}
                visible_h = max(0, min(b["y"] + b["height"], vh) - max(0, b["y"]))
                visible_w = max(0, min(b["x"] + b["width"], vw) - max(0, b["x"]))
                area_pct = 100 * visible_w * visible_h / max(1, vw * vh)
                if b["y"] >= vh or area_pct < 4 or b["width"] < 24 or b["height"] < 24:
                    continue
                background = str(item.get("backgroundImage") or "")
                source = str(item.get("src") or item.get("url") or "")
                if not source and "url(" in background:
                    source = background.split("url(", 1)[1].split(")", 1)[0].strip().strip("\\\"'")

                class_name = str(item.get("className") or "")
                priority = 2 if "cycle-slide-active" in class_name else 1 if "slides_" in source else 0
                candidates.append({"viewport": viewport, "kind": kind, "index": index, "box": b,
                    "layout_box": layout_box, "coordinate_scale": {"x": round(scale_x, 6), "y": round(scale_y, 6)},
                    "selection_priority": priority,
                    "area_percent": round(area_pct, 2), "src": source[:300],
                    "alt": str(item.get("alt") or "")[:180],
                    "natural_dimensions_px": {"width": int(item.get("naturalWidth") or 0),
                                              "height": int(item.get("naturalHeight") or 0)},
                    "source_load_state": ("loaded" if kind == "img" and int(item.get("naturalWidth") or 0) > 0 and int(item.get("naturalHeight") or 0) > 0 else "broken_or_unavailable" if kind == "img" else "css_background_not_individually_load_verified")})
    candidates.sort(key=lambda x: (x["viewport"] != "desktop",
                                   -x.get("selection_priority", 0), -x["area_percent"]))
    if not candidates:
        local_design_regions = collect_local_design_visual_evidence(
            screenshots, packet, captioner=captioner
        )
        return {"status": "no_hero_media_detected", "business_name": business_name,
                "candidate_count": 0, "images": [],
                "local_design_visual_evidence": local_design_regions,
                "transport_invariant": "No screenshot or image bytes are sent to NIM."}
    # Caption only the largest rendered hero per viewport. This avoids spending
    # inference time on small badges/icons while retaining responsive crop evidence.
    selected = []
    for viewport in ("desktop", "mobile"):
        match = next((x for x in candidates if x["viewport"] == viewport), None)
        if match:
            selected.append(match)
    model = captioner
    captioner_status = "injected_test_captioner" if model else "not_loaded"
    initialization_attempted = model is not None
    captioner_failure = None
    results = []
    crop_dir = screenshots / "hero-image-text-evidence"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for number, candidate in enumerate(selected, 1):
        viewport = candidate["viewport"]
        if candidate.get("kind") == "img" and candidate.get("source_load_state") == "broken_or_unavailable":
            candidate["capture_status"] = "source_not_loaded"
            candidate["caption_status"] = "not_attempted_broken_source"
            results.append(candidate)
            continue
        shot_path = screenshots / f"{viewport}_top.jpg"
        if not shot_path.is_file():
            candidate["capture_status"] = "top_screenshot_missing"
            results.append(candidate)
            continue
        with Image.open(shot_path) as shot:
            frame = shot.convert("RGB")
            b = candidate["box"]
            x0, y0 = max(0, b["x"]), max(0, b["y"])
            x1, y1 = min(frame.width, b["x"] + b["width"]), min(frame.height, b["y"] + b["height"])
            if x1 - x0 < 24 or y1 - y0 < 24:
                candidate["capture_status"] = "hero_crop_outside_screenshot"
                results.append(candidate)
                continue
            hero = frame.crop((x0, y0, x1, y1))
        crop_name = f"hero-{number}-{viewport}.jpg"
        hero_path = crop_dir / crop_name
        hero.save(hero_path, format="JPEG", quality=92, optimize=True)
        candidate["crop_file"] = str(hero_path.relative_to(screenshots))
        candidate["rendered_crop_dimensions_px"] = {"width": hero.width, "height": hero.height}
        candidate["ocr"] = _ocr_crop(hero)
        if model is None and not initialization_attempted:
            initialization_attempted = True
            try:
                model = LocalBlipCaptioner()
                captioner_status = "loaded"
            except Exception as exc:
                captioner_status = "unavailable"
                captioner_failure = _captioner_error_record(exc, "captioner_initialization")
                candidate["caption_error"] = captioner_failure
        captions = []
        if model is not None:
            for region_name, region_image in _caption_regions(hero):
                try:
                    caption = str(model(region_image) or "").strip()
                    captions.append({"region": region_name, "caption": caption[:500],
                                     "status": "complete" if caption else "empty"})
                except Exception as exc:
                    failure = _captioner_error_record(exc, "caption_inference")
                    captioner_failure = captioner_failure or failure
                    captions.append({"region": region_name, "caption": "", "status": "error",
                                     "error_type": failure["error_type"],
                                     "error_stage": failure["stage"],
                                     "error_message": failure["message"]})
        successes = sum(1 for x in captions if x["status"] == "complete")
        candidate["captions"] = captions
        if model is None and captioner_failure:
            candidate["captions"] = []
            candidate["caption_error"] = captioner_failure
        candidate["caption_status"] = ("complete" if successes == len(captions) and successes else
                                       "partial" if successes else "unavailable")
        candidate["caption_model"] = MODEL_ID if model is not None and captioner is None else "injected_test_captioner" if captioner else None
        candidate["capture_status"] = "complete"
        results.append(candidate)
    completed = [x for x in results if x.get("capture_status") == "complete"]
    broken_hero = [x for x in results if x.get("capture_status") == "source_not_loaded"]
    captions_ok = any(x.get("caption_status") in {"complete", "partial"} for x in completed)
    text_lines = [
        f"{x['viewport']} {x['kind']} hero ({x['area_percent']}% of viewport); "
        f"alt={x.get('alt') or '[none]'}; source={x.get('src') or '[inline/unknown]'}; "
        f"OCR={x.get('ocr', {}).get('text') or '[no legible embedded text]'}; "
        f"OCR_word_box_area_percent={x.get('ocr', {}).get('word_box_area_percent')}; captions=" +
        __import__("json").dumps(x.get("captions") or [], ensure_ascii=False)
        for x in completed
    ]
    status = "captioned" if captions_ok else "broken_hero_media" if broken_hero and not completed else "captions_incomplete" if completed else "capture_incomplete"
    local_design_regions = collect_local_design_visual_evidence(
        screenshots, packet, captioner=model
    )
    return {"status": status,
        "business_name": business_name, "candidate_count": len(candidates), "images": results,
        "local_design_visual_evidence": local_design_regions,
        "broken_hero_media": [{"viewport": x["viewport"], "src": x.get("src"), "alt": x.get("alt"), "natural_dimensions_px": x.get("natural_dimensions_px")} for x in broken_hero],
        "text_evidence": "\n".join(text_lines)[:7000],
        "captioner": {"model": MODEL_ID, "status": captioner_status, "execution": "local_cpu",
                      "failure": captioner_failure,
                      "image_bytes_sent_to_nim": False},
        "transport_invariant": "Rendered image crops are analyzed locally; only captions, OCR, and geometry are placed in the NIM text request."}
