"""Keep assessment-owned modules pinned to this checkout across evaluator path changes."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path


LOCAL_MODULES = (
    "nim_visual_cue_calibration",
    "nim_visual_cue_calibration_v9",
    "nim_visual_cue_calibration_v10",
    "nim_ocr_text_rubric_v1",
    "evidence_cue_sufficiency_audit",
    "merged_cue_registry",
    "nim_text_evidence_adapter",
)


def configure_assessment_imports(evaluator_tools_dir: str | Path) -> None:
    """Preload branch-owned modules, then give the pinned evaluator precedence."""
    local_tools = Path(__file__).resolve().parent
    evaluator_tools = Path(evaluator_tools_dir).resolve()
    if not evaluator_tools.is_dir():
        raise RuntimeError(f"Pinned evaluator tools directory is missing: {evaluator_tools}")

    for entry in (str(local_tools), str(evaluator_tools)):
        while entry in sys.path:
            sys.path.remove(entry)
    # Pin the evaluator-owned scorer before importing branch modules. A branch
    # module may import visual_factor_scoring transitively during initialization.
    sys.path.insert(0, str(evaluator_tools))
    cached_scorer = sys.modules.get("visual_factor_scoring")
    if cached_scorer is not None:
        cached_path = Path(cached_scorer.__file__).resolve()
        if cached_path.parent != evaluator_tools:
            del sys.modules["visual_factor_scoring"]
    scorer = importlib.import_module("visual_factor_scoring")
    scorer_path = Path(scorer.__file__).resolve()
    if scorer_path != evaluator_tools / "visual_factor_scoring.py":
        raise RuntimeError(
            "visual_factor_scoring resolved outside the pinned evaluator tools directory: "
            f"{scorer_path}"
        )
    if getattr(scorer, "ASSESSMENT_VERSION", None) != "fixed-factors-v25":
        raise RuntimeError(
            "Unexpected scoring contract from pinned evaluator: "
            f"{getattr(scorer, 'ASSESSMENT_VERSION', None)}"
        )

    # Branch-owned modules must resolve from this checkout; the scorer remains
    # cached from the pinned evaluator even while local tools take precedence.
    sys.path.insert(0, str(local_tools))
    loaded = {name: importlib.import_module(name) for name in LOCAL_MODULES}
    for name, module in loaded.items():
        module_path = Path(module.__file__).resolve()
        if module_path.parent != local_tools:
            raise RuntimeError(
                f"{name} resolved outside the active branch tools directory: {module_path}"
            )

    # The evaluator wins for scoring modules, after branch-owned dependencies
    # have been resolved and cached.
    sys.path.insert(0, str(evaluator_tools))
