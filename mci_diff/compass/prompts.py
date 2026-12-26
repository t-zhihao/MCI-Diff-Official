"""Paper prompts and stdlib-only parsing of generated FreeSurfer reports."""
from __future__ import annotations

import json
import math
import re
from typing import Mapping, Optional, Sequence

from mci_diff.constants import FREESURFER_BIOMARKERS

FREESURFER_INSTRUCTION_HEADER = """Extract the following FreeSurfer measurements from the sMRI features and present them in a table-like format:
- Left Hippocampus Volume (lh_hippocampus_vol) - Right Hippocampus Volume (rh_hippocampus_vol)
- Left Entorhinal Cortex Volume (lh_entorhinal_vol) - Right Entorhinal Cortex Volume (rh_entorhinal_vol)
- Average Cortical Thickness (avg_cortical_thickness) - Lateral Ventricle Volume (lateral_ventricle_vol)"""

FREESURFER_INSTRUCTION_TEMPLATE = "Instruction: {instruction}\nInput: {feature_str}\nOutput:\n"

PLAUSIBILITY_EVALUATION_TEMPLATE = """Analyze FreeSurfer changes given sMRI features:
1. Predict FreeSurfer measurements from {prev_label_lower} and {step_label} sMRI features using:
'{instruction_template}'
2. Evaluate the plausibility of the {step_label} changes, considering MCI progression (hippocampal and entorhinal atrophy, cortical thinning, and ventricular enlargement). Rate plausibility (1-5, 5=best) with justification.
Input:
{prev_label} sMRI: {prev_feature_str}
{step_label} sMRI: {cand_feature_str}
Output:
{prev_label} FreeSurfer: [Format]
{step_label} FreeSurfer: [Format]
Plausibility: [Rating]
Justification: [Justification]"""

BIOMARKER_ALIASES = {
    "lh_hippocampus_vol": ("Left Hippocampus Volume", "Left Hippocampal Volume"),
    "rh_hippocampus_vol": ("Right Hippocampus Volume", "Right Hippocampal Volume"),
    "lh_entorhinal_vol": ("Left Entorhinal Cortex Volume", "Left Entorhinal Volume"),
    "rh_entorhinal_vol": ("Right Entorhinal Cortex Volume", "Right Entorhinal Volume"),
    "avg_cortical_thickness": ("Average Cortical Thickness", "Cortical Thickness"),
    "lateral_ventricle_vol": ("Lateral Ventricle Volume", "Lateral Ventricular Volume"),
}


def build_freesurfer_instruction() -> str:
    return FREESURFER_INSTRUCTION_HEADER


def build_freesurfer_prompt(feature_str: str, output_str: Optional[str] = None) -> str:
    return FREESURFER_INSTRUCTION_TEMPLATE.format(
        instruction=build_freesurfer_instruction(), feature_str=feature_str
    ) + (output_str or "")


def build_plausibility_prompt(prev_feature_str: str, cand_feature_str: str,
                              step_months: int = 6,
                              prev_biomarkers: Optional[Mapping[str, float]] = None,
                              prev_label: str = "Baseline") -> str:
    if prev_biomarkers:
        prev_feature_str += f"\n{prev_label} FreeSurfer: {format_freesurfer_output(prev_biomarkers)}"
    return PLAUSIBILITY_EVALUATION_TEMPLATE.format(
        prev_label=prev_label, prev_label_lower=prev_label.lower(),
        step_label=f"{step_months}-month", instruction_template=build_freesurfer_instruction(),
        prev_feature_str=prev_feature_str, cand_feature_str=cand_feature_str,
    )


def format_freesurfer_output(biomarkers: Mapping[str, float] | Sequence[float]) -> str:
    keys = FREESURFER_BIOMARKERS
    if isinstance(biomarkers, Mapping):
        pairs = ((key, biomarkers[key]) for key in keys if key in biomarkers)
    else:
        if hasattr(biomarkers, "tolist"):
            biomarkers = biomarkers.tolist()
        pairs = zip(keys, biomarkers, strict=True)
    return ", ".join(f"{key}: {float(value):.{2 if key.endswith('thickness') else 1}f}"
                     for key, value in pairs)


def format_plausibility_response(prev_biomarkers, cand_biomarkers, rating: int,
                                 justification: str, step_months: int = 6,
                                 prev_label: str = "Baseline") -> str:
    return (f"{prev_label} FreeSurfer: {format_freesurfer_output(prev_biomarkers)}\n"
            f"{step_months}-month FreeSurfer: {format_freesurfer_output(cand_biomarkers)}\n"
            f"Plausibility: {rating}\nJustification: {justification}")


_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:[eE][+-]?\d+)?"
_PATTERNS = {
    key: re.compile(r"\b(?:" + "|".join(map(re.escape, (key, *aliases))) +
                    r")\b(?:\s*\([^)]*\))?[\s`*\"']*(?:[:=|：]|\s+-\s+|\bis\b)"
                    r"[\s`*\"']*(" + _NUMBER + ")", re.I)
    for key, aliases in BIOMARKER_ALIASES.items()
}


def parse_freesurfer_output(text: str, defaults: Optional[Mapping[str, float]] = None) -> dict[str, float]:
    result = {k: float(v) for k, v in (defaults or {}).items() if k in _PATTERNS}
    for key, pattern in _PATTERNS.items():
        for match in pattern.finditer(text):
            value = float(match[1].replace(",", ""))
            if math.isfinite(value):
                result[key] = value
    return result


_RATING = re.compile(r"\b(?:plausibility(?:[ _-]+(?:rating|score))?|rating|score)\b"
                     r"[\s`*\"':=|：\[]*([-+]?\d+)", re.I)
_REASON = re.compile(r"\b(?:justification|rationale|reason)\b[\s`*\"':=|：]*(.*)", re.I | re.S)
_SECTION = re.compile(
    r"\b(?P<label>baseline|previous|candidate|predicted|follow[ _-]?up|\d+[ _-]?months?)"
    r"(?:[ _-]+(?:freesurfer|biomarkers|measurements))*[\s`*\"']*[:=：]", re.I)


def parse_plausibility_response(text: str, defaults: Optional[Mapping[str, float]] = None
                                ) -> tuple[int, str, dict[str, float]]:
    rating_match = _RATING.search(text)
    rating = max(1, min(5, int(rating_match[1]))) if rating_match else 3
    reason = _REASON.search(text)
    justification = reason[1].strip().strip('"') if reason else ""
    try:
        obj = json.loads(text.strip().removeprefix("```json").strip("` \n"))
    except ValueError:
        obj = None
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() in ("justification", "rationale", "reason"):
                justification = str(value)
    # Restrict extraction to the candidate so a missing value can't leak from baseline.
    body = text[:reason.start()] if reason and not isinstance(obj, dict) else text
    sections = list(_SECTION.finditer(body))
    for i in reversed(range(len(sections))):
        section = sections[i]
        if section["label"].lower() not in ("baseline", "previous"):
            end = sections[i + 1].start() if i + 1 < len(sections) else len(body)
            body = body[section.end():end]
            break
    else:
        if sections:
            body = ""
    return rating, justification, parse_freesurfer_output(body, defaults)
