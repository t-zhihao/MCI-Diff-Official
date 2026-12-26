"""Linguistic Compass. Prompt utilities can be imported without PyTorch."""
from importlib import import_module

from .prompts import (
    BIOMARKER_ALIASES, FREESURFER_INSTRUCTION_HEADER, FREESURFER_INSTRUCTION_TEMPLATE,
    PLAUSIBILITY_EVALUATION_TEMPLATE, build_freesurfer_instruction, build_freesurfer_prompt,
    build_plausibility_prompt, format_freesurfer_output, format_plausibility_response,
    parse_freesurfer_output, parse_plausibility_response,
)

_LAZY = {
    "adapter": ("FeatureQuantizationAdapter",),
    "backends": ("BaseClinicalCompass", "CompassDatasetBuilder", "PlausibilityScoreResult",
                 "LocalSurrogateCompass", "HuggingFaceLoRACompass", "OpenAICompatibleCompass",
                 "create_compass_backend"),
    "sampler": ("SamplingConfig", "SamplingOutput", "LLMGuidedAutoregressiveSampler",
                "summarize_score_distribution", "evaluate_biomarker_mae_and_stability"),
}

__all__ = [
    "BIOMARKER_ALIASES", "FREESURFER_INSTRUCTION_HEADER", "FREESURFER_INSTRUCTION_TEMPLATE",
    "PLAUSIBILITY_EVALUATION_TEMPLATE", "build_freesurfer_instruction", "build_freesurfer_prompt",
    "build_plausibility_prompt", "format_freesurfer_output", "format_plausibility_response",
    "parse_freesurfer_output", "parse_plausibility_response",
    *(name for names in _LAZY.values() for name in names),
]


def __getattr__(name):
    for module, names in _LAZY.items():
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
