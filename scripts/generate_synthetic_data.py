#!/usr/bin/env python3
"""Generate raw-format synthetic ADNI-1, ADNI-2, and AIBL cohorts for MCI-Diff.

Produces realistic raw directory layouts matching ADNI/AIBL conventions:
- metadata.csv (with intentional messy QC edge cases when enabled)
- FreeSurfer 7.4.1 stats directories (aseg.stats, lh.aparc.stats, rh.aparc.stats)
- Coupled 3D sMRI phantom volumes (.nii.gz if nibabel is available, else .npy)
- synthetic_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mci_diff.constants import PAPER_DEMOGRAPHICS
from mci_diff.data.synthetic import SyntheticCohortGenerator, SyntheticConfig


def _load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_synthetic_config(
    cfg: dict[str, Any] | None = None,
    *,
    scale: str | None = None,
    seed: int | None = None,
    volume_shape: tuple[int, int, int] | None = None,
    feature_dim: int | None = None,
    volume_format: str = "auto",
    generate_volumes: bool = True,
    generate_freesurfer_stats: bool = True,
    inject_messy_cases: bool | None = None,
) -> SyntheticConfig:
    """Build a SyntheticConfig from YAML config plus optional CLI overrides."""
    cfg = cfg or {}
    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    syn_cfg = data_cfg.get("synthetic", {})
    hfcn_cfg = cfg.get("hfcn", {})

    cohort_counts: dict[str, dict[str, int]] | None = None
    if scale is None and any(
        k in syn_cfg
        for k in ("adni1_pmci", "adni1_smci", "adni2_pmci", "adni2_smci", "aibl_pmci", "aibl_smci")
    ):
        cohort_counts = {
            "ADNI-1": {
                "pMCI": int(syn_cfg.get("adni1_pmci", 24)),
                "sMCI": int(syn_cfg.get("adni1_smci", 36)),
            },
            "ADNI-2": {
                "pMCI": int(syn_cfg.get("adni2_pmci", 12)),
                "sMCI": int(syn_cfg.get("adni2_smci", 28)),
            },
            "AIBL": {
                "pMCI": int(syn_cfg.get("aibl_pmci", 8)),
                "sMCI": int(syn_cfg.get("aibl_smci", 16)),
            },
        }

    resolved_shape = tuple(volume_shape or syn_cfg.get("volume_shape", (32, 32, 32)))
    resolved_seed = int(seed if seed is not None else exp_cfg.get("seed", 42))
    resolved_dim = int(feature_dim if feature_dim is not None else hfcn_cfg.get("feature_dim", 64))
    resolved_messy = (
        bool(inject_messy_cases)
        if inject_messy_cases is not None
        else bool(syn_cfg.get("inject_messy_rows", True))
    )

    return SyntheticConfig(
        scale=scale or "compact",
        cohort_counts=cohort_counts,
        seed=resolved_seed,
        volume_shape=(int(resolved_shape[0]), int(resolved_shape[1]), int(resolved_shape[2])),
        feature_dim=resolved_dim,
        generate_volumes=generate_volumes,
        generate_freesurfer_stats=generate_freesurfer_stats,
        volume_format=volume_format,
        inject_messy_cases=resolved_messy,
    )


def generate_synthetic_data(
    output_dir: str | Path,
    syn_config: SyntheticConfig,
    cohorts: list[str] | None = None,
) -> dict[str, Any]:
    """Generate one or all synthetic cohorts under output_dir."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    generator = SyntheticCohortGenerator(syn_config)

    if not cohorts or set(cohorts) == set(PAPER_DEMOGRAPHICS.keys()):
        return generator.generate_all_cohorts(root)

    manifests: dict[str, Any] = {}
    for cohort in cohorts:
        if cohort not in PAPER_DEMOGRAPHICS:
            raise ValueError(f"Unsupported cohort '{cohort}'. Choose from {list(PAPER_DEMOGRAPHICS)}")
        manifests[cohort] = generator.generate_cohort(cohort, root / cohort)
    (root / "synthetic_manifest.json").write_text(
        json.dumps(manifests, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate raw-format synthetic ADNI-1, ADNI-2, and AIBL cohorts."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination root directory (defaults to config data.raw_root or outputs/synthetic_raw).",
    )
    parser.add_argument(
        "--scale",
        choices=["compact", "paper"],
        default=None,
        help="Preset cohort scale ('compact' fast smoke or 'paper' Table 2 sizes). Overrides config counts.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=["ADNI-1", "ADNI-2", "AIBL"],
        default=None,
        help="Subset of cohorts to generate (default: all three).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--volume-shape",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        default=None,
        help="3D synthetic sMRI shape (default: 32 32 32).",
    )
    parser.add_argument(
        "--volume-format",
        choices=["auto", "nii.gz", "nii", "npy"],
        default="auto",
        help="Volume serialization format ('auto' uses .nii.gz if nibabel is available else .npy).",
    )
    parser.add_argument("--no-volumes", action="store_true", help="Skip 3D volume generation.")
    parser.add_argument("--no-freesurfer", action="store_true", help="Skip FreeSurfer .stats generation.")
    parser.add_argument("--no-messy", action="store_true", help="Disable injected messy QC rows.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_yaml_config(args.config)
    output_dir = args.output_dir or cfg.get("data", {}).get("raw_root") or "outputs/synthetic_raw"

    syn_config = build_synthetic_config(
        cfg,
        scale=args.scale,
        seed=args.seed,
        volume_shape=tuple(args.volume_shape) if args.volume_shape else None,
        volume_format=args.volume_format,
        generate_volumes=not args.no_volumes,
        generate_freesurfer_stats=not args.no_freesurfer,
        inject_messy_cases=False if args.no_messy else None,
    )
    manifests = generate_synthetic_data(output_dir, syn_config, cohorts=args.cohorts)

    print(f"[generate_synthetic_data] Generated cohorts under {Path(output_dir).resolve()}:")
    for cohort, info in manifests.items():
        print(
            f"  - {cohort}: counts={info['counts']} raw_patients={info['raw_patients']} "
            f"raw_rows={info['raw_rows']} missingness={info['missingness']} "
            f"messy_injected={len(info['messy_cases'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
