"""CLI: ``python -m agd.eval {calibrate,run}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agd.core.calibration import CalibrationError, HumanNullCalibrator, calibration_filename
from agd.eval.harness import LeakageError, calibrate_expert, evaluate_expert
from agd.eval.manifest import ManifestError, load_manifest
from agd.experts.base import Expert
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry


def _default_registry() -> ExpertRegistry:
    registry = ExpertRegistry()
    registry.register(HeuristicTextExpert())
    return registry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agd.eval")
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate", help="build a human-null calibration from a human manifest")
    cal.add_argument("--expert", required=True)
    cal.add_argument("--manifest", required=True, type=Path)
    cal.add_argument("--domain", required=True)
    cal.add_argument("--corpus-id", required=True)
    cal.add_argument("--frozen-at", required=True, help="YYYY-MM-DD")
    cal.add_argument("--out", required=True, type=Path, help="output directory")

    run = sub.add_parser("run", help="evaluate an expert on a labelled test manifest")
    run.add_argument("--expert", required=True)
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--calibration", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path, help="output JSON report")
    return parser


def _cmd_calibrate(expert: Expert, args: argparse.Namespace) -> int:
    items = load_manifest(args.manifest)
    cal = calibrate_expert(
        expert,
        items,
        domain=args.domain,
        corpus_id=args.corpus_id,
        frozen_at=args.frozen_at,
    )
    target = args.out / calibration_filename(expert.expert_id, args.domain)
    cal.save(target)
    print(f"wrote {target} ({len(cal.scores)} human items, corpus {cal.corpus_id})")
    return 0


def _cmd_run(expert: Expert, args: argparse.Namespace) -> int:
    items = load_manifest(args.manifest)
    cal = HumanNullCalibrator.load(args.calibration)
    result = evaluate_expert(expert, items, cal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lo, hi = result["auroc_ci"]
    print(
        f"{result['expert_id']}: n={result['n']} auroc={result['auroc']:.3f} "
        f"[{lo:.3f}, {hi:.3f}] tpr@1%fpr={result['tpr_at_1pct_fpr']:.3f} "
        f"-> {args.out}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits 2 on usage errors, 0 on --help
        return exc.code if isinstance(exc.code, int) else 2

    try:
        expert = _default_registry().get(args.expert)
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2

    handler = _cmd_calibrate if args.command == "calibrate" else _cmd_run
    try:
        return handler(expert, args)
    except (ManifestError, LeakageError, CalibrationError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
