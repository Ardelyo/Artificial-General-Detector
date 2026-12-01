"""CLI: ``python -m agd.eval {calibrate,run}``."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from agd.core.calibration import CalibrationError, HumanNullCalibrator, calibration_filename
from agd.core.domain import validate_domain
from agd.eval.harness import LeakageError, calibrate_expert, evaluate_expert
from agd.eval.manifest import ManifestError, load_manifest
from agd.experts.base import Expert
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry

# Expert ids become part of a calibration file name: no separators, no leading dot.
_EXPERT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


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
    cal.add_argument(
        "--force", action="store_true", help="overwrite an existing calibration file"
    )

    run = sub.add_parser("run", help="evaluate an expert on a labelled test manifest")
    run.add_argument("--expert", required=True)
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--calibration", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path, help="output JSON report")
    return parser


def _calibration_target(expert_id: str, domain: str, out_dir: Path) -> Path:
    """The calibration file path inside `out_dir`; ValueError if any part is unsafe."""
    try:
        validate_domain(domain)
    except ValueError as exc:
        raise ValueError(f"invalid domain: {exc}") from None
    if ".." in domain:
        raise ValueError(f"invalid domain {domain!r}: must not contain '..'")
    if not _EXPERT_ID_RE.fullmatch(expert_id) or ".." in expert_id:
        raise ValueError(f"expert id {expert_id!r} is not safe to use in a file name")
    target = out_dir / calibration_filename(expert_id, domain)
    if target.resolve().parent != out_dir.resolve():
        raise ValueError(f"calibration path {target} escapes the output directory {out_dir}")
    return target


def _cmd_calibrate(expert: Expert, args: argparse.Namespace) -> int:
    target = _calibration_target(expert.expert_id, args.domain, args.out)
    if target.exists() and not args.force:
        print(
            f"error: {target} already exists; refusing to overwrite a frozen calibration "
            "(pass --force to replace it)",
            file=sys.stderr,
        )
        return 1
    items = load_manifest(args.manifest)
    cal = calibrate_expert(
        expert,
        items,
        domain=args.domain,
        corpus_id=args.corpus_id,
        frozen_at=args.frozen_at,
    )
    n_candidates = sum(1 for i in items if i.label == "human" and i.domain == args.domain)
    n_dropped = n_candidates - len(cal.scores)
    if n_dropped:
        print(
            f"note: dropped {n_dropped} human item(s) with fewer than min_units={cal.min_units} "
            "units (the gateway abstains on them)",
            file=sys.stderr,
        )
    cal.save(target)
    print(f"wrote {target} ({len(cal.scores)} human items, corpus {cal.corpus_id})")
    return 0


def _cmd_run(expert: Expert, args: argparse.Namespace) -> int:
    items = load_manifest(args.manifest)
    cal = HumanNullCalibrator.load(args.calibration)
    result = evaluate_expert(expert, items, cal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["n_dropped_below_min_units"]:
        print(
            f"note: dropped {result['n_dropped_below_min_units']} item(s) with fewer than "
            f"min_units={result['min_units']} units (the gateway abstains on them)",
            file=sys.stderr,
        )
    if not result["ai_evidence_reachable"]:
        print(
            f"WARNING: calibration has n={result['n_calibration']}; the max attainable "
            f"single-item E is {result['max_attainable_e']:.3g}, below 1/alpha_triage, so "
            "AI_EVIDENCE is unreachable and human_flag_rate_at_alpha_triage is 0 by "
            "construction (AI_EVIDENCE needs n >= 8111 at alpha_triage=0.01)",
            file=sys.stderr,
        )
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
