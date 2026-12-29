import argparse
import sys
from pathlib import Path

from src.verifier.config_suggester import suggest_verifier_config
from src.verifier.runner import load_verifier_config, verify_refactor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refactor-verifier",
        description="Verify stage-by-stage equivalence between an original .ipynb and its refactored repo inside an isolated Docker sandbox.",
    )
    parser.add_argument("--notebook", required=True, type=Path, help="Path to original .ipynb notebook")
    parser.add_argument("--refactored", required=True, type=Path, help="Path to refactored repo folder or .zip")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to dataset file (e.g., .csv)")
    parser.add_argument("--config", type=Path, help="Path to YAML/JSON stage mapping & tolerance config")
    parser.add_argument("--out-dir", type=Path, default=Path("verifier_out"), help="Output directory for JSON/HTML reports")
    parser.add_argument("--image", type=str, help="Override verifier Docker image name")
    parser.add_argument("--timeout", type=int, help="Override per-run container timeout in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.config:
        cfg = load_verifier_config(args.config)
    else:
        cfg = suggest_verifier_config(args.notebook, args.refactored if args.refactored.is_dir() else None)
    if args.image:
        cfg = cfg.model_copy(update={"sandbox_image": args.image})
    if args.timeout:
        cfg = cfg.model_copy(update={"timeout_seconds": args.timeout})

    report = verify_refactor(
        notebook_path=args.notebook,
        refactored_path=args.refactored,
        dataset_path=args.dataset,
        config=cfg,
        out_dir=args.out_dir,
    )

    print(f"VERDICT: {report.verdict} (deterministic={report.deterministic})")
    print(f"REASON:  {report.reason}")
    print("-" * 72)
    for st in report.stages:
        print(f"  {st.stage:14s}  {st.status:12s}  {st.details}")
    if report.first_divergence:
        d = report.first_divergence
        print("-" * 72)
        print(f"FIRST DIVERGENCE: {d.stage}")
        if d.notebook_cell is not None:
            print(f"  Notebook cell:       {d.notebook_cell}")
        if d.refactored_location:
            print(f"  Refactored location: {d.refactored_location}")
        if d.likely_cause:
            print(f"  Likely cause:        {d.likely_cause}")
    print(f"Reports written to: {args.out_dir}/verifier_report.json and verifier_report.html")

    if report.verdict == "MATCH":
        return 0
    if report.verdict == "MISMATCH":
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
