"""Generate paper figures and LaTeX tables from a local aggregate result directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True, help="Directory containing all_results.json")
    parser.add_argument("--output", type=Path, default=Path("runs/paper_plots"))
    parser.add_argument("--project-root", type=Path, help="Root for resolving checkpoint paths and optional training logs")
    parser.add_argument("--length-stats", type=Path, help="Optional aggregate length histograms")
    parser.add_argument("--grpo-summary", type=Path, help="Optional current-dev-results.json for ablation curves")
    args = parser.parse_args()
    if not (args.results_root / "all_results.json").is_file():
        parser.error("--results-root must contain all_results.json")
    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(BRICKICL_RESULTS_ROOT=str(args.results_root.resolve()),
               BRICKICL_PLOT_OUTPUT=str(output),
               BRICKICL_PROJECT_ROOT=str((args.project_root or repo).resolve()))
    subprocess.run([sys.executable, str(repo / "eval/paper/build_report.py")], env=env, check=True)
    if args.length_stats:
        subprocess.run([sys.executable, str(repo / "eval/paper/plot_length_distributions.py"),
                        "--stats", str(args.length_stats), "--out", str(output / "fig/length_distributions.pdf")],
                       env=env, check=True)
    if args.grpo_summary:
        subprocess.run([sys.executable, str(repo / "eval/paper/plot_grpo.py"),
                        "--summary", str(args.grpo_summary), "--output", str(output / "fig")],
                       env=env, check=True)


if __name__ == "__main__":
    main()
