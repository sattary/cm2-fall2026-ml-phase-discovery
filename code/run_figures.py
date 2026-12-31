"""Build publication figures (Fig. 2--4) into vector PDFs.

Usage (from this directory)::

    python run_figures.py --data-dir ../results --out-dir ../paper/figures
    python run_figures.py --data-dir ../results --only fig4 --force

Writes ``fig2_review_benchmark.pdf`` / ``fig3_epstein_qgt.pdf`` /
``fig4_chern50_hpc.pdf`` (>2 KiB asserted), then prints a compact
JSON summary of the key numerical values found in ``--data-dir``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from mlpd.plotting import (  # noqa: E402
        plot_fig2_review_benchmark,
        plot_fig3_epstein_qgt,
        plot_fig4_chern50_hpc,
        summarize_data,
    )
except Exception:  # pragma: no cover - avoids heavy mlpd/__init__ imports
    _spec = importlib.util.spec_from_file_location(
        "mlpd_plotting", _HERE / "mlpd" / "plotting.py")
    _mod = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
    _spec.loader.exec_module(_mod)  # type: ignore[union-attr]
    plot_fig2_review_benchmark = _mod.plot_fig2_review_benchmark
    plot_fig3_epstein_qgt = _mod.plot_fig3_epstein_qgt
    plot_fig4_chern50_hpc = _mod.plot_fig4_chern50_hpc
    summarize_data = _mod.summarize_data

FIGURES = {
    "fig2": ("fig2_review_benchmark.pdf", plot_fig2_review_benchmark),
    "fig3": ("fig3_epstein_qgt.pdf", plot_fig3_epstein_qgt),
    "fig4": ("fig4_chern50_hpc.pdf", plot_fig4_chern50_hpc),
}
MIN_PDF_BYTES = 2048


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build review/HPC figures as vector PDFs")
    ap.add_argument(
        "--data-dir", type=Path,
        default=_HERE.parent / "results",
        help="directory with exp1a/1b/1c + Chern-50 .npz/.json (default: %(default)s)")
    ap.add_argument(
        "--out-dir", type=Path,
        default=_HERE / "figures",
        help="output directory for PDFs (default: %(default)s)")
    ap.add_argument(
        "--only", choices=("all", "fig2", "fig3", "fig4"), default="all",
        help="build a single figure (default: all)")
    ap.add_argument(
        "--force", action="store_true",
        help="regenerate PDFs even if they already exist")
    args = ap.parse_args(argv)

    selected = FIGURES.items() if args.only == "all" else [
        (args.only, FIGURES[args.only])]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for key, (fname, fn) in selected:
        out_path = args.out_dir / fname
        if out_path.exists() and not args.force \
                and out_path.stat().st_size > MIN_PDF_BYTES:
            print(f"[skip] {fname} exists ({out_path.stat().st_size} B; use --force)",
                  flush=True)
            continue
        fn(args.data_dir, out_path)
        size = out_path.stat().st_size if out_path.exists() else 0
        assert size > MIN_PDF_BYTES, \
            f"{fname} missing/too small ({size} B <= {MIN_PDF_BYTES} B)"
        print(f"[fig] {key} -> {out_path} ({size} B)", flush=True)

    print(json.dumps(summarize_data(args.data_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
