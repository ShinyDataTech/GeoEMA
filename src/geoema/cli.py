"""Command-line interface for the GeoEMA package and bundled Streamlit workbench."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from geoema import CHAPTER_REGISTRY, get_chapter_module, list_chapters, run_chapter
from geoema.opengeos_adapters import check_environment


def get_streamlit_app_path() -> Path:
    """Return the path to the bundled GeoEMA Streamlit workbench entry point."""
    return Path(__file__).resolve().parent / "streamlit_app" / "app.py"


def launch_app(argv: list[str] | None = None) -> int:
    """Launch the bundled GeoEMA Streamlit workbench (`geoema-app`)."""
    parser = argparse.ArgumentParser(
        prog="geoema-app",
        description="Launch the bundled GeoEMA interactive Streamlit workbench.",
    )
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit server (default: 8501).")
    args, extra = parser.parse_known_args(argv)
    app_path = get_streamlit_app_path()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        *extra,
    ]
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="geoema",
        description="CLI for GeoEMA — GeoAI Cookbook for Environmental Monitoring (Chapters 1-17).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python, core, OpenGeos, and Pandoc environment.")
    sub.add_parser("list", help="List all 17 chapters and their example names.")

    p_run = sub.add_parser("run", help="Run a chapter's Example A, Example B, or both.")
    p_run.add_argument("--chapter", "-c", type=int, required=True, help="Chapter number (1..17).")
    p_run.add_argument("--example", "-e", choices=["a", "b", "both"], default="both")
    p_run.add_argument("--json", action="store_true", help="Print metrics as JSON.")

    p_fig = sub.add_parser("build-figures", help="Generate all 300-DPI book figures.")
    p_fig.add_argument("--output-dir", default="Book Manuscript/figures")
    p_fig.add_argument("--chapter", "-c", type=int, default=0, help="0 = all chapters.")

    p_app = sub.add_parser("app", help="Launch the bundled GeoEMA Streamlit workbench.")
    p_app.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)

    if args.command == "doctor":
        report = check_environment()
        print(f"Python: {report['python_version']} ({report['python_executable']})")
        print(f"Core packages: {report['core_installed']}/{report['core_total']}")
        print(f"OpenGeos/App packages: {report['opengeos_installed']}/{report['opengeos_total']}")
        print(f"Pandoc: {report['pandoc_path'] or 'not found'}")
        for grp in ("core", "opengeos"):
            print(f"\n[{grp.upper()}]")
            for item in report[grp]:
                flag = "OK" if item["installed"] else "MISSING"
                ver = item["version"] or "-"
                print(f"  {item['package']:18s} {flag:8s} {ver}")
        return 0

    if args.command == "list":
        for meta in list_chapters():
            print(f"Ch {meta['chapter']:02d} (Part {meta['part']}): {meta['title']}")
            print(f"   A: {meta['example_a_name']}")
            print(f"   B: {meta['example_b_name']}")
        return 0

    if args.command == "run":
        res = run_chapter(args.chapter, example=args.example)
        if args.json:
            payload = {}
            for k in ("example_a", "example_b"):
                if k in res:
                    payload[k] = {"metrics": res[k]["metrics"], "summary": res[k]["summary"]}
            print(json.dumps({"chapter": args.chapter, **payload}, indent=2, default=str))
        else:
            for k in ("example_a", "example_b"):
                if k in res:
                    print(f"\n=== Chapter {args.chapter} — {k.upper()} ===")
                    print(res[k]["summary"])
                    for mk, mv in res[k]["metrics"].items():
                        print(f"  {mk}: {mv}")
        return 0

    if args.command == "build-figures":
        out_dir = Path(args.output_dir)
        targets = [args.chapter] if args.chapter else sorted(CHAPTER_REGISTRY)
        all_paths: list[Path] = []
        for ch in targets:
            mod = get_chapter_module(ch)
            paths = mod.generate_figures(out_dir)
            all_paths.extend(paths)
            print(f"Ch {ch:02d}: generated {len(paths)} figures")
        print(f"Total generated: {len(all_paths)} figures in {out_dir}")
        return 0

    if args.command == "app":
        return launch_app(["--port", str(args.port)])

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
