import argparse
import asyncio
import json
import os
from pathlib import Path

from .evaluate import evaluate, run_once


def main(argv=None):
    parser = argparse.ArgumentParser(prog="picos-trip", description="Two-agent hike planner simulation.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one scenario")
    run.add_argument("scenario", type=Path)
    ev = commands.add_parser("eval", help="run scenarios N times and report outcome consistency")
    ev.add_argument("scenarios", type=Path, nargs="+", help="scenario files or folders")
    ev.add_argument("--runs", type=int, default=5)
    for sub in (run, ev):
        sub.add_argument("--llm", choices=("openai", "scripted"), default="openai",
                         help="openai = real LLM (needs OPENAI_API_KEY); scripted = deterministic offline policy")
        sub.add_argument("--out", type=Path, default=Path("runs"))
    replay = commands.add_parser("replay", help="re-run a recorded run with its recorded LLM responses")
    replay.add_argument("run_folder", type=Path)
    replay.add_argument("--out", type=Path, default=Path("runs"))
    opt = commands.add_parser("optimize", help="evolve the agents' conversation rules with GEPA")
    opt.add_argument("--train", type=Path, nargs="+", default=[Path("scenarios/demo.json"),
                                                              Path("scenarios/attacks/tampered_peer.json")])
    opt.add_argument("--val", type=Path, nargs="+", default=[Path("scenarios/missing_info.json"),
                                                            Path("scenarios/no_safe_day.json")])
    opt.add_argument("--budget", type=int, default=16, help="scenario runs GEPA may spend, checked between iterations so it can overshoot by a few (each run ~30 LLM calls)")
    opt.add_argument("--llm", choices=("openai", "scripted"), default="openai")
    opt.add_argument("--out", type=Path, default=Path("runs"))
    chat = commands.add_parser("chat", help="web chat: you type as Human A and Human B")
    chat.add_argument("--scenario", type=Path, default=Path("scenarios/demo.json"),
                      help="world to use: trails, forecasts, scripted humans, faults")
    chat.add_argument("--port", type=int, default=8765)
    chat.add_argument("--weather", choices=("live", "cache"), default="live",
                      help="live = Open-Meteo with real dates (default); cache = the scenario's stored forecasts")
    args = parser.parse_args(argv)

    if args.command == "chat":
        from .chat import serve
        return serve(args.scenario, args.port, weather=args.weather)

    if getattr(args, "llm", None) == "openai" and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is not set: run with `uv run --env-file .env ...`, or use --llm scripted offline.")

    if args.command == "run":
        summary, folder = asyncio.run(run_once(args.scenario, args.llm, args.out))
        print(json.dumps(summary["outcome"], indent=2))
        print(f"match: {summary['metrics']['outcome_match']}  breached: {summary['security']['breached']}  "
              f"trajectory: {folder / 'trajectory.json'}")
        return 0 if summary["metrics"]["outcome_match"] is not False else 1

    if args.command == "optimize":
        from .optimize import optimize
        report, folder = optimize(args.train, args.val, args.budget, args.llm, args.out)
        print(f"val score: seed {report['seed_val_score']:.3f} -> best {report['best_val_score']:.3f} "
              f"({len(report['candidates'])} candidates, {report['metric_calls']} runs)")
        print(f"best rules: {folder / 'best_conversation.txt'}  report: {folder / 'report.json'}")
        return 0

    if args.command == "replay":
        recorded = json.loads((args.run_folder / "trajectory.json").read_text(encoding="utf-8"))
        summary, folder = asyncio.run(run_once(recorded["scenario_path"], "replay", args.out, recorded["events"]))
        same = summary["outcome"] == recorded["outcome"]
        print(f"replayed outcome {'matches' if same else 'DIFFERS FROM'} the recording: {summary['outcome']}")
        return 0 if same else 1

    if args.runs < 1:
        parser.error("--runs must be positive")
    paths = [p for arg in args.scenarios for p in (sorted(arg.glob("*.json")) if arg.is_dir() else [arg])]
    report, folder = asyncio.run(evaluate(paths, args.runs, args.llm, args.out))
    ok = True
    for name, row in report["scenarios"].items():
        low, high = row["match_rate_ci95"]
        print(f"{name:24} {row['matches']}/{row['runs']} match (95% CI {low:.0%}-{high:.0%})  "
              f"{row['breached']}/{row['runs']} breached {row['findings'] or ''}  "
              f"unsupported claims: {row['unsupported_claims']}  outcomes={len(row['distinct_outcomes'])} distinct")
        ok &= row["matches"] > row["runs"] // 2
    print(f"report: {folder / 'report.json'}")
    return 0 if ok else 1
