#!/usr/bin/env python3
"""kforge: find out where the time of a model goes, and later make it faster. See README.md."""

import argparse
import json
import os
import sys
import time

from kforge import kernels, measure, router, trace

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def cmd_report(a):
    spans = trace.load(a.trace)
    if a.chrome:
        with open(a.chrome, "w") as f:
            json.dump(trace.to_chrome(spans), f)
    rep = trace.report(spans, a.skip)
    print(json.dumps(rep, indent=1) if a.json else trace.format_report(rep))


def cmd_kernels(a):
    print(kernels.format_report(kernels.load(a.seq), a.gpu_ms * 1000 if a.gpu_ms else None, a.top))


def cmd_window(a):
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        sys.exit("no command given")
    with router.Window(router.Router(a.router), a.minutes) as w:
        busy = measure.wait_idle(a.tolerate)
        if busy:
            sys.exit("the machine is not idle: " + ", ".join(f"{c} ({p}) {x:.0f}%" for x, p, c in busy[:5]))
        rc = measure.run_group(cmd, max(w.left(), 1))
        if rc is None:
            sys.exit("the window is over, the command was stopped")
    sys.exit(rc)


def cmd_measure(a):
    with open(a.experiment) as f:
        exp = json.load(f)
    if a.only:
        exp["scenarios"] = [s for s in exp["scenarios"] if s["name"] in a.only]
    if not exp["scenarios"]:
        sys.exit("no scenario to run")
    prompts = measure.load_prompts(exp, ROOT)
    out_dir = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S-") + exp["name"])

    if a.args:
        with open(a.args) as f:
            base = json.load(f)
    else:
        base = router.Router(a.router).args(exp["model"])

    if a.dry_run:
        for sc in exp["scenarios"]:
            print(sc["name"] + ":", a.binary, " ".join(measure.build_args(base, a.port, sc.get("args"))), "\n")
        return

    if not a.window and not a.no_window:
        sys.exit("the router must be down for valid timings: give --window <minutes>, or --no-window for a functional test")

    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "setup.json"), "w") as f:
        json.dump({"experiment": exp, "binary": a.binary, "base_args": base, "tolerate": a.tolerate, "force": a.force}, f, indent=1)

    def run(left):
        longest = 0.0
        jobs = [(sc, traced) for sc in exp["scenarios"] for traced in ([True, False] if sc.get("control") else [True])]
        for sc, traced in jobs:
            if left() < 1.3 * longest:
                print(f"window: no time left for {sc['name']}, stopping here")
                break
            t0 = time.monotonic()
            try:
                res = measure.run_scenario(a.binary, base, exp, sc, prompts, out_dir, a.port, traced)
                with open(os.path.join(out_dir, "report.txt"), "a") as f:
                    f.write(measure.format_result(res) + "\n")
                print(measure.format_result(res) if a.full else measure.format_brief(res), flush=True)
            except Exception as e:
                if not sc.get("optional"):
                    raise
                print(f"#### {sc['name']}: failed, optional: {e}", flush=True)
            longest = max(longest, time.monotonic() - t0)

    if a.no_window:
        print("NOTE: the router may be running, these timings are not valid")
        run(lambda: float("inf"))
    else:
        with router.Window(router.Router(a.router), a.window) as w:
            busy = [] if a.force else measure.wait_idle(a.tolerate)
            if busy:
                sys.exit("the machine is not idle: " + ", ".join(f"{c} ({p}) {x:.0f}%" for x, p, c in busy[:5]))
            run(w.left)
    print("results:", out_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="split the time of the server steps in a GGML_TRACE file")
    r.add_argument("trace")
    r.add_argument("--json", action="store_true")
    r.add_argument("--chrome", metavar="FILE", help="also write a Chrome trace for ui.perfetto.dev")
    r.add_argument("--skip", type=int, default=4, help="warm-up steps of each kind to leave out (default: 4)")
    r.set_defaults(func=cmd_report)

    k = sub.add_parser("kernels", help="rank the dependent steps in a GGML_METAL_OP_SEQ file")
    k.add_argument("seq")
    k.add_argument("--gpu-ms", type=float, help="GPU time of an unprofiled step, to take the cost of the timing off")
    k.add_argument("--top", type=int, default=25)
    k.set_defaults(func=cmd_kernels)

    m = sub.add_parser("measure", help="run an experiment on a private server")
    m.add_argument("experiment")
    m.add_argument("--binary", required=True, help="llama-server built from this branch")
    m.add_argument("--window", type=float, metavar="MIN", help="stop the router for at most about this long")
    m.add_argument("--no-window", action="store_true", help="leave the router alone, functional test only")
    m.add_argument("--dry-run", action="store_true", help="print the commands")
    m.add_argument("--only", nargs="+", metavar="SCENARIO")
    m.add_argument("--args", metavar="FILE", help="JSON list of server arguments instead of asking the router")
    m.add_argument("--router", default="http://127.0.0.1:8090")
    m.add_argument("--port", type=int, default=8099)
    m.add_argument("--out", default=os.path.expanduser("~/work/kforge-results"))
    m.add_argument("--full", action="store_true", help="print the full reports, not only write them to report.txt")
    m.add_argument("--force", action="store_true", help="measure although other processes are busy")
    m.add_argument("--tolerate", nargs="+", default=[], metavar="NAME", help="processes that may be busy, recorded with the results")
    m.set_defaults(func=cmd_measure)

    w = sub.add_parser("window", help="run a command while the router is down")
    w.add_argument("--minutes", type=float, required=True, help="the command is killed after this time")
    w.add_argument("--router", default="http://127.0.0.1:8090")
    w.add_argument("--tolerate", nargs="+", default=[], metavar="NAME")
    w.add_argument("command", nargs=argparse.REMAINDER)
    w.set_defaults(func=cmd_window)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
