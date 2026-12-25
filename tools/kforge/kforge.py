#!/usr/bin/env python3
"""kforge: find out where the time of a model goes, and later make it faster. See README.md."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

from kforge import kernels, measure, router, spills, steps, sweep, trace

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


def cmd_spills(a):
    if not os.path.exists(os.path.join(a.applegpu, "applegpu.py")):
        sys.exit(f"no applegpu checkout in {a.applegpu}")
    results = spills.scan(a.dir, a.applegpu)
    if not any(c for _, c in results):
        sys.exit("no kernel could be read")
    print(spills.format_report(results, a.top))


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


def cmd_sweep(a):
    bin_dir = os.path.join(a.build, "bin")
    header = os.path.join(a.build, "..", "ggml", "include", "ggml.h")
    with open(header) as f:
        text = f.read()
    names, types = sweep.enum_names(text, "ggml_op"), sweep.enum_names(text, "ggml_type")

    with tempfile.TemporaryDirectory() as tmp:
        path = a.ops
        if not path:
            path = os.path.join(tmp, "ops.txt")
            cmd = [os.path.join(bin_dir, "test-export-graph-ops"), "-m", a.model, "-c", str(a.ctx), "-fa", "on", "-o", path, *a.export_args.split()]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode != 0:
                sys.exit(f"the export failed: {' '.join(cmd)}\n{r.stdout[-2000:]}")
        with open(path) as f:
            ops = [sweep.parse(line) for line in f if line.strip()]
        if not a.all_sizes:
            ops = sweep.decode_ops(ops)
        if a.only:
            ops = [o for o in ops if names.get(o.op) in a.only]
        print(f"{len(ops)} ops, {sum(names.get(o.op) in sweep.AXES for o in ops)} of a kind that is swept", flush=True)

        def run(batch):
            case_path = os.path.join(tmp, "cases.txt")
            with open(case_path, "w") as f:
                f.writelines(sweep.serialize(o, f"c{i}") + "\n" for i, o in enumerate(batch))
            cmd = [os.path.join(bin_dir, "test-backend-ops"), "perf", "-b", a.backend, "--test-file", case_path, "--output", "sql"]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            times = sweep.read_times(r.stdout)
            if r.returncode != 0:
                print(f"NOTE: test-backend-ops ended with {r.returncode} after {len(times)} of {len(batch)} cases: {r.stderr[-300:]}", flush=True)
            return [times.get(f"c{i}") for i in range(len(batch))]

        axes = sweep.AXES if a.all_sizes else sweep.quick_axes()
        if a.dry_run:
            curves = sweep.cases(ops, names, axes)
            for (o, axis), sizes in curves.items():
                print(f"{names[o.op]} {sweep.label(o, types)}: {axis} {list(sizes)}")
            print(f"{len(curves)} curves")
            return
        results = sweep.sweep(ops, names, types, run, a.tol, log=lambda s: print(s, flush=True), axes=axes)
        if not any(times for _, times, _ in results):
            sys.exit("nothing was timed")
        print(sweep.format_report(results, names, types))


def cmd_steps(a):
    if a.units:
        print(steps.format_report(steps.load(a.units), a.tol, a.min_us, a.top))
        return
    if not a.build or not (a.model or a.args):
        sys.exit("give --units, or --build with --model or --args")
    if not a.window and not a.no_window:
        sys.exit("the router must be down for valid timings: give --window <minutes>, or --no-window inside of a window")
    if a.args:
        with open(a.args) as f:
            base = json.load(f)
    else:
        base = router.Router(a.router).args(a.model)

    out_dir = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S-steps"))
    os.makedirs(out_dir)
    units, log = os.path.join(out_dir, "units.tsv"), os.path.join(out_dir, "steps.log")
    # sh sends the output to the log: run_group stops the whole group after the time
    cmd = ["sh", "-c", 'log=$1; shift; exec "$@" > "$log" 2>&1', "sh", log,
           "env", "GGML_METAL_OP_PROFILE=1", f"GGML_METAL_OP_UNITS={units}",
           os.path.join(a.build, "bin", "llama-kforge-steps"), a.rows, a.kv, str(a.reps), *measure.build_args(base, 8099)]

    def run(seconds):
        rc = measure.run_group(cmd, seconds)
        if rc != 0 or not os.path.exists(units):
            sys.exit(f"the steps {'were stopped, the time is over' if rc is None else 'failed'}, see {log}")

    if a.no_window:
        run(600)
    else:
        with router.Window(router.Router(a.router), a.window) as w:
            busy = measure.wait_idle(a.tolerate)
            if busy:
                sys.exit("the machine is not idle: " + ", ".join(f"{c} ({p}) {x:.0f}%" for x, p, c in busy[:5]))
            run(max(w.left(), 1))
    print(steps.format_report(steps.load(units), a.tol, a.min_us, a.top))
    print("results:", out_dir)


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

    x = sub.add_parser("spills", help="find kernels that ran out of registers in a GGML_METAL_PIPELINE_DUMP directory")
    x.add_argument("dir")
    x.add_argument("--applegpu", default=os.path.expanduser("~/work/applegpu"), help="checkout of the disassembler, with its tools built")
    x.add_argument("--top", type=int, default=25)
    x.set_defaults(func=cmd_spills)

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

    s = sub.add_parser("sweep", help="find sizes for which the backend picks a slow kernel (needs an idle GPU: run it in a window)")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="GGUF file, its ops are exported first")
    src.add_argument("--ops", metavar="FILE", help="ops written by test-export-graph-ops of the same build")
    s.add_argument("--build", required=True, help="build directory with test-backend-ops and test-export-graph-ops")
    s.add_argument("--ctx", type=int, default=16384)
    s.add_argument("--export-args", default="", help='more arguments for the export, such as "-ctk q8_0 -ctv q8_0"')
    s.add_argument("--only", nargs="+", metavar="OP", help="such as FLASH_ATTN_EXT")
    s.add_argument("--all-sizes", action="store_true", help="also long caches, short prompts and the ops of the prompt graph, can take many minutes")
    s.add_argument("--backend", default="MTL0")
    s.add_argument("--tol", type=float, default=0.10, help="smallest relative difference that counts (default: 0.10)")
    s.add_argument("--dry-run", action="store_true", help="print the curves, time nothing")
    s.set_defaults(func=cmd_sweep)

    t = sub.add_parser("steps", help="find slow kernels in the real model: every merged kernel at several token counts and KV lengths")
    t.add_argument("--build", help="build directory with llama-kforge-steps and the profiler of feat/diagnostics")
    t.add_argument("--model", help="name of the model in the router")
    t.add_argument("--args", metavar="FILE", help="JSON list of server arguments instead of asking the router")
    t.add_argument("--units", metavar="FILE", help="only report the units.tsv of an earlier run")
    t.add_argument("--rows", default="1,2,3,4,5,8")
    t.add_argument("--kv", default="200,1000,4000", help="tokens in the cache, ascending")
    t.add_argument("--reps", type=int, default=8)
    t.add_argument("--window", type=float, metavar="MIN", help="stop the router for at most about this long")
    t.add_argument("--no-window", action="store_true", help="leave the router alone, it is down already")
    t.add_argument("--tol", type=float, default=0.10, help="smallest relative difference that counts (default: 0.10)")
    t.add_argument("--min-us", type=float, default=20.0, help="smallest time per step that counts (default: 20)")
    t.add_argument("--top", type=int, default=20)
    t.add_argument("--router", default="http://127.0.0.1:8090")
    t.add_argument("--out", default=os.path.expanduser("~/work/kforge-results"))
    t.add_argument("--tolerate", nargs="+", default=[], metavar="NAME")
    t.set_defaults(func=cmd_steps)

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
