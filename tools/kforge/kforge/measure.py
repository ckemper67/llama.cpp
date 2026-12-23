"""Run the scenarios of an experiment against a private llama-server and split the time of its steps."""

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request

from . import trace

# belong to the served instance and must not be shared with a measurement
DROP = {"--host", "--port", "--alias", "--log-file", "--cache-disk", "--cache-disk-max-size", "--cache-disk-min-step",
        "--slot-save-path", "--models-preset", "--api-key"}


def split_args(args):
    """['--a', '1', '--b'] -> [['--a', '1'], ['--b']]. Negative numbers are values, not options."""
    out = []
    for a in args:
        is_option = a.startswith("-") and not a.lstrip("-").replace(".", "", 1).isdigit()
        if is_option or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out


def build_args(base, port, override=None):
    """Arguments of the private server. override: {'--option': value}, None as a value removes the option."""
    override = dict(override or {})
    out = []
    for group in split_args(base):
        if group[0] in DROP or group[0] in override:
            continue
        out += group
    for k, v in override.items():
        if v is not None:
            out += [k] + ([str(v)] if v != "" else [])
    return out + ["--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--offline"]


def expand_env(env, out_dir):
    """{out} in a value is the result directory."""
    return {k: v.replace("{out}", out_dir) for k, v in (env or {}).items()}


def busy_processes(limit=50.0):
    out = subprocess.run(["ps", "-Ao", "pcpu=,pid=,comm="], capture_output=True, text=True, check=True).stdout
    res = []
    for line in out.splitlines():
        cpu, pid, comm = line.split(None, 2)
        if float(cpu) >= limit and int(pid) != os.getpid():
            res.append((float(cpu), int(pid), os.path.basename(comm)))
    return sorted(res, reverse=True)


def wait_idle(tolerate=(), timeout=90, probe=busy_processes, sleep=time.sleep):
    """Wait until no process but the tolerated ones is busy. Returns those still busy after the timeout."""
    for _ in range(int(timeout / 3)):
        busy = [b for b in probe() if b[2] not in tolerate]
        if not busy:
            break
        sleep(3)
    return busy


def run_group(cmd, timeout):
    """Run a command and everything it starts, and stop all of it after the timeout. Returns the exit code, None if stopped."""
    p = subprocess.Popen(cmd, start_new_session=True)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()


class Server:
    def __init__(self, binary, args, port, log_path, trace_path=None, env=None):
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        e = {**os.environ, **(env or {})}
        e.pop("GGML_TRACE", None)
        if trace_path:
            e["GGML_TRACE"] = trace_path
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen([binary] + args, stdout=self.log, stderr=subprocess.STDOUT, env=e)

    def wait_ready(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited with {self.proc.returncode}, see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.25)
        raise RuntimeError(f"the server was not ready after {timeout} s, see {self.log_path}")

    def complete(self, prompt, n_predict, seed, timeout=600):
        body = {"prompt": prompt, "n_predict": n_predict, "seed": seed, "ignore_eos": True, "cache_prompt": False}
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def stop(self):
        # SIGINT ends the server normally, which also writes the rest of the trace
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def load_prompts(exp, root):
    out = {}
    for name, p in exp["prompts"].items():
        if "text" in p:
            out[name] = p["text"]
        else:
            with open(os.path.join(root, p["file"])) as f:
                out[name] = p.get("before", "") + f.read(p["chars"]) + p.get("after", "")
    return out


def run_scenario(binary, base_args, exp, sc, prompts, out_dir, port, traced=True):
    name = sc["name"] + ("" if traced else ".untraced")
    trace_path = os.path.join(out_dir, name + ".jsonl")
    srv = Server(binary, build_args(base_args, port, sc.get("args")), port, os.path.join(out_dir, name + ".log"),
                 trace_path if traced else None, expand_env(sc.get("env"), out_dir))
    requests = []
    try:
        srv.wait_ready(exp.get("load_timeout_s", 180))
        srv.complete(next(iter(prompts.values())), 32, 1)  # warm-up: pipelines, page cache, GPU clock
        for rep in range(exp.get("repeats", 2)):
            for pname, text in prompts.items():
                t0 = time.monotonic()
                r = srv.complete(text, exp["n_predict"], exp.get("seed", 42))
                requests.append({"prompt": pname, "rep": rep, "wall_s": time.monotonic() - t0, "timings": r["timings"]})
    finally:
        srv.stop()

    res = {"scenario": name, "args": sc.get("args", {}), "requests": requests}
    ms = sum(r["timings"]["predicted_ms"] for r in requests)
    res["gen_tok_s"] = 1000.0 * sum(r["timings"]["predicted_n"] for r in requests) / ms
    if traced:
        res["report"] = trace.report(trace.load(trace_path))
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def format_result(res):
    t = f"#### {res['scenario']}: {res['gen_tok_s']:.1f} tok/s generation as the server reports it\n"
    for r in res["requests"]:
        x = r["timings"]
        t += (f"   {r['prompt']:8s} rep {r['rep']}: prompt {x['prompt_n']} at {x['prompt_per_second']:.0f} tok/s,"
              f" generation {x['predicted_n']} at {x['predicted_per_second']:.1f} tok/s")
        if x.get("draft_n"):
            t += f", drafts accepted {x['draft_n_accepted']}/{x['draft_n']}"
        t += "\n"
    return t + (trace.format_report(res["report"]) if "report" in res else "")


def format_brief(res):
    """One line per kind of generation step: the numbers that two scenarios are compared by."""
    lines = []
    for kind, r in sorted(res.get("report", {}).items()):
        if kind == "prompt":
            continue
        gpu = "  ".join(f"{k} {v:6.2f}" for k, v in sorted(r["gpu_ms"].items()))
        lines.append(f"{res['scenario']:16s} {kind:10s} {r['steps']:5d} steps  wall {r['wall_ms']:7.2f} ms  GPU {gpu}"
                     f"  idle {r['gpu_idle_ms']:5.2f}  | {res['gen_tok_s']:6.1f} tok/s")
    return "\n".join(lines) or f"{res['scenario']:16s} {res['gen_tok_s']:6.1f} tok/s"
