"""Read GGML_TRACE files and split the time of each server step.

The question for every microsecond of a step is: was the GPU busy, and what was the host doing? Host time while the GPU
runs is hidden behind it and costs nothing; host time while the GPU is idle is what the step really pays for the host.
"""

import json
from collections import defaultdict, namedtuple

Span = namedtuple("Span", "pid tid track name tag t0 t1 n")

ROOT = "server.step"
# steps of one request follow each other directly; a longer pause means the server was waiting for work
MAX_GAP_US = 5000


def load(path):
    spans = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                spans.append(Span(d["pid"], d["tid"], d["track"], d["name"], d["tag"], d["t0"], d["t1"], d["n"]))
            except (ValueError, KeyError) as e:
                raise ValueError(f"{path}:{i}: not a trace line: {e}") from None
    if len({s.pid for s in spans}) > 1:
        raise ValueError(f"{path}: spans of more than one process, use %p in GGML_TRACE")
    return sorted(spans, key=lambda s: (s.t0, -s.t1))


def union(intervals):
    """Merge overlapping (t0, t1) intervals."""
    out = []
    for t0, t1 in sorted(intervals):
        if t1 <= t0:
            continue
        if out and t0 <= out[-1][1]:
            out[-1][1] = max(out[-1][1], t1)
        else:
            out.append([t0, t1])
    return [tuple(x) for x in out]


def label(span):
    return f"{span.name}[{span.tag}]" if span.tag else span.name


class Step:
    def __init__(self, t0, t1):
        self.t0 = t0
        self.t1 = t1
        self.host = defaultdict(lambda: [0, 0])  # label -> [us while the GPU is busy, us while it is idle]
        self.gpu = defaultdict(int)              # tag -> busy us
        self.gpu_busy = 0
        self.tokens = 0
        self.verify = False                      # the tokens come from a checked draft
        self.n_main = 0                          # tokens decoded by the main context
        self.n_draft_calls = 0                   # decode calls of the draft context
        self.splits = 0
        self.gap = 0                             # pause before the step

    @property
    def wall(self):
        return self.t1 - self.t0

    @property
    def kind(self):
        if self.verify:
            return "verify"
        return "one-token" if self.tokens and self.n_main == 1 else "prompt"


def analyze(spans):
    """Return the steps of the trace."""
    roots = [s for s in spans if s.track == "cpu" and s.name == ROOT]
    host = [s for s in spans if s.track == "cpu"]
    gpu = [s for s in spans if s.track == "gpu" and s.t1 > s.t0]
    counts = [s for s in spans if s.track == "count" and s.name in ("tokens", "tokens.verify")]

    steps = []
    prev_end = None
    ih = ig = ic = 0
    for r in roots:
        st = Step(r.t0, r.t1)
        if prev_end is not None and 0 <= r.t0 - prev_end <= MAX_GAP_US:
            st.gap = r.t0 - prev_end
        prev_end = r.t1

        while ih < len(host) and host[ih].t0 < r.t0:
            ih += 1
        hs = []
        k = ih
        while k < len(host) and host[k].t0 < r.t1:
            hs.append(host[k])
            k += 1

        # command buffers can start before the step (prefetch) or end after it: a small window back is enough
        while ig < len(gpu) and gpu[ig].t1 <= r.t0:
            ig += 1
        gs = []
        k = ig
        while k < len(gpu) and gpu[k].t0 < r.t1:
            if gpu[k].t1 > r.t0:
                gs.append(gpu[k])
            k += 1

        while ic < len(counts) and counts[ic].t0 < r.t0:
            ic += 1
        while ic < len(counts) and counts[ic].t0 <= r.t1:
            st.tokens += counts[ic].n
            st.verify |= counts[ic].name == "tokens.verify"
            ic += 1

        for s in hs:
            if s.name == "decode":
                if s.tag == "mtp":
                    st.n_draft_calls += 1
                else:
                    st.n_main += s.n
            elif s.name.startswith("split."):
                st.splits += 1

        for tag in {g.tag for g in gs}:
            st.gpu[tag or "-"] = sum(b - a for a, b in union((max(g.t0, r.t0), min(g.t1, r.t1)) for g in gs if g.tag == tag))
        busy = union((max(g.t0, r.t0), min(g.t1, r.t1)) for g in gs)
        st.gpu_busy = sum(b - a for a, b in busy)

        _sweep(st, hs, busy)
        steps.append(st)

    return steps


def _sweep(st, host, busy):
    """Give every moment of the step to the innermost host span, split by GPU busy / idle."""
    edges = {st.t0, st.t1}
    for s in host:
        edges.add(min(s.t0, st.t1))
        edges.add(min(s.t1, st.t1))
    for a, b in busy:
        edges.add(a)
        edges.add(b)
    edges = sorted(edges)

    starts = sorted(host, key=lambda s: (s.t0, -s.t1))
    active = []
    i = b = 0
    for t0, t1 in zip(edges, edges[1:]):
        while i < len(starts) and starts[i].t0 <= t0:
            active.append(starts[i])
            i += 1
        active = [s for s in active if s.t1 > t0]
        while b < len(busy) and busy[b][1] <= t0:
            b += 1
        is_busy = b < len(busy) and busy[b][0] <= t0
        # innermost: the latest start, and the shortest of those
        name = label(max(active, key=lambda s: (s.t0, -s.t1))) if active else ROOT
        st.host[name][0 if is_busy else 1] += t1 - t0


def summarize(steps):
    """Average the steps of one kind. All times in ms per step."""
    n = len(steps)
    if n == 0:
        return None
    wall = sum(s.wall for s in steps)
    gap = sum(s.gap for s in steps)
    tokens = sum(s.tokens for s in steps)
    host = defaultdict(lambda: [0, 0])
    gpu = defaultdict(int)
    for s in steps:
        for k, (x, y) in s.host.items():
            host[k][0] += x
            host[k][1] += y
        for k, v in s.gpu.items():
            gpu[k] += v
    unexplained = sum(host[k][1] for k in host if k == ROOT or k.startswith(ROOT + "["))
    ms = lambda us: us / 1000.0 / n
    walls = sorted(s.wall for s in steps)
    return {
        "steps": n,
        "tokens": tokens,
        "tokens_per_step": tokens / n,
        "tok_s": tokens / ((wall + gap) / 1e6) if wall + gap else 0.0,
        "wall_ms": ms(wall),
        "wall_ms_median": walls[n // 2] / 1000.0,
        "gap_ms": ms(gap),
        "gpu_busy_ms": ms(sum(s.gpu_busy for s in steps)),
        "gpu_idle_ms": ms(wall - sum(s.gpu_busy for s in steps)),
        "gpu_ms": {k: ms(v) for k, v in sorted(gpu.items())},
        "main_tokens": sum(s.n_main for s in steps) / n,
        "draft_calls": sum(s.n_draft_calls for s in steps) / n,
        "splits": sum(s.splits for s in steps) / n,
        "host": {k: {"gpu_busy_ms": ms(x), "gpu_idle_ms": ms(y)} for k, (x, y) in host.items()},
        "explained": 1.0 - unexplained / wall if wall else 0.0,
    }


def report(spans, skip=4):
    """Summaries per kind of step. The first `skip` steps of each kind are warm-up and left out."""
    groups = defaultdict(list)
    for st in analyze(spans):
        groups[st.kind].append(st)
    out = {}
    for kind, steps in groups.items():
        if kind != "prompt" and len(steps) > skip:
            steps = steps[skip:]
        out[kind] = summarize(steps)
    return out


def format_report(rep):
    lines = []
    for kind in ("one-token", "verify", "prompt"):
        r = rep.get(kind)
        if not r:
            continue
        lines.append(f"== {kind} steps: {r['steps']}, {r['tokens_per_step']:.2f} tokens per step, {r['tok_s']:.1f} tok/s")
        lines.append(f"   wall {r['wall_ms']:.2f} ms (median {r['wall_ms_median']:.2f}) + {r['gap_ms']:.2f} between steps"
                     f" | main context {r['main_tokens']:.1f} tokens, {r['draft_calls']:.1f} draft calls, {r['splits']:.1f} splits")
        gpu = ", ".join(f"{k} {v:.2f}" for k, v in r["gpu_ms"].items())
        lines.append(f"   GPU busy {r['gpu_busy_ms']:.2f} ms ({gpu}), idle {r['gpu_idle_ms']:.2f} ms | explained {100 * r['explained']:.1f}%")
        lines.append(f"   {'host activity':34s} {'GPU idle':>9s} {'GPU busy':>9s}   ms per step")
        for k, v in sorted(r["host"].items(), key=lambda x: -x[1]["gpu_idle_ms"]):
            if v["gpu_idle_ms"] + v["gpu_busy_ms"] >= 0.005:
                lines.append(f"   {k:34s} {v['gpu_idle_ms']:9.3f} {v['gpu_busy_ms']:9.3f}")
        lines.append("")
    return "\n".join(lines) if lines else "no server steps in the trace\n"


def to_chrome(spans):
    """Convert to the Chrome trace format (chrome://tracing, ui.perfetto.dev)."""
    ev = []
    for s in spans:
        if s.track == "count":
            ev.append({"ph": "i", "s": "p", "name": f"{s.name}={s.n}", "ts": s.t0, "pid": s.pid, "tid": s.tid})
        else:
            tid = "GPU" if s.track == "gpu" else s.tid
            ev.append({"ph": "X", "name": label(s), "ts": s.t0, "dur": s.t1 - s.t0, "pid": s.pid, "tid": tid, "args": {"n": s.n}})
    return {"traceEvents": ev}
