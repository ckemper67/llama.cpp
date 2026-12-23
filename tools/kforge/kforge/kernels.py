"""Kernel level: the dependent steps of one decode graph in execution order, from GGML_METAL_OP_SEQ.

A segment is a set of kernels that may overlap; the next one starts after a barrier. A timed segment has its own encoder,
which costs time that the normal run does not pay. The estimate takes the same amount off every segment, so that the sum is
the GPU time of an unprofiled step.
"""

import re
from collections import defaultdict

LINE = re.compile(r"^\s*\d+\s+([\d.]+)\s+(.*\S)\s*$")


def load(path):
    """[(us, label)] in execution order."""
    out = []
    with open(path) as f:
        for line in f:
            m = LINE.match(line)
            if m:
                out.append((float(m.group(1)), normalize(m.group(2))))
    return out


def normalize(label):
    """The same for every layer: no node numbers, no cache layer numbers."""
    return re.sub(r"\b(node|leaf|cache_[a-z]+(?:_[a-z]+)*?)_(?:l)?\d+", r"\1", label)


def net(segments, gpu_us):
    """Take the cost of the timing off, never more than the segment has. gpu_us: GPU time of an unprofiled step."""
    if gpu_us is None:
        return segments, 0.0
    lo, hi = 0.0, max(us for us, _ in segments)
    if sum(us for us, _ in segments) <= gpu_us:
        return segments, 0.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(max(us - mid, 0.0) for us, _ in segments) > gpu_us:
            lo = mid
        else:
            hi = mid
    return [(max(us - hi, 0.0), label) for us, label in segments], hi


def by_label(segments):
    acc = defaultdict(lambda: [0, 0.0])
    for us, label in segments:
        acc[label][0] += 1
        acc[label][1] += us
    return sorted(((n, us, label) for label, (n, us) in acc.items()), key=lambda x: -x[1])


def chains(segments, min_count=8, max_len=10, top=12, max_us=30.0):
    """Runs of small dependent steps that repeat in the graph: the candidates for one merged kernel.

    Greedy: take the chain with the most time in it, remove its occurrences, repeat. A step longer than max_us is real work
    and ends a chain. Returns [(count, us per occurrence, [labels])].
    """
    seq = [(us, label) if us <= max_us else None for us, label in segments]
    out = []
    while len(out) < top:
        acc = defaultdict(lambda: [0, 0.0, -1])
        for n in range(2, max_len + 1):
            for i in range(len(seq) - n + 1):
                part = seq[i:i + n]
                if None in part:
                    continue
                key = tuple(label for _, label in part)
                a = acc[key]
                if i < a[2]:
                    continue  # overlaps the previous occurrence
                a[0] += 1
                a[1] += sum(us for us, _ in part)
                a[2] = i + n
        best = max(((a[1], key, a[0]) for key, a in acc.items() if a[0] >= min_count), default=None)
        if best is None:
            break
        us, key, count = best
        out.append((count, us / count, list(key)))
        i = 0
        while i + len(key) <= len(seq):
            part = seq[i:i + len(key)]
            if None not in part and tuple(label for _, label in part) == key:
                seq[i:i + len(key)] = [None]
            i += 1
    return out


def format_report(segments, gpu_us=None, top=25):
    est, off = net(segments, gpu_us)
    total = sum(us for us, _ in est)
    t = f"{len(est)} dependent steps, {sum(us for us, _ in segments) / 1000:.2f} ms with timing"
    if gpu_us is not None:
        t += f", {total / 1000:.2f} ms without ({off:.1f} us per step taken off)"
    t += "\n\n   steps by length            steps        ms\n"
    lo = 0.0
    for hi in (5, 10, 20, 50, float("inf")):
        part = [us for us, _ in est if lo <= us < hi]
        name = f"{lo:.0f} to {hi:.0f} us" if hi < float("inf") else f"over {lo:.0f} us"
        t += f"   {name:22s} {len(part):9d} {sum(part) / 1000:9.3f}\n"
        lo = hi
    t += "\n   repeated chains of small dependent steps\n"
    for count, us, labels in chains(est):
        t += f"   {count * us / 1000:7.3f} ms  {count:4d} x {us:6.1f} us, {len(labels)} steps\n"
        for label in labels:
            t += f"                 {label[:150]}\n"
    t += "\n        ms  count   us each  step\n"
    for n, us, label in by_label(est)[:top]:
        t += f"   {us / 1000:7.3f} {n:6d} {us / n:9.1f}  {label[:150]}\n"
    return t
