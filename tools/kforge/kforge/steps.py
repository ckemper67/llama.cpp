"""Find slow kernels in the steps of the real model: time every merged kernel at several token counts and KV lengths.

llama-kforge-steps decodes 1, 2, 3 .. tokens per step, the Metal profiler writes the time of every kernel with the graph node
it starts at. What is merged does not depend on the token count, so a node is the same work in all of these steps, and the
rules of the sweep hold for it: more rows are not faster than fewer, and n rows are not slower than two smaller steps.
Unlike the sweep this sees the merged kernels, every kind of op and the real tensors, but not other cache formats.
"""

import re
from collections import Counter, defaultdict, namedtuple

from . import kernels, sweep

Step = namedtuple("Step", "depth rows wall units")   # units: {(graph of the step, node): (us, label)}
Group = namedtuple("Group", "label n times finding")  # n: how often it is in a step, times: {size: us of one}

SHAPE = re.compile(r" (\[[-\d,]+\]|kv=\d+ n_kv_max=-?\d+)$")


def load(path):
    """The steps in the order they ran, without those that only filled the cache."""
    steps, units, graphs = [], {}, {}
    with open(path) as f:
        for i, line in enumerate(f, 1):
            p = line.rstrip("\n").split("\t")
            try:
                if p[0] == "#":
                    depth, rows, wall = map(int, p[1:])
                    if depth >= 0:
                        steps.append(Step(depth, rows, wall, units))
                    units, graphs = {}, {}
                else:
                    g = graphs.setdefault(int(p[0]), len(graphs))
                    units[(g, int(p[3]))] = (float(p[4]), kernels.normalize(p[5]))
            except (ValueError, IndexError) as e:
                raise ValueError(f"{path}:{i}: not a line of GGML_METAL_OP_UNITS: {e}") from None
    return steps


def kind(label):
    """What is merged, without the shape."""
    return SHAPE.sub("", label)


def fastest(steps):
    """{(depth, rows): {unit: (us, label)}}, the smallest time of the repeats. Other work only ever adds time."""
    out = {}
    for s in steps:
        best = out.setdefault((s.depth, s.rows), {})
        for u, (us, label) in s.units.items():
            if u not in best or us < best[u][0]:
                best[u] = (us, label)
    return out


def merge_differences(steps):
    """[([rows], {kind: count} only with the fewest rows, {kind: count} only with these)], the same difference once.

    Only merges that are in every step of a size: one that is cut where two command buffers meet comes and goes.
    """
    always, ever = {}, defaultdict(set)
    for s in steps:
        k = s.depth, s.rows
        now = {(u, kind(label)) for u, (_, label) in s.units.items()}
        always[k] = always[k] & now if k in always else now
        ever[k] |= now
    out = defaultdict(set)
    first = min((rows for _, rows in always), default=0)
    for depth, rows in sorted(always):
        k, base = (depth, rows), (depth, first)
        a, b = always[base] - ever[k], always[k] - ever[base]
        if a or b:
            out[tuple(tuple(sorted(Counter(x for _, x in y).items())) for y in (a, b))].add(rows)
    return [(sorted(rows), dict(a), dict(b)) for (a, b), rows in out.items()]


def by_occurrence(units):
    """{(label without the KV length, n): (us, label)} for the n-th unit of a label. The order of the nodes changes with the KV
    length, so a node number is the same work only within one length."""
    seen, out = Counter(), {}
    for _, (us, label) in sorted(units.items()):
        k = re.sub(r"kv=\d+", "kv", label)
        out[(k, seen[k])] = us, label
        seen[k] += 1
    return out


def groups(best, axis, fixed, tol=0.10):
    """Curves over the rows at one depth, or over the depths ("kv") at one row count. Equal layers are one group."""
    if axis == "rows":
        at = {r: units for (d, r), units in best.items() if d == fixed}
    else:
        at = {d: by_occurrence(units) for (d, r), units in best.items() if r == fixed}
    acc = defaultdict(list)
    for u in set.intersection(*(set(x) for x in at.values())) if at else ():
        labels = {n: units[u][1] for n, units in at.items()}
        if len({kind(x) for x in labels.values()}) == 1:
            acc[tuple(sorted(labels.items()))].append({n: units[u][0] for n, units in at.items()})
    out = []
    for labels, curves in acc.items():
        times = {n: sum(c[n] for c in curves) / len(curves) for n, _ in labels}
        out.append(Group(labels[0][1], len(curves), times, sweep.check(times, axis, tol)))
    return out


def findings(best, tol=0.10, min_us=20.0):
    """[(us per step that could go, axis, fixed, group)], the largest first. min_us: smaller ones are left out.

    The same kernel is one finding, at the KV length (the rows) where it is worst.
    """
    out = {}
    for axis, i in (("rows", 0), ("kv", 1)):
        for fixed in sorted({k[i] for k in best}):
            for g in groups(best, axis, fixed, tol):
                worst = max((f.excess for f in g.finding.values()), default=0.0) * g.n
                key = axis, re.sub(r"\d+", "", g.label) if axis == "kv" else g.label
                if worst >= min_us and worst > out.get(key, (0,))[0]:
                    out[key] = worst, axis, fixed, g
    return sorted(out.values(), key=lambda x: -x[0])


def format_report(steps, tol=0.10, min_us=20.0, top=20):
    best = fastest(steps)
    t = "us of all kernels of a step, each timed on its own (the fastest of the repeats)\n"
    for depth in sorted({d for d, _ in best}):
        t += f"   KV {depth}: " + "  ".join(f"{r} rows {sum(us for us, _ in units.values()):.0f}"
                                          for (d, r), units in sorted(best.items()) if d == depth) + "\n"
    first = min((r for _, r in best), default=0)
    for rows, a, b in merge_differences(steps):
        rows = ", ".join(map(str, rows))
        t += f"NOTE: merged differently with {rows} rows than with {first}\n"
        for name, c in ((first, a), (rows, b)):
            t += "".join(f"      {name}: {n} x {k}\n" for k, n in sorted(c.items(), key=lambda x: -x[1])[:5])
    found = findings(best, tol, min_us)
    t += f"\n{len(found)} findings of {min_us:.0f} us per step and more\n"
    for worst, axis, fixed, g in found[:top]:
        where = f"KV {fixed}" if axis == "rows" else f"{fixed} rows"
        t += f"\n{g.n} x {g.label}, {where}: up to {worst:.0f} us per step\n"
        t += "   " + "  ".join(f"{n}: {us:.1f}{'*' if n in g.finding else ''}" for n, us in sorted(g.times.items())) + f"   (us by {axis})\n"
        for n, f in sorted(g.finding.items()):
            t += f"   {f.us:.1f} us, could be {f.other_us:.1f}: {f.detail}\n"
    return t
