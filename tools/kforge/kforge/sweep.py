"""Find wrong kernel choices: time the ops of a model over their sizes and compare the sizes with each other.

No knowledge of the kernels is needed. These rules hold for every op when each size gets a kernel that fits:
- smaller: an op is not slower than the same op with more data;
- split:   n rows in one op are not slower than the same rows in two ops, one after the other.
And one for attention, which reads the KV cache from memory:
- format:  a cache in a smaller format is not slower than the same cache in F16, there are fewer bytes to read.
A size that breaks a rule has a faster kernel (or a faster way to call it) in the backend already.

The ops come from test-export-graph-ops, the times from test-backend-ops perf --test-file. Both must come from one build: the
file has the numbers of the enums of that build. An op is timed on its own, without the fusions of the model graph.
"""

import re
import sqlite3
from collections import namedtuple

Tensor = namedtuple("Tensor", "type ne nb")
Op = namedtuple("Op", "op type ne params srcs name n_tg", defaults=(0,))  # n_tg: how often it is in the graph of one token
Finding = namedtuple("Finding", "rule us other_us excess detail sizes")  # sizes: those it compares

# axis -> (the sizes, the dims that follow it: "dst" or the index of a source, and the dim)
AXES = {
    "FLASH_ATTN_EXT": {
        "kv":   ((64, 256, 512, 768, 1024, 2048, 4096, 8192), ((1, 1), (2, 1), (3, 0))),
        "rows": ((1, 2, 3, 4, 8, 16, 32), ((0, 1), (3, 1), ("dst", 2))),
    },
    "MUL_MAT":    {"rows": ((1, 2, 3, 4, 5, 8, 16, 32), ((1, 1), ("dst", 1)))},
    "MUL_MAT_ID": {"rows": ((1, 2, 3, 4, 5, 8, 16, 32), ((1, 2), (2, 1), ("dst", 2)))},
}
# the sizes that decide the speed of decode and drafts, for a sweep of about a minute
QUICK = {"kv": (256, 768, 1024, 4096), "rows": (1, 2, 3, 4, 5, 8)}


def quick_axes():
    return {op: {a: (tuple(n for n in sizes if n in QUICK[a]), dims) for a, (sizes, dims) in axes.items()} for op, axes in AXES.items()}


def decode_ops(ops):
    """Without the ops that are only in the prompt graph. An export without counts stays as it is.

    A prompt op can have 64 times the work of a decode op, and test-backend-ops repeats it as often: minutes for one case.
    """
    return [o for o in ops if o.n_tg] or ops


def enum_names(header, enum):
    """{number: name} of an enum in ggml.h, without the prefix."""
    body = re.search(r"enum " + enum + r" \{(.*?)\};", header, re.S).group(1)
    body = re.sub(r"//.*|/\*.*?\*/", "", body)
    out, n = {}, 0
    for item in body.split(","):
        m = re.match(r"\s*(\w+)\s*(?:=\s*(-?\d+))?\s*$", item)
        if m:
            n = int(m.group(2)) if m.group(2) else n
            out[n] = m.group(1).replace(enum.upper() + "_", "")
            n += 1
    return out


def parse(line):
    f = line.split()
    v = iter(f)
    num = lambda k: tuple(int(next(v)) for _ in range(k))
    op, typ = num(2)
    ne = num(4)
    params = num(num(1)[0])
    srcs = tuple(Tensor(num(1)[0], num(4), num(4)) for _ in range(num(1)[0]))
    rest = list(v)
    n_tg = sum(int(t[5:]) for t in rest if re.fullmatch(r"n_tg=\d+", t))
    return Op(op, typ, ne, params, srcs, rest[0] if rest else "-", n_tg)


def serialize(o, name=None):
    f = [o.op, o.type, *o.ne, len(o.params), *o.params, len(o.srcs)]
    for s in o.srcs:
        f += [s.type, *s.ne, *s.nb]
    return " ".join(map(str, f)) + " " + (name or o.name)


def resize(t, dim, n):
    """The tensor with ne[dim] = n. Strides that followed from the old size follow from the new one, others (views) stay."""
    ne = list(t.ne)
    ne[dim] = n
    nb = list(t.nb)
    for d in range(max(dim, 1), 3):
        if t.nb[d + 1] == t.nb[d] * t.ne[d]:
            nb[d + 1] = nb[d] * ne[d]
    if dim == 0 and t.nb[1] == t.nb[0] * t.ne[0]:
        nb[1] = nb[0] * n
        for d in range(1, 3):
            if t.nb[d + 1] == t.nb[d] * t.ne[d]:
                nb[d + 1] = nb[d] * ne[d]
    return Tensor(t.type, tuple(ne), tuple(nb))


def with_size(o, dims, n):
    ne, srcs = list(o.ne), list(o.srcs)
    for where, dim in dims:
        if where == "dst":
            ne[dim] = n
        elif where < len(srcs):
            srcs[where] = resize(srcs[where], dim, n)
    return o._replace(ne=tuple(ne), srcs=tuple(srcs))


def size_of(o, dims):
    where, dim = dims[0]
    return o.ne[dim] if where == "dst" else o.srcs[where].ne[dim]


def shape_key(o):
    """Ops with one key take the same time: another layer, or another stride of a dim with one element (a longer cache)."""
    srcs = tuple(s._replace(nb=tuple(nb if ne > 1 or d == 0 else 0 for d, (ne, nb) in enumerate(zip(s.ne, s.nb)))) for s in o.srcs)
    return o._replace(name="", params=(), srcs=srcs, n_tg=0)


def f16_twin(o, op_names, types):
    """The same attention with K and V in F16, None if there is nothing to compare: K and V are not smaller than that."""
    if op_names.get(o.op) != "FLASH_ATTN_EXT":
        return None
    f16 = next((n for n, name in types.items() if name == "F16"), None)
    srcs = list(o.srcs)
    for i in (1, 2):
        t = srcs[i]
        row, row_f16 = min(t.nb[1:]), 2 * t.ne[0]  # the smallest stride is one head of one cell
        if f16 is None or row >= row_f16:
            return None
        srcs[i] = Tensor(f16, t.ne, (2, *(nb * row_f16 // row for nb in t.nb[1:])))
    return o._replace(srcs=tuple(srcs))


def label(o, types):
    return " x ".join(f"{types.get(s.type, s.type)}[{','.join(map(str, s.ne))}]" for s in o.srcs[:3])


def cases(ops, op_names, all_axes=AXES):
    """{(op at the base size, axis): {size: op}}, every combination of the other axes at its small sizes once."""
    out = {}
    bases = {}
    for o in ops:
        axes = all_axes.get(op_names.get(o.op))
        if not axes:
            continue
        base = o
        if any(size_of(base, dims) <= 0 for _, dims in axes.values()):
            continue
        # one row and a short cache are the base, the exported sizes are those of the largest graph
        for sizes, dims in axes.values():
            base = with_size(base, dims, sizes[0])
        first = bases.setdefault(shape_key(base), base._replace(n_tg=0))
        bases[shape_key(base)] = first._replace(n_tg=first.n_tg + o.n_tg)
    for base in bases.values():
        axes = all_axes[op_names[base.op]]
        for name, (sizes, dims) in axes.items():
            others = [a for a in axes if a != name]
            fixed = [base]
            if others:
                o_sizes, o_dims = axes[others[0]]
                picks = (1, 4) if others[0] == "rows" else (256, 1024)
                fixed = [with_size(base, o_dims, p) for p in picks if p in o_sizes]
            for f in fixed:
                out[(f, name)] = {n: with_size(f, dims, n) for n in sizes}
    return out


def read_times(text):
    """{case name: us} from the SQL output of test-backend-ops perf (its CSV output has no times)."""
    start = text.find("CREATE TABLE")
    if start < 0:
        return {}
    text = text[start:]
    db = sqlite3.connect(":memory:")
    try:
        # a run that was stopped ends in the middle of a statement
        db.executescript(text[:text.rfind(");") + 2])
        rows = db.execute("SELECT op_params, time_us FROM test_backend_ops WHERE test_mode = 'perf'").fetchall()
    finally:
        db.close()
    out = {}
    for params, us in rows:
        m = re.search(r"\bname=(\w+)", params)
        if m and float(us) > 0:
            out[m.group(1)] = float(us)
    return out


def check(times, axis, tol=0.10, f16=None):
    """{size: Finding} for the sizes that break a rule by more than tol. times: {size: us}, f16: the same for the F16 twins."""
    out = {}
    for n, us in times.items():
        found = []
        larger = [(t, m) for m, t in times.items() if m > n]
        if larger:
            t, m = min(larger)
            found.append(Finding("smaller", us, t, us - t, f"{axis} {n} is slower than {axis} {m}", (n, m)))
        if axis == "rows":
            splits = [(times[a] + times[n - a], a) for a in times if a <= n - a and n - a in times]
            if splits:
                t, a = min(splits)
                found.append(Finding("split", us, t, us - t, f"{n} rows are slower than {a} + {n - a}", (n, a, n - a)))
        if f16 and n in f16:
            found.append(Finding("format", us, f16[n], us - f16[n], f"{axis} {n} is slower than with an F16 cache", (n,)))
        found = [f for f in found if f.us > f.other_us * (1 + tol)]
        if found:
            out[n] = max(found, key=lambda f: f.excess)
    return out


def sweep(ops, op_names, types, run, tol=0.10, confirm=2, log=lambda s: None, axes=AXES):
    """Time every case, then time the sizes of the findings again and keep what is there after every pass. A finding that is
    clear (3 times the tolerance) after two passes is not timed a third time.

    run: [Op] -> [us or None]. The smallest time of the passes counts: other work only ever adds time.
    Returns [((op, axis), {size: us}, {size: Finding})].
    """
    curves = cases(ops, op_names, axes)
    twins = {k: {n: t for n, t in ((n, f16_twin(o, op_names, types)) for n, o in sizes.items()) if t} for k, sizes in curves.items()}
    flat = list(dict.fromkeys(o for part in (curves, twins) for sizes in part.values() for o in sizes.values()))
    log(f"{len(curves)} curves, {len(flat)} cases")
    best = {o: us for o, us in zip(flat, run(flat)) if us is not None}
    times = lambda sizes: {n: best[o] for n, o in sizes.items() if o in best}
    findings = lambda k: check(times(curves[k]), k[1], tol, times(twins[k]))
    for i in range(confirm):
        again = []
        for k in curves:
            for f in findings(k).values():
                if i > 0 and f.us > f.other_us * (1 + 3 * tol):
                    continue
                again += [curves[k][n] for n in f.sizes]
                if f.rule == "format":
                    again += [twins[k][n] for n in f.sizes]
        again = list(dict.fromkeys(again))
        if not again:
            break
        log(f"pass {i + 2}: {len(again)} cases with a finding")
        for o, us in zip(again, run(again)):
            if us is not None:
                best[o] = min(best[o], us)
    return [(k, times(s), findings(k)) for k, s in curves.items()]


def format_report(results, op_names, types):
    # an op of the decode graph counts as often as it occurs there
    rows = [(max(f.excess for f in found.values()) * max(k[0].n_tg, 1), k, times, found) for k, times, found in results if found]
    n_sizes = sum(len(t) for _, t, _ in results)
    t = f"{len(results)} curves with {n_sizes} timed sizes, {len(rows)} curves with a finding\n"
    for _, (o, axis), times, found in sorted(rows, key=lambda r: -r[0]):
        rest = [f"{a} {size_of(o, d)}" for a, (_, d) in AXES[op_names[o.op]].items() if a != axis]
        t += f"\n{op_names[o.op]} {label(o, types)}" + (f", {', '.join(rest)}" if rest else "")
        t += (f" ({o.n_tg} in the graph of one token)" if o.n_tg else "") + "\n"
        t += "   " + "  ".join(f"{n}: {us:.1f}{'*' if n in found else ''}" for n, us in sorted(times.items())) + f"   (us by {axis})\n"
        for n, f in sorted(found.items()):
            t += f"   {f.us:.1f} us, could be {f.other_us:.1f} ({(f.us / f.other_us - 1) * 100:+.0f}%): {f.detail}\n"
    empty = [k for k, times, _ in results if len(times) < 2]
    if empty:
        t += f"\nnot timed: {len(empty)} curves, the first one {op_names[empty[0][0].op]} {label(empty[0][0], types)}\n"
    return t
