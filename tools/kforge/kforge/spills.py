"""Find compiled kernels that spill: the compiler ran out of registers and keeps values in memory.

A spill does not show in the source and no test fails, the kernel is only slow (flash attention with a q8_0 KV and heads of 256
had 343 stack accesses and took 5 times as long as without them). GGML_METAL_PIPELINE_DUMP=<dir> makes the Metal backend write
the GPU code of every pipeline that a run uses, with the function constants of that run. This module counts the stack accesses.

The code is read with https://github.com/dougallj/applegpu, which knows the instructions of Apple7 and Apple8 (M1, M2).
"""

import collections
import json
import os
import subprocess
import sys

Kernel = collections.namedtuple("Kernel", "file base name")
Count = collections.namedtuple("Count", "loads stores in_loop instructions unknown")


def load_index(text):
    """The kernels of an index.tsv, each name once (every context of a run has pipelines of its own)."""
    out = {}
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) == 3:
            out.setdefault(f[2], Kernel(*f))
    return list(out.values())


def count(lines):
    """lines: [(address, mnemonic, address of the jump target or None)] of one kernel."""
    loops = [(target, pc) for pc, _, target in lines if target is not None and target <= pc]
    stack = [(pc, m) for pc, m, _ in lines if m in ("stack_load", "stack_store")]
    return Count(
        loads=sum(m == "stack_load" for _, m in stack),
        stores=sum(m == "stack_store" for _, m in stack),
        in_loop=sum(any(a <= pc <= b for a, b in loops) for pc, _ in stack),
        instructions=len(lines),
        unknown=sum(m == "?" for _, m, _ in lines))


def decode(code, applegpu):
    """The instructions of a kernel up to its last stop."""
    out = []
    p = 0
    while p < len(code):
        n = applegpu.opcode_to_number(code[p:])
        if n & 0xFFFFFFFF == 0:
            break
        size, name, target = 2, "?", None
        for d in applegpu.instruction_descriptors:
            if d.matches(n):
                size = d.decode_size(n)
                name = d.decode_mnem(n).split(".")[0]
                if name.startswith("jmp"):
                    # the operand is printed as the absolute address
                    word = str(d.disassemble(n, pc=p)).split()[-1]
                    try:
                        target = int(word, 0)
                    except ValueError:
                        pass
                break
        out.append((p, name, target))
        p += size
    while out and out[-1][1] == "trap":
        out.pop()
    return out


def scan_file(path, tools, applegpu):
    extractor = os.path.join(tools, "compiler_explorer_tools", "metal-archive-extractor")
    try:
        shader = subprocess.run([extractor, "--extract-compute", "-", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        names = subprocess.run([extractor, "--list-shaders", "-"], input=shader, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout.decode()
        total = None
        for line in names.splitlines():
            name = line.partition(" ")[2].strip()
            if not name or name == "_agc.main.constant_program":
                continue
            code = subprocess.run([extractor, "--extract-named-shader", name, "--output", "-", "-"], input=shader,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
            c = count(decode(code, applegpu))
            total = c if total is None else Count(*(a + b for a, b in zip(total, c)))
        return total
    except (subprocess.CalledProcessError, OSError):
        return None


def scan(directory, tools):
    """[(Kernel, Count or None)] for a directory written by GGML_METAL_PIPELINE_DUMP."""
    with open(os.path.join(directory, "index.tsv")) as f:
        kernels = load_index(f.read())
    paths = [os.path.join(directory, k.file) for k in kernels]

    # the disassembler is slow: one process per core, each with every n-th file
    n = max(min(os.cpu_count() or 1, len(paths)), 1)
    workers = [subprocess.Popen([sys.executable, os.path.abspath(__file__), tools, *paths[i::n]], stdout=subprocess.PIPE, text=True) for i in range(n)]
    counts = {}
    for w in workers:
        out = w.communicate()[0]
        if w.returncode != 0:
            raise RuntimeError(f"a worker ended with {w.returncode}")
        counts.update(json.loads(out))
    return [(k, Count(*counts[p]) if counts[p] else None) for k, p in zip(kernels, paths)]


def format_report(results, top=25):
    read = [(k, c) for k, c in results if c is not None and c.instructions]
    found = sorted((r for r in read if r[1].loads + r[1].stores), key=lambda r: (-r[1].in_loop, -(r[1].loads + r[1].stores)))
    t = f"{len(results)} kernels, {len(found)} with stack accesses\n"
    if found:
        t += "\n  in loops   loads  stores   instructions   kernel\n"
        for k, c in found[:top]:
            t += f"  {c.in_loop:8d}  {c.loads:6d}  {c.stores:6d}   {c.instructions:12d}   {k.name}\n"
        if len(found) > top:
            t += f"  and {len(found) - top} more\n"
    if len(read) < len(results):
        t += f"\nNOTE: {len(results) - len(read)} kernels could not be read, the first one is {next(k.name for k, c in results if c is None or not c.instructions)}\n"
    unknown = sum(c.unknown for _, c in read)
    total = sum(c.instructions for _, c in read)
    if unknown > 0.02 * total:
        t += f"\nNOTE: {unknown} of {total} instructions are not known to the disassembler, spills can be missing\n"
    return t


def main():
    tools, paths = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, tools)
    import applegpu
    json.dump({p: scan_file(p, tools, applegpu) for p in paths}, sys.stdout)


if __name__ == "__main__":
    main()
