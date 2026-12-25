# kforge

Tools for making a model fast on one machine, starting with the question where its time goes. Nothing here is specific to a
model: a model is an experiment file.

## The timeline (`GGML_TRACE`)

    GGML_TRACE=out.jsonl llama-server ...
    tools/kforge/kforge.py report out.jsonl [--chrome out.json]

Host spans (graph build, input copies, one span per scheduler split, waiting, sampling, drafting) and the GPU time of every
Metal command buffer are recorded on one clock. `report` splits the server steps into one-token, verify (a checked draft) and
prompt steps and gives every microsecond to the innermost host span, separately for "GPU busy" and "GPU idle":

- host time while the GPU is busy is hidden behind it and costs nothing;
- host time while the GPU is idle is what the step pays for the host: the first column is the list of things to remove;
- GPU busy time is what kernels and fusions can improve.

`explained` is the share of the step that is covered by a named span. The Chrome trace opens in ui.perfetto.dev.

Limits: small GPU copies back to the host are not recorded and show up as waiting with an idle GPU. Command buffers are the
finest GPU unit here (use `GGML_METAL_OP_PROFILE` of feat/diagnostics for single ops). A
separate draft model has the tag `main` like the target; only MTP contexts have their own tag. With several busy slots a step
mixes their work, so measure with one.

## Measuring

    tools/kforge/build_release.sh release/<date>          # release + this branch, in a directory of its own
    tools/kforge/kforge.py measure experiments/<name>.json --binary <llama-server> --window 45

The runner takes the server arguments of the model from the router, so the measured setup is the served one, and starts a
private server per scenario (without the served disk cache). `--window` stops the router for the measurement:

- it refuses while a request is running;
- it starts the router again after the last scenario, after an error and after ctrl-C;
- it stops early when the next scenario does not fit into the window.

One line per kind of step is printed; the full reports go to `report.txt` in the result directory (`--full` prints them).
Compare the GPU milliseconds of two scenarios, not tokens per second: a changed kernel rounds differently, so other drafts are
accepted. Alternate the scenarios (old, new, old, new) to see drift.

`build_release.sh <release ref> <worktree> ...` also merges the uncommitted work of other worktrees into the measured build.

`--no-window` leaves the router alone; it is for functional tests, its timings are not valid. `--dry-run` prints the commands.
A scenario with `"control": true` also runs without tracing, to show what the tracing itself costs.

## Single kernels

    GGML_METAL_OP_PROFILE=1 GGML_METAL_OP_SEQ=ops.seq llama-server ...     # see experiments/qwen4-kernels.json
    tools/kforge/kforge.py kernels ops.seq --gpu-ms <GPU ms of the step without the profiler>

`kernels` ranks the steps by kernel and finds the chains of dependent steps that repeat, which are the candidates for a fusion.
Timing every step makes it slower, by different amounts: use the profile to find candidates, and confirm the size of a gain with
`measure` (Qwen4 expert mat-muls: 47 us in the profile, 38 us in a benchmark with cold weights).

    tools/kforge/kforge.py window --minutes 15 -- tools/kforge/kforge.py sweep --model <gguf> --build <build directory>

`sweep` finds sizes for which the backend picks a slow kernel. It exports the ops of the model, times the matrix products and the
attention over their sizes (rows, length of the KV cache) and reports each size that is slower than a larger one, or slower than
the same rows in two parts, or slower than the same attention with an F16 cache. The build directory needs `test-export-graph-ops` and `test-backend-ops`; pass the cache types of the
served model with `--export-args="-ctk q8_0 -ctv q8_0"`. Ops are timed alone, without the fusions of the graph. The findings are
sorted by the time lost in one op times its count in the graph of one token. 1 row is decode, 2 to 4 rows are drafts, more are
short prompts and only timed with `--all-sizes`, as are the ops that only the
prompt graph has. A model that fuses the op runs another kernel than the sweep: confirm a finding with `steps` or `measure` first (Qwen4: 3.9 ms
per draft step in the sweep, 0.4 ms in the model).

    tools/kforge/kforge.py steps --model <name in the router> --build <build directory> --window 10

`steps` applies the same rules to the kernels of the real model. It loads the model with the arguments of the router, decodes
1, 2, 3, 4, 5 and 8 tokens at several KV lengths (`llama-kforge-steps`), and takes the time of every merged kernel from the profiler
(`GGML_METAL_OP_UNITS`, the build needs `feat/diagnostics`). A graph node is the same work at every token count, so its times
can be compared: 3 rows must not be slower than 1 + 2. It also lists what is merged at one token count and not at another:
the encoder may leave out a merge that the plan allows, but it is worth a look. The tokens are random, the experts of a MoE are spread wider than with text. `sweep` sees more sizes and compares with
an F16 cache, `steps` sees every kind of op as it really runs. `--units <file>` reports an earlier run again.

    mkdir dump; GGML_METAL_PIPELINE_DUMP=dump llama-server ...             # and one request, so that all pipelines are used
    tools/kforge/kforge.py spills dump

`spills` finds kernels for which the compiler ran out of registers and keeps values in memory. It reads the GPU code of the
pipelines that the run used (Apple7 and Apple8), so fusions and function constants are those of the model; it times nothing and
needs no idle GPU. A stack access in a loop costs the most. The usual reason is a loop that is unrolled too far. It needs a
checkout of https://github.com/dougallj/applegpu with its `compiler_explorer_tools` built (`--applegpu`).

    tools/kforge/kforge.py window --minutes 2 -- <command>                 # any command with the router down

For kernel sweeps with `test-backend-ops perf` or `llama-roofline`. After the time the command and its children are killed.

A rule of thumb for this hardware (M1 Ultra, from `llama-roofline`): a dependent dispatch costs 3.2 us however small it is,
weights are read at up to 707 GB/s, mat-muls reach 16.3 TFLOPS.

## Tests

    python3 -m unittest discover -s tools/kforge/tests
    ctest --test-dir build -R test-trace
