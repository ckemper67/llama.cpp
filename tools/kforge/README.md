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

`--no-window` leaves the router alone; it is for functional tests, its timings are not valid. `--dry-run` prints the commands.
A scenario with `"control": true` also runs without tracing, to show what the tracing itself costs.

## Tests

    python3 tools/kforge/tests/test_trace.py
    python3 tools/kforge/tests/test_measure.py
    ctest --test-dir build -R test-trace
