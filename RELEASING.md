# How to build a private llama.cpp release

This is the runbook for a fresh session. The live status (decisions, hashes, open items) is in
`~/work/llama-private-release-plan.md`; the branch rules for day to day work are in
`~/work/llama.cpp/CLAUDE.local.md` (git-ignored). This file covers the release itself.

## The model in one paragraph

Every feature is a branch on ONE pinned upstream commit (tag `pin/<date>`). The release is
`release/<date>`: the pin plus a merge of every feature branch, built from scratch each time by
`release.sh` (git rerere remembers conflict resolutions). Nothing in the release is edited by hand.
To change what is in the release, change a feature branch or `release.manifest`, then rebuild.

## Where things are

| What | Where |
|---|---|
| main checkout (worktrees hang off it) | `~/work/llama.cpp` |
| tooling (this file, `release.sh`, `release.manifest`, records) | branch `private/tooling`, worktree `~/work/llama.cpp-tooling` |
| release worktree (built, not edited) | `~/work/llama.cpp-release`, branch `release/<date>`, build dir `build-release` |
| remotes | `origin` = fork `ckemper67/llama.cpp`, `upstream` = `ggml-org/llama.cpp` |
| plan, decisions, status | `~/work/llama-private-release-plan.md` |
| census and resolution logs (what was split where, why) | `~/work/llama-release-census/` (m1..m7 logs) |
| router (llama-server on port 8090) | launchd agent `com.ckemper.llamarouter`, plist in `~/Library/LaunchAgents`, presets `~/Models/models.ini` |

## Branches (order of the merges is in `release.manifest`)

- `feat/metal-opt`: all generic work (kernels, ops, generic fusions, quant formats, f16 gemm). Base of the model branches.
- `feat/dsv4-metal`, `feat/inkling2`, `feat/qwen-metal`: model-specific work on top of metal-opt.
  `feat/qwen-metal` holds the Qwen3.8-Flash-Next measurement hooks (`LLAMA_MOE_IDS_MODE`,
  `LLAMA_EXTRA_NODES`, `GGML_METAL_NO_GDN_FUSE`) and is where future Qwen-only work goes. Generic kernels
  that were only tuned on Qwen models (q4_K/q5_K mat-vec, small-batch mat-mat, ...) stay in metal-opt.
- `feat/force-exit`: the llama-cli force-quit fix (`_Exit`), independent, in the manifest.
- Independent: `feat/disk-kv-cache`, `feat/backend-async-events`, `feat/dsv4-chat-template`.
- `ext/pr-<n>-<slug>`: third-party upstream PRs (none at the moment).
- `feat/diagnostics`: env-gated profiling, merged last.
- Never in any branch: notes files (DSV4-NOTES.md, DSV4-TODO.md), WIP commits.

## Build a release (the normal case, no new upstream)

```
cd ~/work/llama.cpp-tooling
./release.sh status                 # tips, ahead-of-pin, differs-from-origin, ext branches
./release.sh build                  # release/<today>; --date D, --force to rebuild from scratch
```
- Exit 0: all merges done, record written to `releases/release-<date>.txt`.
- Exit 2: a conflict. The unmerged files are listed. Resolve in `~/work/llama.cpp-release`, `git add`,
  then `./release.sh resume`. rerere records the resolution when the merge commits and replays it
  on the next from-scratch build.
- Branch not on the pin: the script refuses. Rebase that branch onto the pin first.

Known conflict (resolved by the owner's decision, by hand each time): `GGML_OP_COUNT` in
`ggml/src/ggml.c` (two places) and `ggml/include/ggml-rpc.h`, plus the Metal fusion enum in
`ggml-metal-fusion.h`. The merged value is the pin's count plus the ops of both model branches
(110 for pin/2026-12-04: 101 + 1 dsv4-metal + 8 inkling2). Check that the enum, the op-name table
and the op-symbol table in `ggml.c` still agree in order after resolving. rerere replays it if the
conflict text is identical; the count changes whenever the pin or a branch adds an op.

## Check, then tag

```
./release.sh check                  # needs the GPU: run with the sandbox disabled
./release.sh tag                    # annotated tag release-<date> (not pushed)
```
`check` builds everything (Metal on) and runs: ctest `-L main`, `test-backend-ops -b MTL0` in three
configs (default, `GGML_METAL_MUL_MV_MULTI=1`, `GGML_METAL_NVFP4_MV_ALT=1`) and
`test-metal-graph-optimize`; with `LLAMACPP_TEST_MODELFILE` set it also runs `ctest -L model`. A
step passes only on exit status 0; logs are in `releases/check-<date>/`. For 2026-12-05:
ctest 24/24, 22762/22762 in all three configs, graph-optimize 11 OK.

Not done by the script, still to do by hand for every release: a model smoke run (Inkling and DSV4
greedy output unchanged, tg128 against build C = 49.7 tok/s on Inkling; time only on an idle GPU,
the router and other servers off). Upstream's CI model test uses a small Qwen3 0.6B q4_0 via
`LLAMACPP_TEST_MODELFILE`.

## Add a third-party PR

```
./release.sh ext-add <PR number> [slug]    # fetch, rebase onto the pin, create ext/pr-<n>-<slug>
```
The manifest's `ext` line merges every `ext/` branch in PR number order; `skip <branch>` leaves one
out. Nothing else to edit. Conflicts while rebasing onto the pin: resolve in `~/work/llama.cpp-release-ext`,
`git rebase --continue`, then `./release.sh ext-finish <branch>`. To refresh a PR: `ext-add <n> <slug> --force`.
(Tested with fake branches, a conflicting branch, and the real upstream PR 33822.)

## Sync routine (move to a newer upstream)

1. `git fetch upstream`; pick the new pin commit; `git tag pin/<new date> <commit>`; push the tag.
2. Rebase every feature branch onto the new pin, in order: metal-opt first, then the model
   branches (they sit on metal-opt: `git rebase --onto <new metal-opt> <old metal-opt> <branch>`),
   then the independent ones and the `ext/` branches (`ext-add --force` redoes them). Verify each with
   `git range-diff` old vs new, and run the Metal suite on metal-opt before stacking.
3. Edit `pin` in `release.manifest`, commit it on `private/tooling`.
4. `./release.sh build`, `check`, smoke run, `tag`.
5. Any rewritten branch that is already on the fork needs a force-push: ASK the owner first, and use
   `--force-with-lease=<branch>:<old tip>`. Keep a `backup/<branch>-pre-<what>` tag of the old tip.
   Appending commits (fast-forward) needs no force.

## Router (llama-server on port 8090)

The launchd agent runs `~/work/llama.cpp-release/build-release/bin/llama-server --models-preset
~/Models/models.ini --models-max 1 --port 8090`. After a rebuild the binary is replaced in place; restart:
`launchctl kickstart -k gui/$(id -u)/com.ckemper.llamarouter`. To stop it for good:
`launchctl bootout gui/$(id -u)/com.ckemper.llamarouter` (the plist stays; `launchctl bootstrap
gui/$(id -u) ~/Library/LaunchAgents/com.ckemper.llamarouter.plist` loads it again). `KeepAlive` is on:
killing the process alone just restarts it. A backup of the original plist is next to it
(`.bak-20261205`; it pointed at `~/work/llama.cpp/build/bin/llama-server`). Models start on the first
request, e.g. `"model": "qwen-4-35B"` (verified on the release build: answers, MTP drafting on).

## Rules and pitfalls

- Never commit without an explicit request. ASCII only everywhere (code, messages). No Co-Authored-By lines.
  Run `git branch --show-current` before every add, commit or amend.
- Ask before force-pushing anything already on the fork. The owner writes any upstream PR text.
- Metal tests need the sandbox disabled (`dangerouslyDisableSandbox`); git worktree add/remove too.
- Tests must fail when the code is wrong and must not be flaky: mutation-check new kernels and
  fusions (break, see the tests fail, REBUILD after reverting, see them pass: a stale mutated build
  causes false failures), and run new tests 100+ times.
- Timings are only valid on an idle GPU: stop the router and other servers, check running processes.
- The `rtk` hook rewrites shell commands; if the auto-mode classifier says a hook changed the input,
  reissue exactly the rewritten command it quotes. The Gortex hook complains about grep on indexed source
  (use git/build commands or the Read tool).
- Delegation that worked: Haiku for mechanical read-only censuses, Sonnet for scoped ports, Opus for
  the hard ports; the main session verifies every report itself (tips, hygiene, its own suite run).

## Open items

The open decisions and the backlog are in `~/work/llama-private-release-plan.md` (sections 4 and 5), not here. Two things
are specific to the release procedure and easy to forget: the release check must run the whole of ctest (a fix that passed
the Metal suite and graph-optimize still broke test-llama-context under GGML_SCHED_DEBUG_REALLOC=1), and the model smoke
run is not part of release.sh check (set LLAMACPP_TEST_MODELFILE for the ctest model tests; the Inkling and DSV4 greedy and
speed comparisons against the pin are in releases/smoke-*/).
