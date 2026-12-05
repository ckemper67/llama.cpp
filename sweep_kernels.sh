#!/bin/bash
# Sweep ggml-metal KERNEL variants by swapping build/bin/libggml-metal.dylib between runs.
#
#   sweep_kernels.sh <sweep-name> <variant> [<variant> ...]
#
# e.g. dbg/sweep_kernels.sh cpy cpy-vec1 cpy-vec4
#      ROUNDS=2 dbg/sweep_kernels.sh mxfp4 N2S2 N4S2 N2S4
#
# Pairs with dbg/build_variant.sh, which builds /tmp/variants/<name>.dylib and refuses to emit
# an artifact whose hash matches an existing one. (This supersedes sweep_mxfp4.sh, which had the
# variant list hard-coded.)
#
# llama-bench links the ggml libs via @rpath to build/bin/, so the kernels that actually run
# come from that one dylib -- copying the executable copies nothing. Swap the dylib.
#
# Rounds are interleaved (A B C A B C), not blocked, so thermal and page-cache drift hit every
# variant equally. One output file per sweep, never a shared path. Never build or run a second
# bench alongside this: prefill is CPU-bound (-ot pins the PLE table to CPU) and unrelated
# compilation depresses pp512 by ~14%.
set -u
NAME=${1:?usage: sweep_kernels.sh <sweep-name> <variant> [<variant> ...]}
shift
[ $# -gt 0 ] || { echo "usage: sweep_kernels.sh <sweep-name> <variant> ..." >&2; exit 1; }
VARIANTS="$*"

HERE=${HERE:-/Users/ckemper/work/llama.cpp/.claude/worktrees/cpu-metal-diff}
BIN=$HERE/build/bin/llama-bench
DYL=$HERE/build/bin/libggml-metal.dylib
M=${MODEL:-/Users/ckemper/Models/dwarfstar/Qwen3.8-Flash-Next-Q4.repacked.gguf}
OT=${OT:-per_layer_token_embd.weight=CPU}
ROUNDS=${ROUNDS:-3}

# refuse to start if anything else is using the GPU
if pgrep -f "llama-bench|llama-cli|llama-roofline|cmake --build" >/dev/null; then
    echo "FATAL: another bench or build is running; measurements would be contaminated" >&2
    pgrep -fl "llama-bench|llama-cli|llama-roofline|cmake --build" | head -5 >&2
    exit 1
fi

mkdir -p /tmp/sweeps
OUT=/tmp/sweeps/${NAME}-$(date +%s).txt
{
  echo "# sweep: $NAME"
  echo "# variants: $VARIANTS"
  echo "# rounds: $ROUNDS   interleaved"
  echo "# model: $M"
  echo "# started: $(date -u +%FT%TZ)"
  for v in $VARIANTS; do
    if [ -f "/tmp/variants/$v.dylib" ]; then
      echo "# $v md5=$(md5 -q "/tmp/variants/$v.dylib")"
    else
      echo "# $v MISSING"
    fi
  done
} > "$OUT"
echo "$OUT" >> /tmp/sweeps/index.txt

for r in $(seq 1 "$ROUNDS"); do
  for v in $VARIANTS; do
    if [ ! -f "/tmp/variants/$v.dylib" ]; then
      echo "round=$r variant=$v MISSING" >> "$OUT"; continue
    fi
    cp "/tmp/variants/$v.dylib" "$DYL"
    # prove the swap took effect before spending a minute on a measurement
    if [ "$(md5 -q "$DYL")" != "$(md5 -q "/tmp/variants/$v.dylib")" ]; then
      echo "round=$r variant=$v SWAP_FAILED" >> "$OUT"; continue
    fi
    res=$("$BIN" -m "$M" -ngl 99 -ot "$OT" -fa 1 -p 512 -n 32 -r 5 2>/dev/null | awk -F'|' '
        /pp512/ {gsub(/^ +| +$/,"",$(NF-1)); pp=$(NF-1)}
        /tg32/  {gsub(/^ +| +$/,"",$(NF-1)); tg=$(NF-1)}
        END {printf "pp512=[%s] tg32=[%s]", pp, tg}')
    echo "round=$r variant=$v $res" >> "$OUT"
  done
done
echo "SWEEP_DONE $OUT"
