#!/bin/sh
# Build a llama-server of a private release plus the changes of this branch, without touching any worktree, index or branch.
#
#   tools/kforge/build_release.sh <release ref> [worktree with more changes ...]
#
# PIN=<ref> overrides the pin, NAME=<dir> the name of the build directory, TARGETS="a b" what is built.
# This working tree (committed or not) is merged with the release, with the pin as the merge base, in the object store
# only. The merged tree is exported to build-release-src/<ref> (ignored by git) and built there. Stops on a conflict.
set -eu

ref=${1:?usage: build_release.sh <release ref> [worktree ...]}
shift
top=$(git rev-parse --show-toplevel)
pin=${PIN:-$(git -C "$top" describe --tags --abbrev=0 --match 'pin/*')}
src=$top/build-release-src/${NAME:-$(echo "$ref" | tr / -)}
mkdir -p "$top/build-release-src"
tmp=$(mktemp -d "$top/build-release-src/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# snapshot <worktree>: its files as a commit that no branch points to, made with an index of its own
snapshot() {
    (
        export GIT_INDEX_FILE="$tmp/index"
        rm -f "$GIT_INDEX_FILE"
        git -C "$1" read-tree HEAD
        git -C "$1" add -A -- ggml src common tools tests
        git -C "$1" commit-tree "$(git -C "$1" write-tree)" -p HEAD -m "working tree of $1"
    )
}

# merge <base> <commit>: merge into $head
merge() {
    if ! git -C "$top" merge-tree --write-tree --merge-base="$1" "$head" "$2" > "$tmp/merge"; then
        echo "conflict between $ref and $2:" >&2
        sed 1d "$tmp/merge" >&2
        exit 2
    fi
    tree=$(head -n 1 "$tmp/merge")
    head=$(git -C "$top" commit-tree "$tree" -p "$head" -p "$2" -m "merged for a build")
}

head=$(git -C "$top" rev-parse "$ref^{commit}")
merge "$pin" "$(snapshot "$top")"
for w in "$@"; do
    mine=$(snapshot "$w")
    merge "$(git -C "$top" merge-base "$head" "$mine")" "$mine"
done

# only write files that changed, so that an existing build directory rebuilds what is needed
mkdir -p "$tmp/new" "$src"
git -C "$top" archive "$tree" | tar -x -C "$tmp/new"
rsync -rlc --delete --exclude /build --exclude '/*.log' "$tmp/new/" "$src/"
echo "merged: $ref + working trees of $top $*"

# no download of the prebuilt web UI from Hugging Face: the measurements do not use it
cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF > "$src/configure.log" 2>&1
cmake --build "$src/build" -j "${JOBS:-6}" --target ${TARGETS:-llama-server} > "$src/build.log" 2>&1 || {
    grep -E "error" "$src/build.log" | head >&2
    exit 1
}
echo "binary: $src/build/bin/llama-server"
