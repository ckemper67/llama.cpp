#!/bin/sh
# Build a llama-server of a private release plus the changes of this branch, without touching any worktree, index or branch.
#
#   tools/kforge/build_release.sh <release ref> [pin ref]
#
# This working tree (committed or not) is merged with the release, with the pin as the merge base, in the object store
# only. The merged tree is exported to build-release-src/<ref> (ignored by git) and built there. Stops on a conflict.
set -eu

ref=${1:?usage: build_release.sh <release ref> [pin ref]}
top=$(git rev-parse --show-toplevel)
pin=${2:-$(git -C "$top" describe --tags --abbrev=0 --match 'pin/*')}
src=$top/build-release-src/$(echo "$ref" | tr / -)
mkdir -p "$top/build-release-src"
tmp=$(mktemp -d "$top/build-release-src/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# the working tree as a commit that no branch points to, made with an index of its own
export GIT_INDEX_FILE="$tmp/index"
git -C "$top" read-tree HEAD
git -C "$top" add -A -- ggml src common tools tests
mine=$(git -C "$top" commit-tree "$(git -C "$top" write-tree)" -p HEAD -m "kforge working tree")
unset GIT_INDEX_FILE

if ! git -C "$top" merge-tree --write-tree --merge-base="$pin" "$ref" "$mine" > "$tmp/merge"; then
    echo "conflict between $ref and this branch:" >&2
    sed 1d "$tmp/merge" >&2
    exit 2
fi
tree=$(head -n 1 "$tmp/merge")

# only write files that changed, so that an existing build directory rebuilds what is needed
mkdir -p "$tmp/new" "$src"
git -C "$top" archive "$tree" | tar -x -C "$tmp/new"
rsync -rlc --delete --exclude /build --exclude '/*.log' "$tmp/new/" "$src/"
echo "merged: $ref + working tree of $(git -C "$top" branch --show-current), base $pin"

cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release > "$src/configure.log" 2>&1
cmake --build "$src/build" -j "${JOBS:-6}" --target llama-server > "$src/build.log" 2>&1 || {
    grep -E "error" "$src/build.log" | head >&2
    exit 1
}
echo "binary: $src/build/bin/llama-server"
