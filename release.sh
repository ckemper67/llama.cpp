#!/usr/bin/env bash
# Builds the private llama.cpp release from the pin plus the branches listed in release.manifest.
#
#   release.sh status                       what the manifest would merge and the state of every branch
#   release.sh build [--date D] [--force]   build release/<D> from the pin (D defaults to today)
#   release.sh resume                       continue after resolving a conflict by hand
#   release.sh check                        build the release and run the tests (needs the GPU, no sandbox)
#   release.sh tag                          tag the release head as release-<D>
#   release.sh ext-add <PR> [slug] [--force]  turn an open upstream PR into ext/pr-<PR>-<slug> on the pin
#   release.sh ext-finish <branch>          after resolving an ext-add rebase conflict
#
# Third-party PRs: ext-add creates the branch, the "ext" line of the manifest merges every ext/ branch,
# "skip <branch>" leaves one out. With no ext/ branch the release is built without any.
#
# Environment: LLAMA_REPO (main checkout), RELEASE_WORKTREE (where the release is built),
# RELEASE_OUT (records and logs), RELEASE_MANIFEST.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MANIFEST=${RELEASE_MANIFEST:-$HERE/release.manifest}
REPO=${LLAMA_REPO:-$HOME/work/llama.cpp}
RELDIR=${RELEASE_WORKTREE:-$HOME/work/llama.cpp-release}
OUTDIR=${RELEASE_OUT:-$HERE/releases}
UPSTREAM_SLUG=ggml-org/llama.cpp

die()  { echo "release.sh: $*" >&2; exit 1; }
info() { echo "$*"; }
g()    { git -C "$REPO" "$@"; }
r()    { git -C "$RELDIR" "$@"; }

# ---- manifest -----------------------------------------------------------------------------------

PIN=""
ITEMS=""
SKIPS=""

parse_manifest() {
    [ -f "$MANIFEST" ] || die "no manifest at $MANIFEST"
    local line kind val
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        set -- $line
        [ $# -eq 0 ] && continue
        kind=$1; val=${2:-}
        case "$kind" in
            pin)   [ -n "$val" ] || die "manifest: pin needs a tag"; PIN=$val ;;
            merge) [ -n "$val" ] || die "manifest: merge needs a branch"; ITEMS="$ITEMS$kind	$val
" ;;
            ext)   ITEMS="$ITEMS$kind	-
" ;;
            skip)  [ -n "$val" ] || die "manifest: skip needs a branch"; SKIPS="$SKIPS$val
" ;;
            *)     die "manifest: unknown line '$line'" ;;
        esac
    done < "$MANIFEST"
    [ -n "$PIN" ] || die "manifest has no pin line"
    PIN_COMMIT=$(g rev-parse --verify -q "$PIN^{commit}") || die "pin $PIN does not exist"
}

is_skipped() { printf '%s' "$SKIPS" | grep -qxF -- "$1"; }

# ext/pr-<n>-<slug> branches in PR number order, minus the skipped ones
ext_branches() {
    local all b n
    all=$(g for-each-ref --format='%(refname:short)' refs/heads/ext/)
    [ -z "$all" ] && return 0
    for b in $all; do
        case "$b" in
            ext/pr-[0-9]*-*) ;;
            *) die "bad ext branch name '$b' (want ext/pr-<n>-<slug>)" ;;
        esac
    done
    for b in $all; do
        is_skipped "$b" && continue
        n=${b#ext/pr-}; n=${n%%-*}
        echo "$n $b"
    done | sort -n | while read -r _ b; do echo "$b"; done
}

# every branch to merge, in order
expand_branches() {
    local kind val
    while IFS=$'\t' read -r kind val; do
        [ -z "$kind" ] && continue
        case "$kind" in
            merge) echo "$val" ;;
            ext)   ext_branches ;;
        esac
    done <<EOF
$ITEMS
EOF
}

preflight_branch() {
    local b=$1
    g rev-parse --verify -q "refs/heads/$b" >/dev/null || die "branch $b does not exist locally"
    g merge-base --is-ancestor "$PIN_COMMIT" "refs/heads/$b" \
        || die "branch $b is not based on $PIN ($(g rev-parse --short "$PIN_COMMIT")); rebase it onto the pin first"
}

# ---- status -------------------------------------------------------------------------------------

cmd_status() {
    parse_manifest
    local branches b ahead tip o note
    branches=$(expand_branches)
    info "pin: $PIN -> $(g rev-parse --short "$PIN_COMMIT")  (upstream/master is $(g rev-list --count "$PIN_COMMIT..upstream/master" 2>/dev/null || echo '?') commits ahead)"
    local n_ext=0
    for b in $branches; do
        case "$b" in ext/*) n_ext=$((n_ext + 1)) ;; esac
        if ! g rev-parse --verify -q "refs/heads/$b" >/dev/null; then
            info "  MISSING   $b"; continue
        fi
        tip=$(g rev-parse --short "refs/heads/$b")
        ahead=$(g rev-list --count "$PIN_COMMIT..refs/heads/$b")
        note=""
        g merge-base --is-ancestor "$PIN_COMMIT" "refs/heads/$b" || note="$note NOT-ON-PIN"
        if g rev-parse --verify -q "refs/remotes/origin/$b" >/dev/null; then
            o=$(g rev-parse --short "refs/remotes/origin/$b")
            [ "$o" = "$tip" ] || note="$note origin=$o"
        else
            note="$note not-on-origin"
        fi
        info "  $tip  +$ahead  $b$note"
        case "$b" in ext/*) info "            $(g config --get "branch.$b.description" || true)" ;; esac
    done
    info "third-party (ext/) branches in the release: $n_ext"
    local skipped
    skipped=$(g for-each-ref --format='%(refname:short)' refs/heads/ext/ | while read -r b; do if is_skipped "$b"; then echo "$b"; fi; done)
    [ -z "$skipped" ] || info "skipped ext/ branches: $skipped"
}

# ---- build --------------------------------------------------------------------------------------

BRANCHES=""
RERERE_USED=""
LOG=/dev/null

report_conflict() {
    local b=$1 files
    files=$(r diff --name-only --diff-filter=U)
    echo "CONFLICT while merging $b. Unmerged files:" >&2
    echo "$files" | sed 's/^/    /' >&2
    echo "Resolve them in $RELDIR, git add them, then run: release.sh resume" >&2
    echo "(git rerere records the resolution when the merge is committed)" >&2
    exit 2
}

# a merge stopped earlier: commit it when nothing is left unmerged
finish_pending() {
    local b=${1:-the pending merge}
    r rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1 || return 1
    if [ -n "$(r diff --name-only --diff-filter=U)" ]; then
        report_conflict "$b"
    fi
    r commit -q --no-edit
    return 0
}

merge_all() {
    local b
    finish_pending && info "committed the merge that was waiting"
    for b in $BRANCHES; do
        preflight_branch "$b"
        if r merge-base --is-ancestor "refs/heads/$b" HEAD; then
            info "already in the release: $b"
            continue
        fi
        info "merging $b"
        if r -c rerere.autoupdate=true merge --no-ff -m "Merge $b into the release" "refs/heads/$b" >>"$LOG" 2>&1; then
            continue
        fi
        if r rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1; then
            if [ -z "$(r diff --name-only --diff-filter=U)" ]; then
                r commit -q --no-edit
                RERERE_USED="$RERERE_USED $b"
                info "  conflicts in $b were resolved by rerere"
            else
                report_conflict "$b"
            fi
        else
            tail -20 "$LOG" >&2
            die "merging $b failed without a merge in progress"
        fi
    done
}

write_record() {
    local date=$1 b o head desc
    mkdir -p "$OUTDIR"
    head=$(r rev-parse HEAD)
    {
        echo "release: release/$date"
        echo "head:    $head"
        echo "built:   $(date '+%Y-%m-%d %H:%M:%S')"
        echo "pin:     $PIN -> $PIN_COMMIT"
        echo "manifest: $(basename "$MANIFEST")"
        echo
        echo "merged, in order:"
        for b in $BRANCHES; do
            o=$(g rev-parse --short "refs/heads/$b")
            echo "  $o  $b"
            case "$b" in
                ext/*) desc=$(g config --get "branch.$b.description" || true); [ -z "$desc" ] || echo "          $desc" ;;
            esac
        done
        echo
        echo "conflicts resolved from rerere:${RERERE_USED:- none}"
        echo "third-party branches: $(printf '%s\n' $BRANCHES | grep -c '^ext/' || true)"
    } > "$OUTDIR/release-$date.txt"
    info "record: $OUTDIR/release-$date.txt"
}

cmd_build() {
    local date force=0
    date=$(date +%Y-%m-%d)
    while [ $# -gt 0 ]; do
        case "$1" in
            --date)  date=${2:?--date needs a value}; shift 2 ;;
            --force) force=1; shift ;;
            *) die "build: unknown argument $1" ;;
        esac
    done
    parse_manifest
    BRANCHES=$(expand_branches)
    local rb=release/$date b
    for b in $BRANCHES; do preflight_branch "$b"; done

    if g rev-parse --verify -q "refs/heads/$rb" >/dev/null; then
        [ $force -eq 1 ] || die "$rb already exists; use --force to rebuild it from scratch, or resume"
    fi
    if [ -e "$RELDIR" ]; then
        [ $force -eq 1 ] || die "$RELDIR already exists; use --force to replace it"
        g worktree remove --force "$RELDIR" || die "could not remove $RELDIR"
    fi
    g rev-parse --verify -q "refs/heads/$rb" >/dev/null && g branch -D "$rb" >/dev/null

    g config rerere.enabled true
    mkdir -p "$OUTDIR"
    LOG=$OUTDIR/build-$date.log
    : > "$LOG"
    g worktree add -q -b "$rb" "$RELDIR" "$PIN_COMMIT"
    info "release/$date from $PIN ($(g rev-parse --short "$PIN_COMMIT")), worktree $RELDIR"
    [ -n "$BRANCHES" ] || info "(the manifest merges nothing)"
    merge_all
    write_record "$date"
    info "done: $rb at $(r rev-parse --short HEAD)"
}

cmd_resume() {
    parse_manifest
    BRANCHES=$(expand_branches)
    [ -d "$RELDIR" ] || die "no release worktree at $RELDIR"
    local rb
    rb=$(r branch --show-current)
    case "$rb" in release/*) ;; *) die "$RELDIR is on '$rb', not a release/ branch" ;; esac
    mkdir -p "$OUTDIR"
    LOG=$OUTDIR/build-${rb#release/}.log
    merge_all
    write_record "${rb#release/}"
    info "done: $rb at $(r rev-parse --short HEAD)"
}

# ---- check and tag ------------------------------------------------------------------------------

cmd_check() {
    [ -d "$RELDIR" ] || die "no release worktree at $RELDIR (run build first)"
    local rb date dir B fails=0 jobs
    rb=$(r branch --show-current)
    case "$rb" in release/*) ;; *) die "$RELDIR is on '$rb', not a release/ branch" ;; esac
    r rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1 && die "a merge is still in progress in $RELDIR"
    date=${rb#release/}
    dir=$OUTDIR/check-$date
    mkdir -p "$dir"
    B=build-release
    jobs=$(sysctl -n hw.ncpu 2>/dev/null || echo 8)

    : > "$dir/summary.txt"
    step() { # name, command...; the exit status of the command decides, recorded in summary.txt
        local name=$1; shift
        if "$@" > "$dir/$name.log" 2>&1; then
            info "  ok    $name"; echo "ok $name" >> "$dir/summary.txt"
        else
            info "  FAIL  $name  (see $dir/$name.log)"; echo "FAIL $name" >> "$dir/summary.txt"
        fi
    }
    ( cd "$RELDIR"
      step configure cmake -B "$B" -DGGML_METAL=ON -DLLAMA_CURL=OFF ${CMAKE_ARGS:-}
      step build     cmake --build "$B" -j "$jobs"
    ) || true
    grep -q '^FAIL' "$dir/summary.txt" && die "configure or build failed (see $dir)"
    ( cd "$RELDIR/$B"
      step ctest-main       ctest -C Release --output-on-failure -L main -E test-opt
      step backend-ops      ./bin/test-backend-ops test -b MTL0
      step backend-ops-multi env GGML_METAL_MUL_MV_MULTI=1 ./bin/test-backend-ops test -b MTL0
      step backend-ops-nvfp4 env GGML_METAL_NVFP4_MV_ALT=1 ./bin/test-backend-ops test -b MTL0
      step graph-optimize   ./bin/test-metal-graph-optimize
      if [ -n "${LLAMACPP_TEST_MODELFILE:-}" ]; then
          step ctest-model  ctest -C Release --output-on-failure -L model
      else
          info "  skip  ctest-model (LLAMACPP_TEST_MODELFILE is not set)"
      fi
    ) || true
    fails=$(grep -c '^FAIL' "$dir/summary.txt" || true)
    info "logs: $dir; failed steps: $fails"
    info "(test-backend-ops prints e.g. '22614/22614 tests passed' in its log; a step is ok only if its exit status was 0)"
    [ "$fails" -eq 0 ] || exit 1
}

cmd_tag() {
    [ -d "$RELDIR" ] || die "no release worktree at $RELDIR"
    local rb date
    rb=$(r branch --show-current)
    case "$rb" in release/*) ;; *) die "$RELDIR is on '$rb', not a release/ branch" ;; esac
    r rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1 && die "a merge is still in progress"
    date=${rb#release/}
    r tag -a "release-$date" -m "private release $date" HEAD
    info "tagged release-$date at $(r rev-parse --short HEAD) (not pushed)"
}

# ---- third-party PRs ----------------------------------------------------------------------------

slugify() { tr '[:upper:]' '[:lower:]' | sed -e 's/[^a-z0-9]\{1,\}/-/g' -e 's/^-//' -e 's/-$//' | cut -c1-40 | sed 's/-$//'; }

cmd_ext_add() {
    local n="" slug="" force=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --force) force=1; shift ;;
            *) if [ -z "$n" ]; then n=$1; elif [ -z "$slug" ]; then slug=$1; else die "ext-add: unexpected argument $1"; fi; shift ;;
        esac
    done
    case "$n" in ''|*[!0-9]*) die "usage: release.sh ext-add <PR number> [slug] [--force]" ;; esac
    parse_manifest
    if [ -z "$slug" ]; then
        command -v gh >/dev/null 2>&1 || die "no slug given and gh is not installed"
        slug=$(gh pr view "$n" --repo "$UPSTREAM_SLUG" --json title -q .title | slugify) || die "could not read the title of PR $n"
        [ -n "$slug" ] || die "empty slug for PR $n"
    fi
    local branch=ext/pr-$n-$slug old tmp=$RELDIR-ext
    old=$(g for-each-ref --format='%(refname:short)' "refs/heads/ext/pr-$n-*")
    if [ -n "$old" ]; then
        [ $force -eq 1 ] || die "PR $n already has a branch ($old); use --force to rebuild it from the current PR head"
        for b in $old; do g branch -D "$b" >/dev/null; done
    fi
    [ -e "$tmp" ] && die "$tmp exists (an earlier ext-add stopped there); finish it or remove the worktree"

    info "fetching PR $n and upstream master"
    g fetch -q upstream "pull/$n/head"
    local head base count
    head=$(g rev-parse FETCH_HEAD)
    g fetch -q upstream master
    if g merge-base --is-ancestor "$head" upstream/master; then
        die "PR $n is already in upstream master"
    fi
    base=$(g merge-base "$head" upstream/master)
    count=$(g rev-list --count --no-merges "$base..$head")
    info "PR $n: $count commits on top of $(g rev-parse --short "$base"); rebasing onto $PIN ($(g rev-parse --short "$PIN_COMMIT"))"

    g worktree add -q -b "$branch" "$tmp" "$head"
    g config "branch.$branch.description" "upstream PR #$n, head $(g rev-parse --short "$head"), fetched $(date +%Y-%m-%d)"
    if ! git -C "$tmp" rebase --onto "$PIN_COMMIT" "$base" >/dev/null 2>&1; then
        echo "CONFLICT while rebasing PR $n onto the pin. Resolve it in $tmp (git add, git rebase --continue)," >&2
        echo "then run: release.sh ext-finish $branch" >&2
        exit 2
    fi
    g worktree remove "$tmp"
    info "created $branch ($count commits on the pin). Add nothing to the manifest: the 'ext' line picks it up."
}

cmd_ext_finish() {
    local branch=${1:?usage: release.sh ext-finish <ext branch>} tmp=$RELDIR-ext
    parse_manifest
    [ -d "$tmp" ] || die "no scratch worktree at $tmp"
    [ -d "$(git -C "$tmp" rev-parse --git-path rebase-merge)" ] && die "the rebase in $tmp is not finished"
    [ -d "$(git -C "$tmp" rev-parse --git-path rebase-apply)" ] && die "the rebase in $tmp is not finished"
    g merge-base --is-ancestor "$PIN_COMMIT" "refs/heads/$branch" || die "$branch is not based on $PIN"
    g worktree remove "$tmp"
    info "$branch is on the pin; worktree removed"
}

# ---- main ---------------------------------------------------------------------------------------

cmd=${1:-}
[ $# -gt 0 ] && shift
case "$cmd" in
    status)     cmd_status "$@" ;;
    build)      cmd_build "$@" ;;
    resume)     cmd_resume "$@" ;;
    check)      cmd_check "$@" ;;
    tag)        cmd_tag "$@" ;;
    ext-add)    cmd_ext_add "$@" ;;
    ext-finish) cmd_ext_finish "$@" ;;
    *)          sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
