#!/usr/bin/env bash
# Sync the local working tree to a VM WITHOUT committing on master.
#
# usage: scripts/sync_vm.sh <gpu|cpu> [message]
set -euo pipefail
remote="${1:?usage: scripts/sync_vm.sh <gpu|cpu> [message]}"
msg="${2:-wip sync}"
cd "$(git rev-parse --show-toplevel)"
git remote get-url "$remote" >/dev/null

tmp_index="$(mktemp)"
trap 'rm -f "$tmp_index"' EXIT
cp "$(git rev-parse --git-dir)/index" "$tmp_index"
GIT_INDEX_FILE="$tmp_index" git add -A
tree="$(GIT_INDEX_FILE="$tmp_index" git write-tree)"

base="$(git rev-parse HEAD)"
if [ "$tree" = "$(git rev-parse "HEAD^{tree}")" ]; then
  commit="$base"
else
  commit="$(git commit-tree "$tree" -p "$base" -m "$msg (snapshot of $(git rev-parse --short "$base") + local changes)")"
fi
git update-ref "refs/wip/$remote" "$commit"   # keeps the snapshot from being garbage-collected
git push -f -q "$remote" "$commit:refs/heads/wip"
echo "synced snapshot $(git rev-parse --short "$commit") (base $(git rev-parse --short "$base")) -> $remote:wip"
git diff --stat "$base" "$commit" | tail -1
