#!/bin/bash
# Ian runs (token on stdin, never argv / disk):
#   grep -oE '(ghp_|github_pat_)[A-Za-z0-9_]+' ~/.claude/history.jsonl | tail -1 | ssh root@192.168.8.225 'bash /mnt/storage/isos/grimoire-runs/ink-ctx-1130/publish_release.sh'
# publishes the release in release.env (TAG, SHA, ASSET, NOTES, NAME) -- nothing else
set -eo pipefail
read -r GH_TOKEN; export GH_TOKEN
X=/mnt/storage/isos/grimoire-runs/ink-ctx-1130; cd $X; source release.env
code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: token $GH_TOKEN" https://api.github.com/repos/doopeworld/GRIMOIRE)
[ "$code" = 200 ] || { echo "GitHub refused this token ($code): nothing done"; exit 1; }
echo "token OK"
python3 /mnt/storage/isos/grimoire-fuse/tools/bench/upload_release.py "$TAG" "$ASSET" "$SHA" "$NOTES" "$NAME"
