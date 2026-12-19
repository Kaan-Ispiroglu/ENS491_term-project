#!/usr/bin/env bash
# Runs on the NUC every 2 minutes (researchlens-deploy.timer). When `main` on GitHub
# has a new commit and CI passed on it, check it out, rebuild, and check health.
# If the new version is not healthy, go back to the previous commit.
#
#   ./deploy/nuc/autodeploy.sh          normal run (what the timer does)
#   ./deploy/nuc/autodeploy.sh --force  deploy origin/main now, without waiting for CI
#
# Everything is inside main() so bash has read the whole script before `git reset`
# replaces this file on disk.
set -euo pipefail

main() {
  local repo=Kaan-Ispiroglu/ENS491_term-project branch=main force=${1:-}
  local state_dir="$HOME/.local/state/researchlens"
  mkdir -p "$state_dir"
  cd "$(dirname "$(readlink -f "$0")")/../.."

  exec 9>"$state_dir/lock"
  flock -n 9 || exit 0   # a deploy is already running

  git fetch -q origin "$branch"
  local target current
  target=$(git rev-parse "origin/$branch")
  current=$(cat "$state_dir/deployed" 2>/dev/null || git rev-parse HEAD)

  [[ $target == "$current" ]] && exit 0
  if [[ $force != --force && $target == "$(cat "$state_dir/failed" 2>/dev/null)" ]]; then
    exit 0   # already tried and rejected; wait for the next commit
  fi

  if [[ $force != --force ]]; then
    case $(ci_state "$repo" "$target") in
      pending) log "waiting for CI on ${target:0:7}"; exit 0 ;;
      failure) log "CI failed on ${target:0:7}; not deploying it"
               echo "$target" >"$state_dir/failed"; exit 0 ;;
    esac
  fi

  log "deploying ${target:0:7} ($(git log -1 --format=%s "$target"))"
  if deploy "$target" && healthy; then
    echo "$target" >"$state_dir/deployed"
    log "deployed ${target:0:7}"
  else
    log "${target:0:7} is not healthy; going back to ${current:0:7}"
    echo "$target" >"$state_dir/failed"
    deploy "$current" && healthy || log "previous version is not healthy either; check docker compose logs"
    exit 1
  fi
}

log() { echo "[researchlens-deploy] $*"; }

# success | failure | pending, from the GitHub check runs on that commit (public repo: no token).
ci_state() {
  curl -fsS -m 20 -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$1/commits/$2/check-runs?per_page=100" 2>/dev/null |
  python3 -c '
import json, sys
try:
    runs = json.load(sys.stdin)["check_runs"]
except Exception:
    print("pending"); sys.exit()
if not runs or any(r["status"] != "completed" for r in runs):
    print("pending")
elif all(r["conclusion"] in ("success", "skipped", "neutral") for r in runs):
    print("success")
else:
    print("failure")' || echo pending
}

deploy() {
  git reset -q --hard "$1"
  docker compose up -d --build --remove-orphans 2>&1 | tail -5
}

# The API's own healthcheck, then the UI through Caddy.
healthy() {
  local i
  for i in $(seq 1 45); do
    if [[ $(docker compose ps api --format '{{.Health}}') == healthy ]] &&
       docker compose exec -T caddy wget -qO /dev/null http://localhost/; then
      return 0
    fi
    sleep 2
  done
  return 1
}

main "$@"
exit
