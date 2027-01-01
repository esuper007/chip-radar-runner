#!/usr/bin/env bash
# Publish THIS market's results to the single-commit `dist` branch of the PRIVATE data repo.
#
# Only results that passed the acceptance (acceptance/check.py) replace what is there. Otherwise the market keeps its last
# accepted version, the other markets are not touched, and _accept/<market>.json tells the page and the notification why.
#
# Markets run in parallel, so each job only replaces its own folder (dist/<market>/ and its logs) on
# top of the latest remote dist, and pushes with --force-with-lease: if another market published in
# between, the push is refused and we rebuild on the new tip and retry. History is always squashed to
# one commit, so the branch never grows.
set -euo pipefail
M="${MARKET:?MARKET not set}"
REMOTE="${DIST_REMOTE:-https://x-access-token:${DATA_TOKEN:-}@github.com/${DATA_REPO:-}.git}"
SRC="$(pwd)/dist"
NOTE="$SRC/_accept/$M.json"
passed() { [ -f "$1" ] && python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["ok"] is not True)' "$1"; }
OK=no
if [ "$M" = _research ]; then OK=yes
elif passed "$NOTE"; then OK=yes
elif [ ! -f "$NOTE" ]; then
  mkdir -p "$SRC/_accept"
  printf '{"market":"%s","ok":false,"asof":null,"at":"%s","failed":["更新程式沒有跑完"],"notes":[]}' "$M" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$NOTE"
fi
RESULT=0
for attempt in 1 2 3 4 5 6; do
  W="$(mktemp -d)"
  if git clone -q --depth 1 --branch dist "$REMOTE" "$W" 2>/dev/null; then
    LEASE="refs/heads/dist:$(git -C "$W" rev-parse HEAD)"
  else
    git -C "$W" init -q -b dist
    LEASE="refs/heads/dist:"
  fi
  mkdir -p "$W/_logs" "$W/_accept"
  if [ "$OK" = yes ]; then
    [ "$M" = _research ] || rm -rf "$W/$M"      # research tasks add their files, they do not replace each other's
    mkdir -p "$W/$M"
    cp -r "$SRC/$M/." "$W/$M/"
  fi
  [ "$M" = _research ] || cp "$NOTE" "$W/_accept/$M.json"
  rm -f "$W/_logs/$M-model.log"
  # the three-market portfolio is computed on what is about to be published, so it always fits the newest results of all markets.
  # It is checked the same way, and stays as it was when it does not pass.
  case "$OK $M" in "yes tw"|"yes us"|"yes cn")
    rm -rf "$W.mix"; [ -d "$W/mix" ] && cp -r "$W/mix" "$W.mix"
    if python -m pipeline.mix "$W" && { [ ! -f "$W/mix/summary.js" ] || python "${CHECK:-acceptance/check.py}" . "$W" mix; }; then :; else
      echo "::error::the three-market portfolio did not pass and stays as it was"
      RESULT=1
      rm -rf "$W/mix"; [ -d "$W.mix" ] && cp -r "$W.mix" "$W/mix"
      passed "$W/_accept/mix.json" && rm -f "$W/_accept/mix.json"
      [ -f "$W/_accept/mix.json" ] || printf '{"market":"mix","ok":false,"asof":null,"at":"%s","failed":["三市場組合沒有算完"],"notes":[]}' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$W/_accept/mix.json"
    fi ;;
  esac
  for f in "$SRC"/_logs/"$M".log "$SRC"/_logs/"$M"-study.log; do [ -f "$f" ] && cp "$f" "$W/_logs/"; done
  cd "$W"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > updated_at.txt
  git config user.name "chip-radar-bot"
  git config user.email "chip-radar-bot@users.noreply.github.com"
  git checkout -q --orphan publish
  git add -A
  git commit -qm "data $M $(cat updated_at.txt)"
  if git push -q --force-with-lease="$LEASE" "$REMOTE" publish:dist; then
    echo "dist published ($M, accepted: $OK, attempt $attempt)"
    [ "$OK" = yes ] || { echo "::error::$M did not pass the acceptance; the version before stays"; exit 1; }
    exit $RESULT
  fi
  cd - >/dev/null
  echo "dist moved while publishing $M; retrying"
  sleep $((RANDOM % 20 + 5))
done
echo "::error::could not publish dist for $M"
exit 1
