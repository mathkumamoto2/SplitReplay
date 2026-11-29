#!/usr/bin/env bash
# Exercise the packaged application with the same restrictions as a local demo.
set -euo pipefail

image=${1:-splitreplay:smoke}
container=$(docker run --detach \
  --publish 127.0.0.1::8000 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 2g --cpus 2 --pids-limit 256 \
  --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  "$image")
cleanup() {
  status=$?
  if (( status != 0 )); then docker logs --tail 100 "$container" >&2 || true; fi
  docker rm --force "$container" >/dev/null || true
}
trap cleanup EXIT

ready=false
for ((attempt=0; attempt<60; attempt++)); do
  state=$(docker inspect --format '{{.State.Status}}' "$container")
  health=$(docker inspect --format '{{.State.Health.Status}}' "$container")
  if [[ $state != running || $health == unhealthy ]]; then
    echo "Container failed readiness: $state/$health" >&2
    exit 1
  fi
  if [[ $health == healthy ]]; then ready=true; break; fi
  sleep 1
done
if [[ $ready != true ]]; then
  echo 'Container readiness timed out.' >&2
  exit 1
fi

if [[ $(docker exec "$container" id -u) == 0 ]]; then
  echo 'Application container runs as root.' >&2
  exit 1
fi
endpoint=$(docker port "$container" 8000/tcp)
if [[ ! $endpoint =~ ^127\.0\.0\.1:[0-9]+$ ]]; then
  echo "Unexpected port binding: $endpoint" >&2
  exit 1
fi
python scripts/browser_smoke.py --url "http://$endpoint" --http-only
