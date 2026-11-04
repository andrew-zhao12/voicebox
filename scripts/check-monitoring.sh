#!/usr/bin/env bash
# Validate real PromQL and alert behavior without starting or touching any service.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
monitoring_tmp="$(mktemp -d "${TMPDIR:-/tmp}/voicebox-monitoring-check.XXXXXX")"
trap 'rm -rf "$monitoring_tmp"' EXIT
prometheus_image="${VOICEBOX_PROMETHEUS_IMAGE:-prom/prometheus:v3.15.1}"

python3 "$repo_root/scripts/check_monitoring.py" --output "$monitoring_tmp/dashboard-rules.json"
# The pinned Prometheus image runs as nobody; these generated queries contain no secrets.
chmod 755 "$monitoring_tmp"
chmod 644 "$monitoring_tmp/dashboard-rules.json"

promtool() {
  docker run --rm --network none \
    --mount "type=bind,source=$repo_root/deploy/monitoring,target=/etc/prometheus,readonly" \
    --mount "type=bind,source=$monitoring_tmp,target=/checks,readonly" \
    --entrypoint /bin/promtool "$prometheus_image" "$@"
}

promtool check config /etc/prometheus/prometheus.yml
promtool check rules /checks/dashboard-rules.json
promtool test rules /etc/prometheus/tests/alerts.test.yml
