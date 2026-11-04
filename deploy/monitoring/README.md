# Speech monitoring

The Compose overlay provisions Prometheus, a Grafana dashboard and seven alert
rules. It uses Voicebox's existing metrics; it does not load speech models or
change inference limits. Grafana and Prometheus bind to loopback by default.

## Start with the standard Voicebox Compose service

From the repository root, choose a Grafana password without writing it into the
repository or a shell command:

```bash
printf 'Grafana admin password: '
read -r -s VOICEBOX_GRAFANA_PASSWORD
printf '\n'
export VOICEBOX_GRAFANA_PASSWORD
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d
```

Open `http://localhost:13000`, sign in as `admin`, then open **Voicebox → Voicebox
speech operations**. Prometheus targets, queries and firing alerts are at
`http://localhost:19090`. `VOICEBOX_GRAFANA_PORT` and `VOICEBOX_PROMETHEUS_PORT`
override the host ports. Grafana stores its password and settings in its named
volume; changing the environment variable after initial setup does not reset an
existing user's password.

The overlay sets `VOICEBOX_METRICS_PORT=9464` on the backend and scrapes that
unauthenticated exporter over the Compose network. It does **not** publish 9464
on the host. Keep the exporter private. The main API retains its authentication;
no Voicebox API key is copied into Grafana or the dashboard. This command can
recreate the Compose backend to apply its environment, so use it during an
appropriate service maintenance window.

Stop just the monitoring services without stopping Voicebox:

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml stop grafana prometheus
```

## Existing Prometheus, Grafana or a fleet

The files are usable independently:

- Add `alerts.yml` to Prometheus's `rule_files` and scrape each replica directly.
  The rules select `job="voicebox"` and retain `instance`; use that job name or
  update the selectors together. Scraping a load balancer mixes replicas and
  invalidates per-instance counters.
- Import `grafana/dashboards/voicebox.json` with a Prometheus data source whose
  UID is `voicebox-prometheus`, or replace that UID in the dashboard. Job and
  Replica selectors allow comparison across targets.
- `targets.json` is file-based discovery for the Compose setup. A fleet can list
  `voicebox-a:9464` and `voicebox-b:9464` when Prometheus shares their network.
  Keep a stable target address for each replica. Do not add user or session IDs
  as target labels.
- For Kubernetes, use the existing `deploy/k8s/servicemonitor.yaml` and load these
  rules through your Prometheus installation. Adjust its job relabeling or the
  alert selectors to match.
- To scrape the authenticated `/metrics` API instead, configure Prometheus
  `authorization.credentials_file` with a mounted admin key. Keep that file out
  of the repository and configure HTTPS for requests across untrusted networks.

The default rules are visible in Prometheus's Alerts page. **Notification delivery
is not configured.** Add your own Alertmanager targets and receivers to deliver
notifications; no email, chat or paging destination is enabled by this overlay.

## Interpreting the dashboard and rules

The dashboard covers queue depth and wait, first audio, active speech and
transcription sessions, synthesis and flush outcomes, rate limits, socket closes,
backpressure, send timeouts, model loads and CUDA allocator memory. No-data panels
can be normal before the first operation creates a labeled series. CPU replicas
have no CUDA series. Missing metrics are not silently converted to healthy zeros.

Scrape availability is not model readiness: keep `/health/ready` as a deployment
probe. The CUDA metric covers only the main process's PyTorch allocator, not the
whole device or separate inference workers. A completed flush means the terminal
event reached the ASGI transport, not that a speaker played it. Normal
interruptions count as `cancelled`; client hangups can count as `abandoned`.

| Rule | Starting condition | Hold time |
|---|---|---|
| Target down | Scrape fails | 2 minutes |
| Queue wait high | p95 above 2 seconds, at least 20 jobs in 5 minutes | 5 minutes |
| Speech first audio slow | p95 above 2 seconds, at least 20 observations in 5 minutes | 5 minutes |
| HTTP server errors | More than 5% application 5xx, at least 20 requests in 5 minutes; excludes health/metrics | 5 minutes |
| Speech delivery failures | More than 5% failed/abandoned terminal flushes, at least 20 terminal outcomes in 5 minutes | 5 minutes |
| Speech send timeouts | At least one timeout in the last 5 minutes | 2 minutes |
| Orphaned speech flushes | Pending flushes with an observed zero open speech sockets | 2 minutes |

These thresholds are starting points, not measured production objectives. Tune
them to the selected hardware, models, expected hangups and response-length
distribution. Cold model loads and long in-flight cancellation can legitimately
take longer. Investigate request/session IDs in structured logs; those identifiers
are deliberately absent from metric labels.

## Validate configuration

```bash
scripts/check-monitoring.sh
```

The check runs isolated, network-disabled `promtool` containers. It validates
scrape configuration and dashboard PromQL, checks metric names against the server
declarations, and tests alert firing, recovery, low-volume suppression, counter
resets and per-replica isolation. It never starts or restarts the application.
CI runs the same check. `VOICEBOX_PROMETHEUS_IMAGE` can select another Prometheus
image for compatibility testing; the default matches the overlay's pinned version.

Configuration formats follow the upstream [Prometheus configuration guide](https://prometheus.io/docs/prometheus/latest/configuration/configuration/),
[rule-test format](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/)
and [Grafana provisioning guide](https://grafana.com/docs/grafana/latest/administration/provisioning/).
