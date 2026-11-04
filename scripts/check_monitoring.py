"""Validate dashboard references and emit recording rules for promtool syntax checks."""

import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MONITORING = ROOT / "deploy" / "monitoring"


def metric_names() -> set[str]:
    """Read metric declarations without importing the server or GPU libraries."""
    tree = ast.parse((ROOT / "backend" / "observability" / "metrics.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or not node.args:
            continue
        if node.func.id not in {"_counter", "_gauge", "_histogram", "GaugeMetricFamily"}:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            names.add(first.value)
            if node.func.id == "_histogram":
                names.update(first.value + suffix for suffix in ("_bucket", "_sum", "_count"))
    return names


def check_references(text: str, known: set[str]) -> None:
    """Reject stale or mistyped Voicebox metric references in shipped configuration."""
    unknown = set(re.findall(r"\bvoicebox_[a-zA-Z0-9_]+\b", text)) - known
    if unknown:
        raise ValueError(f"Unknown Voicebox metrics: {', '.join(sorted(unknown))}")


def dashboard_rules() -> list[dict[str, str]]:
    """Validate the provisioned dashboard and expand its queries for PromQL parsing."""
    dashboard = json.loads((MONITORING / "grafana" / "dashboards" / "voicebox.json").read_text())
    if dashboard.get("uid") != "voicebox-speech" or not dashboard.get("panels"):
        raise ValueError("The provisioned Voicebox dashboard must have its stable UID and panels")
    ids = [panel["id"] for panel in dashboard["panels"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Dashboard panel IDs must be unique")
    known = metric_names()
    check_references((MONITORING / "alerts.yml").read_text(), known)
    rules = []
    for panel in dashboard["panels"]:
        if panel.get("datasource", {}).get("uid") != "voicebox-prometheus":
            raise ValueError(f"Panel {panel['id']} does not use the provisioned datasource")
        for target in panel["targets"]:
            expression = target["expr"]
            check_references(expression, known)
            for variable, value in (("$__rate_interval", "5m"), ("$instance", ".*"), ("$job", "voicebox")):
                expression = expression.replace(variable, value)
            if "$" in expression:
                raise ValueError(f"Unexpanded dashboard variable in {expression}")
            rules.append({"record": f"voicebox_dashboard_check_{len(rules)}", "expr": expression})
    return rules


def main() -> None:
    """Write temporary rules; promtool is the authoritative PromQL parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new file for temporary PromQL recording rules")
    args = parser.parse_args()
    try:
        rules = dashboard_rules()
        with args.output.open("x") as stream:
            json.dump({"groups": [{"name": "dashboard-syntax", "rules": rules}]}, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Monitoring configuration is invalid: {error}\n")
    print(f"Validated dashboard metric references; wrote {len(rules)} PromQL syntax checks")


if __name__ == "__main__":
    main()
