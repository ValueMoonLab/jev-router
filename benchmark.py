# -*- coding: utf-8 -*-
"""jev-router benchmark: summarize logs/jev-router.jsonl into a metrics report.

Usage: python benchmark.py [path-to-jev-router.jsonl]
Default: <HERMES_HOME>/logs/jev-router.jsonl
Excludes dry-run sessions from the "real traffic" section.
"""
import collections
import json
import os
import statistics
import sys


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _num(v):
    # BH-007: provider-supplied cost/latency can be non-numeric strings; the
    # plugin logs them verbatim. Coerce here so one bad row cannot kill the
    # whole report (TypeError in sum()).
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def report(tag, rows):
    decisions = [r for r in rows if r.get("event") == "decision"]
    fails = [r for r in rows if r.get("event") == "fail_open"]
    routed = [r for r in decisions
              if r.get("action") == "routed"
              and r.get("routed_model") != r.get("original_model")]
    lat = [v for v in (_num(r.get("latency")) for r in decisions) if v is not None]
    cost = [v for v in (_num(r.get("cost")) for r in decisions) if v is not None]
    print(f"== {tag}: {len(rows)} events, {len(decisions)} decisions ==")
    if decisions:
        print(f"  downgraded: {len(routed)}/{len(decisions)} "
              f"({100 * len(routed) / len(decisions):.0f}%)")
        print("  tiers:", dict(collections.Counter(r.get("tier") for r in decisions)))
        print("  actions:", dict(collections.Counter(r.get("action") for r in decisions)))
        print("  routes:", dict(collections.Counter(
            f'{r.get("original_model")} -> {r.get("routed_model")}' for r in decisions)))
    if lat:
        print(f"  latency: mean {statistics.mean(lat):.2f}s "
              f"median {statistics.median(lat):.2f}s max {max(lat):.2f}s")
    if cost:
        print(f"  decision cost: total ${sum(cost):.6f} mean ${statistics.mean(cost):.6f}")
    print(f"  fail-open events: {len(fails)} (router never blocked a turn)")


def main():
    home = os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(home, "logs", "jev-router.jsonl")
    rows = load(path)
    report("ALL", rows)
    real = [r for r in rows if r.get("session") != "dryrun"]
    if len(real) != len(rows):
        report("REAL TRAFFIC (dryrun excluded)", real)


if __name__ == "__main__":
    main()
