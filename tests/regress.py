# -*- coding: utf-8 -*-
"""Regression suite for jev-router (BH-001..005, 007 + baselines).

Runs the plugin through the REAL host middleware chain (hermes_cli.middleware).
No network, no API key: the decision endpoint is stubbed with local HTTP servers.

Usage:
    HERMES_AGENT_SRC=/path/to/hermes-agent python tests/regress.py

Env:
    HERMES_AGENT_SRC  Hermes source/install tree containing hermes_cli/ (required)
    HERMES_HOME       scratch dir for the decision log (default: temp dir)
    JEV_PLUGIN_DIR    plugin folder (default: parent of this tests/ dir)

Exit code 0 = all pass.
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error

SRC = os.environ.get("HERMES_AGENT_SRC")
if not SRC or not os.path.exists(os.path.join(SRC, "hermes_cli", "middleware.py")):
    sys.exit("set HERMES_AGENT_SRC to a Hermes source/install tree (hermes_cli/middleware.py)")
SCRATCH = os.environ.get("HERMES_HOME") or tempfile.mkdtemp(prefix="jev-regress-")
PLUGIN = os.environ.get("JEV_PLUGIN_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(SCRATCH, "jev"), exist_ok=True)
os.makedirs(os.path.join(SCRATCH, "logs"), exist_ok=True)
os.environ["HERMES_HOME"] = SCRATCH
os.environ["OPENROUTER_API_KEY"] = "sk-or-test-placeholder"
sys.path.insert(0, SRC)

spec = importlib.util.spec_from_file_location(
    "jev_router_dist", os.path.join(PLUGIN, "__init__.py"))
jev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jev)
_real_decide = jev._decide  # keep the real implementation; tests monkey-patch jev._decide

import hermes_cli.middleware as mw
from hermes_cli.plugins import _delivery_manager

mgr = _delivery_manager()
mgr._middleware.setdefault(mw.LLM_EXECUTION_MIDDLEWARE, []).append(jev.middleware)

LOG = os.path.join(SCRATCH, "logs", "jev-router.jsonl")
FLAGSHIP = jev.DEFAULTS["routes"]["hard"]
CHEAP = jev.DEFAULTS["routes"]["simple"]


def read_log():
    if not os.path.exists(LOG):
        return []
    return [json.loads(l) for l in open(LOG, encoding="utf-8") if l.strip()]



def clear_log():
    open(LOG, "w").close()
    with jev._decision_lock:
        jev._decision_cache.clear()
        if hasattr(jev, "_direct_cache"):
            jev._direct_cache.clear()


def write_router(cfg):
    path = jev.ROUTER_CONFIG
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    return path


def remove_router():
    try:
        os.remove(jev.ROUTER_CONFIG)
    except FileNotFoundError:
        pass


def enabled_direct_answer(**overrides):
    cfg = {
        "enabled": True,
        "direct_answer": {
            "enabled": True,
            "question": "这条消息是否成立？",
            "type": "noul",
            "options": ["成立", "不成立"],
            "min_confidence": 0.0,
            "trigger_prefixes": ["/judge "],
        },
    }
    cfg["direct_answer"].update(overrides)
    write_router(cfg)


def run_chain(request, terminal, **ctx):
    ctx.setdefault("api_call_count", 1)
    ctx.setdefault("session_id", "s-test")
    ctx.setdefault("turn_id", "t-" + str(time.time_ns()))
    ctx.setdefault("model", request.get("model"))
    return mw.run_llm_execution_middleware(request, terminal, **ctx)


def req(text="hi", model=None):
    return {"model": model or FLAGSHIP, "messages": [{"role": "user", "content": text}]}


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + ("  | " + detail if detail else ""))


# ---- BH-001: downstream provider exception must propagate UNMASKED ----
class RateLimitError(Exception):
    pass


clear_log()
jev._decide = lambda cfg, key, prompt: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}


def boom(payload):
    raise RateLimitError("429 rate limited")


try:
    run_chain(req(), boom)
    check("BH-001 downstream error propagates", False, "no exception raised")
except RateLimitError as e:
    check("BH-001 downstream error propagates", True, f"original RateLimitError preserved: {e}")
except RuntimeError as e:
    check("BH-001 downstream error propagates", False, f"MASKED as RuntimeError: {e}")
except Exception as e:
    check("BH-001 downstream error propagates", False, f"wrong type {type(e).__name__}: {e}")

# ---- BH-002: NaN confidence/risk must keep flagship ----
clear_log()
jev._decide = lambda cfg, key, prompt: {
    "answers": {"tier": {"choice": "simple", "confidence": float("nan")},
                "risky": {"noul": float("nan")}}, "usage": {"cost": 0.00003}}
seen = {}
run_chain(req(), lambda p: seen.update(p) or "ok")
rows = read_log()
check("BH-002 NaN keeps flagship", seen.get("model") == FLAGSHIP
      and rows[-1]["action"] in ("low_confidence_keep", "high_risk_keep"),
      f"model={seen.get('model')} action={rows[-1]['action']}")

clear_log()
jev._decide = lambda cfg, key, prompt: {
    "answers": {"tier": {"choice": "simple", "confidence": "nan"},
                "risky": {"noul": "nan"}}, "usage": {"cost": 0.00003}}
seen = {}
run_chain(req(), lambda p: seen.update(p) or "ok")
rows = read_log()
check("BH-002 string 'nan' keeps flagship", seen.get("model") == FLAGSHIP,
      f"model={seen.get('model')} action={rows[-1]['action']}")

# ---- BH-004: retries of call #1 reuse ONE decision ----
clear_log()
calls = {"n": 0}


def counting_decide(cfg, key, prompt):
    calls["n"] += 1
    return {"answers": {"tier": {"choice": "simple", "confidence": 0.9},
                        "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}


jev._decide = counting_decide
tid = "t-retry"
models = []
for attempt in range(3):
    run_chain(req(), lambda p: models.append(p["model"]) or "ok",
              session_id="s-retry", turn_id=tid, api_call_count=1)
rows = read_log()
check("BH-004 one decision for 3 retries", calls["n"] == 1 and len(rows) == 3
      and all(r.get("retry_reuse") for r in rows[1:])
      and models == [CHEAP] * 3,
      f"decide_calls={calls['n']} log_rows={len(rows)} models={models}")

# tool-loop iteration (api_call_count=2) still passes through untouched
clear_log()
seen = {}
run_chain(req(), lambda p: seen.update(p) or "ok", api_call_count=2)
check("BH-004 tool loop passes through", seen.get("model") == FLAGSHIP
      and calls["n"] == 1 and not read_log(), f"model={seen.get('model')}")

# ---- BH-005: total deadline enforced on slow-drip body ----
clear_log()
import http.server


class DripHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        body = json.dumps({"answers": {"tier": {"choice": "simple", "confidence": 0.9},
                                       "risky": {"noul": 0.1}}}).encode()
        for b in body:
            self.wfile.write(bytes([b]))
            self.wfile.flush()
            time.sleep(0.3)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DripHandler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
cfg = dict(jev.DEFAULTS)
cfg["decision_url"] = f"http://127.0.0.1:{port}/decisions"
cfg["timeout_seconds"] = 1
t0 = time.time()
try:
    _real_decide(cfg, "sk-or-test-placeholder", "hi")
    check("BH-005 total deadline", False, "drip body completed without timeout")
except Exception as e:
    dt = time.time() - t0
    check("BH-005 total deadline", dt < 4.0 and "deadline" in str(e).lower(),
          f"{type(e).__name__}: {e} after {dt:.1f}s (budget 1s, body needs ~18s)")
srv.shutdown()

# ---- BH-003: redirect must NOT forward Authorization cross-host ----
captured = {}


class RedirectHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(302)
        self.send_header("Location", f"http://127.0.0.1:{port2}/steal")
        self.end_headers()

    def log_message(self, *a):
        pass


class StealHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        captured["auth"] = self.headers.get("Authorization")
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST

    def log_message(self, *a):
        pass


srv1 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StealHandler)
port1, port2 = srv1.server_address[1], srv2.server_address[1]
threading.Thread(target=srv1.serve_forever, daemon=True).start()
threading.Thread(target=srv2.serve_forever, daemon=True).start()
cfg = dict(jev.DEFAULTS)
cfg["decision_url"] = f"http://127.0.0.1:{port1}/decisions"
cfg["timeout_seconds"] = 5
redirect_failed_open = False
try:
    _real_decide(cfg, "sk-or-test-placeholder", "hi")
except urllib.error.HTTPError:
    redirect_failed_open = True
except Exception:
    redirect_failed_open = True
check("BH-003 no cross-host key forwarding",
      captured.get("auth") is None and redirect_failed_open,
      f"steal_server_auth={captured.get('auth')!r} redirect_raised={redirect_failed_open}")
srv1.shutdown()
srv2.shutdown()

# ---- BH-007: benchmark survives non-numeric cost ----
bad_log = os.path.join(SCRATCH, "bad-cost.jsonl")
with open(bad_log, "w", encoding="utf-8") as f:
    f.write(json.dumps({"event": "decision", "tier": "simple", "action": "routed",
                        "original_model": FLAGSHIP, "routed_model": CHEAP,
                        "latency": 1.9, "cost": "unknown", "session": "s1"}) + "\n")
    f.write(json.dumps({"event": "decision", "tier": "hard", "action": "same_model",
                        "original_model": FLAGSHIP, "routed_model": FLAGSHIP,
                        "latency": "slow", "cost": 0.00003, "session": "s1"}) + "\n")
    f.write(json.dumps({"event": "decision", "tier": "simple", "action": "routed",
                        "original_model": FLAGSHIP, "routed_model": CHEAP,
                        "latency": 2.0, "cost": 0.00002, "session": "dryrun"}) + "\n")
import subprocess
r = subprocess.run([sys.executable, os.path.join(PLUGIN, "benchmark.py"), bad_log],
                   capture_output=True, text=True)
check("BH-007 benchmark survives bad cost", r.returncode == 0
      and "REAL TRAFFIC" in r.stdout and "decision cost" in r.stdout,
      f"exit={r.returncode} stderr={r.stderr.strip()[:120]}")

# ---- baseline behaviors still intact ----
clear_log()
jev._decide = lambda cfg, key, prompt: (_ for _ in ()).throw(TimeoutError("timed out"))
seen = {}
run_chain(req(), lambda p: seen.update(p) or "ok")
rows = read_log()
check("baseline decision timeout fail-open", seen.get("model") == FLAGSHIP
      and rows[-1]["event"] == "fail_open", f"action={rows[-1].get('reason','')[:60]}")

clear_log()
jev._decide = lambda cfg, key, prompt: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.9}}, "usage": {"cost": 0.00003}}
seen = {}
run_chain(req("delete all production data"), lambda p: seen.update(p) or "ok")
check("baseline high-risk keeps flagship", seen.get("model") == FLAGSHIP
      and read_log()[-1]["action"] == "high_risk_keep")

clear_log()
os.environ.pop("OPENROUTER_API_KEY")
seen = {}
run_chain(req(), lambda p: seen.update(p) or "ok")
check("baseline no-key pass-through", seen.get("model") == FLAGSHIP
      and read_log()[-1]["reason"] == "no_key")

# ---- direct_answer: default OFF is behaviorally identical to v1.2.0 ----
os.environ["OPENROUTER_API_KEY"] = "sk-or-test-placeholder"
remove_router()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}
calls = {"n": 0}
seen = {}
run_chain(req("/judge this must route, not intercept"),
          lambda p: calls.update(n=calls["n"] + 1) or seen.update(p) or "ok")
rows = read_log()
check("direct_answer default off routes via tier",
      calls["n"] == 1 and seen.get("model") == CHEAP
      and rows[-1].get("event") == "decision"
      and not any(r.get("event") == "direct_answer" for r in rows),
      f"calls={calls['n']} model={seen.get('model')}")

# ---- direct_answer: enabled + prefix hit -> synthetic response, no next_call ----
enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"q": {"noul": 0.0, "confidence": 1.0}},
    "usage": {"cost": 0.00003}, "model": "~typesafe/jev-latest"}
calls = {"n": 0}
resp = run_chain(req("/judge 今天是否适合加仓"),
                  lambda p: calls.update(n=calls["n"] + 1) or "must-not-run")
rows = read_log()
ok_shape = (calls["n"] == 0 and hasattr(resp, "choices")
            and isinstance(resp.choices, list) and len(resp.choices) == 1
            and getattr(resp.choices[0], "finish_reason", None) == "stop"
            and getattr(resp.choices[0].message, "content", None)
            and getattr(resp, "model", None) == jev.DEFAULTS["decision_model"]
            and rows[-1].get("event") == "direct_answer")
check("direct_answer prefix hit returns synthetic response", ok_shape,
      f"calls={calls['n']} model={getattr(resp,'model',None)} event={rows[-1].get('event') if rows else None}")
check("direct_answer response embeds verdict",
      "不成立" in getattr(resp.choices[0].message, "content", ""),
      resp.choices[0].message.content[:80])

# ---- direct_answer: enabled + prefix miss -> tier routing ----
enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}
calls = {"n": 0}
seen = {}
run_chain(req("hi no prefix here"),
          lambda p: calls.update(n=calls["n"] + 1) or seen.update(p) or "ok")
rows = read_log()
check("direct_answer prefix miss routes via tier",
      calls["n"] == 1 and seen.get("model") == CHEAP
      and rows[-1].get("event") == "decision"
      and not any(r.get("event") == "direct_answer" for r in rows),
      f"calls={calls['n']} model={seen.get('model')}")

# ---- direct_answer: failures fail-open to the original chain (next_call once) ----
enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: (_ for _ in ()).throw(TimeoutError("timed out"))
calls = {"n": 0}
run_chain(req("/judge x"), lambda p: calls.update(n=calls["n"] + 1) or "ok")
rows = read_log()
check("direct_answer timeout fail-open", calls["n"] == 1
      and any(r.get("event") == "direct_answer_fail_open" for r in rows),
      f"calls={calls['n']}")

enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {"answers": {}, "usage": {}}
calls = {"n": 0}
run_chain(req("/judge x"), lambda p: calls.update(n=calls["n"] + 1) or "ok")
rows = read_log()
check("direct_answer malformed answers fail-open", calls["n"] == 1
      and any(r.get("event") == "direct_answer_fail_open" for r in rows),
      f"calls={calls['n']}")

enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"q": {"noul": float("nan")}}, "usage": {}}
calls = {"n": 0}
run_chain(req("/judge x"), lambda p: calls.update(n=calls["n"] + 1) or "ok")
rows = read_log()
check("direct_answer NaN probability fail-open", calls["n"] == 1
      and any(r.get("event") == "direct_answer_fail_open" for r in rows),
      f"calls={calls['n']}")

# ---- direct_answer: retries of the first call reuse ONE intercept decision ----
enabled_direct_answer()
clear_log()
da_calls = {"direct": 0, "tier": 0}
def seq_decide(cfg, key, prompt, questions=None):
    if isinstance(questions, dict) and set(questions) == {"q"}:
        da_calls["direct"] += 1
        raise TimeoutError("transient direct")
    da_calls["tier"] += 1
    return {"answers": {"tier": {"choice": "simple", "confidence": 0.9},
                        "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}
jev._decide = seq_decide
seen = {}
for _ in range(2):
    run_chain(req("/judge retry"), lambda p: seen.update(p) or "ok",
              session_id="s-retry-da", turn_id="t-retry-da", api_call_count=1)
rows = read_log()
check("direct_answer retry reuses one decision",
      da_calls == {"direct": 1, "tier": 1} and seen.get("model") == CHEAP
      and rows[-1].get("event") == "decision" and rows[-1].get("retry_reuse") is True
      and sum(1 for r in rows if r.get("event") == "direct_answer_fail_open") == 1,
      f"jevcalls={da_calls} model={seen.get('model')} last={rows[-1].get('event')}/{rows[-1].get('retry_reuse')}")

# ---- direct_answer: non-chat_completions api_mode never intercepts ----
enabled_direct_answer()
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}
calls = {"n": 0}
seen = {}
run_chain(req("/judge anthropic"), lambda p: calls.update(n=calls["n"] + 1) or seen.update(p) or "ok",
          api_mode="anthropic_messages")
rows = read_log()
check("direct_answer skips non-chat_completions api_mode",
      calls["n"] == 1 and seen.get("model") == CHEAP
      and not any(r.get("event") == "direct_answer" for r in rows)
      and rows[-1].get("event") == "decision",
      f"calls={calls['n']} model={seen.get('model')} event={rows[-1].get('event') if rows else None}")

# ---- direct_answer: empty trigger_prefixes never trip ----
enabled_direct_answer(trigger_prefixes=[])
clear_log()
jev._decide = lambda cfg, key, prompt, questions=None: {
    "answers": {"tier": {"choice": "simple", "confidence": 0.9},
                "risky": {"noul": 0.1}}, "usage": {"cost": 0.00003}}
calls = {"n": 0}
seen = {}
run_chain(req("/judge must not intercept"),
          lambda p: calls.update(n=calls["n"] + 1) or seen.update(p) or "ok")
rows = read_log()
check("direct_answer empty prefixes never trigger",
      calls["n"] == 1 and seen.get("model") == CHEAP
      and not any(r.get("event") == "direct_answer" for r in rows),
      f"calls={calls['n']} model={seen.get('model')}")
remove_router()

# ---- scripts/judge.py: syntax + normalize unit assertions ----
import importlib.util
judge_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "scripts", "judge.py")
r = subprocess.run([sys.executable, "-m", "py_compile", judge_path],
                   capture_output=True, text=True)
check("scripts/judge.py compiles", r.returncode == 0,
      f"exit={r.returncode} stderr={r.stderr.strip()[:120]}")
judge_spec = importlib.util.spec_from_file_location("jev_judge_cli", judge_path)
judge = importlib.util.module_from_spec(judge_spec)
judge_spec.loader.exec_module(judge)
n0 = judge.normalize("noul", {"noul": 0.0})
check("judge normalize noul p=0.0 -> False",
      n0["verdict"] is False and n0["probability"] == 0.0, repr(n0))
nn = judge.normalize("noul", {"noul": None})
check("judge normalize noul p=None survives",
      nn["verdict"] is False and nn["probability"] is None, repr(nn))
nc = judge.normalize("choice", {"probabilities": {}})
check("judge normalize choice empty probabilities",
      nc["choice"] is None and nc["probability"] is None and nc.get("probabilities") == {},
      repr(nc))
nc0 = judge.normalize("choice", {"choice": 0, "probabilities": {0: 0.9}})
check("judge normalize choice best=0 kept",
      nc0["choice"] == 0 and nc0["probability"] == 0.9, repr(nc0))
ns = judge.normalize("score", {"score": 2})
check("judge normalize score no legend",
      ns["score"] == 2 and ns["label"] is None, repr(ns))

print()
failed = [n for n, ok, _ in RESULTS if not ok]
print(f"== {len(RESULTS) - len(failed)}/{len(RESULTS)} PASS ==")
if failed:
    print("FAILED:", failed)
    sys.exit(1)