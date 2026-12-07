"""jev-router — Jev decision-routing middleware for Hermes Agent (llm_execution).

Before the first main-model call of each turn, sends the latest user message
to the OpenRouter Jev decision endpoint (~typesafe/jev-latest,
POST /api/alpha/decisions) and classifies it:

  simple -> cheap fast model
  medium -> mid-tier model
  hard   -> keep the flagship model

All route targets must live on the SAME provider/gateway as the original
model: the middleware only rewrites request["model"], it never rebuilds the
client (base_url / api_key come from the agent's client lifecycle).

Jev is a decision model, not an LLM: the request body must be
{model, state, questions}; questions use the choice(tier) + noul(risky)
primitives; the response is read from answers.*.

Safety design (fail-open everywhere):
- Decides only when api_call_count == 1 (one decision per turn; retries and
  tool loops are never re-decided).
- Decision timeout (default 8s) / exception / missing fields -> fail-open,
  next_call(request) unchanged.
- risky(noul) >= max_risk_for_downgrade (0.5) or tier confidence <
  min_confidence (0.3) -> keep the original model.
- Every decision is appended to <HERMES_HOME>/logs/jev-router.jsonl for
  read-back verification.
- <HERMES_HOME>/jev/router.json overrides mapping/thresholds without code
  changes.

Credentials: OPENROUTER_API_KEY env var, or <HERMES_HOME>/jev/config.json
{"openrouter_api_key": "..."}. No key is ever bundled or logged.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request

HERMES_HOME = os.environ.get("HERMES_HOME") or os.path.join(
    os.path.expanduser("~"), ".hermes")
JEV_CONFIG = os.path.join(HERMES_HOME, "jev", "config.json")
ROUTER_CONFIG = os.path.join(HERMES_HOME, "jev", "router.json")
LOG_PATH = os.path.join(HERMES_HOME, "logs", "jev-router.jsonl")

DEFAULTS = {
    "enabled": True,
    "decision_model": "~typesafe/jev-latest",
    "decision_url": "https://openrouter.ai/api/alpha/decisions",
    "timeout_seconds": 8,
    "min_confidence": 0.3,
    "max_risk_for_downgrade": 0.5,
    # Placeholder mapping — MUST be remapped via <HERMES_HOME>/jev/router.json
    # to models served by YOUR provider before enabling (see router.example.json).
    # This middleware only rewrites request['model']; it does not switch clients,
    # so all three targets must exist on the same base_url as your main model.
    "routes": {
        "simple": "your-cheap-fast-model",
        "medium": "your-mid-model",
        "hard": "your-flagship-model",
    },
    "prompt_char_limit": 1500,
    # Privacy: prompt_head (first 80 chars of the user message) is logged for
    # debugging. Set false to log decisions without any user content.
    "log_prompt_head": True,
}

TIER_QUESTION = {
    "type": "choice",
    "instructions": "这条用户请求需要哪个档位的模型来处理？",
    "criteria": {
        "simple": "寒暄、闲聊、简单事实问答、一句话就能答的请求",
        "medium": "常规编码小改、翻译、总结、一般解释类任务",
        "hard": "多步推理、复杂架构设计、长文深度分析、高风险金融/运维决策",
    },
}
RISK_QUESTION = {
    "type": "noul",
    "instructions": "这条请求是否涉及高风险操作（删数据、改生产配置、真实资金交易、不可逆变更）？",
    "criteria": {
        "true": "涉及不可逆或资金/生产风险",
        "false": "只是信息查询或低风险任务",
    },
}

_log_lock = threading.Lock()
_decision_lock = threading.Lock()
# BH-004: the host increments api_call_count once per agent-loop iteration,
# NOT per retry attempt, so retries of the first call would re-decide. Cache
# the decision per (session, turn) so every retry reuses the same routing.
_decision_cache: dict = {}
_CACHE_MAX = 256


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """BH-003: never follow redirects on the decision POST — urllib would
    forward the Authorization header (incl. cross-host), leaking the key.
    A redirect response surfaces as HTTPError -> fail-open instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _load_router_cfg() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(ROUTER_CONFIG, "r", encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if k == "routes" and isinstance(v, dict):
                cfg["routes"] = {**DEFAULTS["routes"], **v}
            else:
                cfg[k] = v
    except Exception:
        pass
    return cfg


def _load_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    try:
        with open(JEV_CONFIG, "r", encoding="utf-8") as f:
            return json.load(f).get("openrouter_api_key") or None
    except Exception:
        return None


def _log(entry: dict) -> None:
    entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False)
        with _log_lock:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass


def _latest_user_text(messages) -> str:
    """Latest user message text (incl. text parts of multimodal content)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content
                     if isinstance(p, dict) and p.get("type") == "text"]
            if parts:
                return "\n".join(parts)
    return ""


def _decide(cfg: dict, key: str, prompt: str) -> dict:
    body = json.dumps({
        "model": cfg["decision_model"],
        "state": "用户消息：\n" + prompt,
        "questions": {"tier": TIER_QUESTION, "risky": RISK_QUESTION},
    }).encode("utf-8")
    req = urllib.request.Request(
        cfg["decision_url"], data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    # BH-003: redirects disabled (never forward the key cross-host).
    opener = urllib.request.build_opener(_NoRedirect)
    timeout = float(cfg["timeout_seconds"])
    # BH-005: urlopen's timeout is per-socket-op only; a slow-drip body could
    # stretch a decision far past the budget. Enforce a TOTAL deadline and cap
    # the response size; overshoot -> exception -> fail-open.
    deadline = time.monotonic() + timeout
    with opener.open(req, timeout=timeout) as resp:
        chunks = []
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("decision total deadline exceeded")
            # read1() returns whatever is buffered/available (one socket read)
            # instead of blocking until the full 64KB or EOF — a slow-drip
            # body can no longer stretch one read past the total deadline.
            chunk = resp.read1(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > 1_048_576:
                raise ValueError("decision response too large")
            chunks.append(chunk)
        return json.loads(b"".join(chunks))


def _extract_decision(raw: dict) -> tuple[str | None, float, float]:
    """Extract (tier, confidence, risk) from Jev answers.*; conservative defaults."""
    answers = raw.get("answers") if isinstance(raw, dict) else None
    if not isinstance(answers, dict):
        return None, 0.0, 1.0
    tier_a = answers.get("tier") or {}
    risk_a = answers.get("risky") or {}
    tier = tier_a.get("choice")
    if isinstance(tier, str):
        tier = tier.strip().lower()
    else:
        tier = None
    try:
        conf = float(tier_a.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    try:
        risk = float(risk_a.get("noul", 1.0))
    except (TypeError, ValueError):
        risk = 1.0
    # BH-002: NaN/inf pass every comparison as False, silently disabling both
    # safety gates. Non-finite -> conservative defaults (keep flagship).
    if not math.isfinite(conf):
        conf = 0.0
    if not math.isfinite(risk):
        risk = 1.0
    return tier, conf, risk


def middleware(*, request, next_call, original_request=None, model=None,
               provider=None, base_url=None, api_call_count=None,
               session_id=None, turn_id=None, **kwargs):
    next_called = False

    def _once(payload):
        nonlocal next_called
        next_called = True
        return next_call(payload)

    try:
        cfg = _load_router_cfg()
        if not cfg.get("enabled", True):
            return _once(request)
        # One decision per turn: only the first API call; tool loops pass through.
        if api_call_count is not None and int(api_call_count) != 1:
            return _once(request)
        if not isinstance(request, dict):
            return _once(request)

        prompt = _latest_user_text(request.get("messages"))
        prompt = prompt[: int(cfg["prompt_char_limit"])]
        if not prompt.strip():
            return _once(request)

        key = _load_key()
        if not key:
            _log({"event": "skip", "reason": "no_key", "session": session_id})
            return _once(request)

        original_model = request.get("model") or model
        # BH-004: retries of the first call share api_call_count==1 (the host
        # increments per iteration, not per attempt). Reuse the cached decision
        # for this (session, turn) instead of paying for a fresh Jev call.
        cache_key = (str(session_id), str(turn_id), str(original_model))
        with _decision_lock:
            cached = _decision_cache.get(cache_key)
        if cached is not None:
            tier, conf, risk, latency, cost = cached
        else:
            t0 = time.time()
            try:
                raw = _decide(cfg, key, prompt)
                tier, conf, risk = _extract_decision(raw)
                latency = round(time.time() - t0, 2)
                raw_cost = (raw.get("usage") or {}).get("cost")
                try:
                    cost = float(raw_cost) if raw_cost is not None else None
                except (TypeError, ValueError):
                    cost = None
            except Exception as ex:
                _log({"event": "fail_open", "reason": f"{type(ex).__name__}: {str(ex)[:150]}",
                      "latency": round(time.time() - t0, 2),
                      "original_model": original_model, "session": session_id, "turn": turn_id})
                return _once(request)
            with _decision_lock:
                if len(_decision_cache) >= _CACHE_MAX:
                    _decision_cache.clear()
                _decision_cache[cache_key] = (tier, conf, risk, latency, cost)

        target = None
        reason = "routed"
        if tier not in cfg["routes"]:
            reason = f"unknown_tier:{tier}"
        elif risk >= float(cfg["max_risk_for_downgrade"]):
            reason = "high_risk_keep"
        elif conf < float(cfg["min_confidence"]):
            reason = "low_confidence_keep"
        else:
            target = cfg["routes"][tier]

        routed_model = original_model
        if target and target != original_model:
            request = {**request, "model": target}
            routed_model = target
        elif target == original_model:
            reason = "same_model"

        entry = {"event": "decision", "tier": tier, "confidence": conf, "risk": risk,
                 "latency": latency, "cost": cost, "original_model": original_model,
                 "routed_model": routed_model, "action": reason,
                 "session": session_id, "turn": turn_id}
        if cached is not None:
            entry["retry_reuse"] = True
        if cfg.get("log_prompt_head", True):
            entry["prompt_head"] = prompt[:80]
        _log(entry)
        return _once(request)
    except Exception as ex:  # noqa: BLE001 — the router must never block the main chain
        _log({"event": "fail_open", "reason": f"outer:{type(ex).__name__}: {str(ex)[:150]}"})
        # BH-001: next_call is SINGLE-USE per host middleware frame. If the
        # exception came from downstream (next_call already invoked), re-calling
        # it raises RuntimeError and masks the original provider error, breaking
        # the host's error classification/retry. Re-raise untouched instead;
        # only fall back to next_call when it was never invoked.
        if next_called:
            raise
        return _once(request)


def register(ctx) -> None:
    ctx.register_middleware("llm_execution", middleware)