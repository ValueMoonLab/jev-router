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

Optional direct-answer intercept (接法B, off by default): when explicitly
enabled via router.json and the user message matches a configured prefix,
judgment-style turns (grading/filtering/yes-no) are answered by Jev directly
and returned as a synthetic chat.completion — no next_call, no main-model
cost. Conversational turns keep flowing through the tier router below.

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
from types import SimpleNamespace

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX has no msvcrt
    msvcrt = None


class PrecheckError(ValueError):
    """Pre-send guardrail rejection. Subclasses ValueError so the existing
    except-ValueError / except-Exception fail-open paths catch it with no
    extra wiring; a rejected turn still completes on the original model."""


HERMES_HOME = os.environ.get("HERMES_HOME") or os.path.join(
    os.path.expanduser("~"), ".hermes")
JEV_CONFIG = os.path.join(HERMES_HOME, "jev", "config.json")
ROUTER_CONFIG = os.path.join(HERMES_HOME, "jev", "router.json")
LOG_PATH = os.path.join(HERMES_HOME, "logs", "jev-router.jsonl")
SPEND_PATH = os.path.join(HERMES_HOME, "jev", "spend.json")
MAX_REQUEST_BYTES = 512 * 1024
# Sanity ceiling for the daily counter. A larger value can only be a typo or
# hostile edit, so treat it as corrupt and reset (fail-open) instead of
# permanently gating the feature.
_MAX_SPEND_CALLS = 1_000_000_000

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
    # 0 = unlimited (default, preserves current behavior); e.g. 2000 caps how
    # many Jev decision CALLS may be dispatched per local day (host runs CST).
    "daily_cap_calls": 0,
    # Privacy: prompt_head (first 80 chars of the user message) is logged for
    # debugging. Set false to log decisions without any user content.
    "log_prompt_head": True,
    # Optional direct-answer intercept (接法B). Off by default: only trips when
    # the stripped user message starts with one of trigger_prefixes — empty
    # list means never. Placeholder question/options must be overridden in
    # <HERMES_HOME>/jev/router.json before enabling. Type is one of
    # noul (yes/no), choice, score. Uses the same Jev endpoint/model as routing.
    "direct_answer": {
        "enabled": False,
        "question": "判断这条用户消息的结论",
        "type": "noul",
        "options": ["成立", "不成立"],
        "max_prompt_chars": 4000,
        "min_confidence": 0.6,
        "trigger_prefixes": [],
    },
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
# Serializes the daily decision-call counter (spend.json), same pattern as
# _decision_lock: the gate must stay correct under concurrent turns.
_spend_lock = threading.Lock()
# BH-004: the host increments api_call_count once per agent-loop iteration,
# NOT per retry attempt, so retries of the first call would re-decide. Cache
# the decision per (session, turn) so every retry reuses the same routing.
_decision_cache: dict = {}
_direct_cache: dict = {}
# Sentinel marking a direct-answer attempt that already failed for a
# (session, turn) key: later retries reuse the failure instead of re-billing Jev.
_DIRECT_FAILED = object()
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
            elif k == "direct_answer" and isinstance(v, dict):
                cfg["direct_answer"] = {**DEFAULTS["direct_answer"], **v}
            else:
                cfg[k] = v
    except Exception:
        pass
    return cfg


def _load_key() -> str | None:
    # Config file FIRST: it is the deployment's explicit credential choice.
    # A stale OPENROUTER_API_KEY in the host environment/.env must not
    # override it (observed: dead env key caused 401 fail-open on every turn).
    try:
        with open(JEV_CONFIG, "r", encoding="utf-8") as f:
            key = json.load(f).get("openrouter_api_key")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("OPENROUTER_API_KEY") or None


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


def _precheck(state: str, questions: dict) -> str | None:
    """Our own pre-send cost/latency/correctness guardrails, not a mirror of
    API limits. The endpoint has empirically accepted 128 options, 16
    questions and 200KB of state; we stay at or below those counts and add a
    512KB serialized-body backstop. Any violation returns a short reason and
    the caller fails open to the original model.
    """
    if not isinstance(state, str) or len(state) > 250_000:
        return "state must be a str of at most 250000 chars"
    if not isinstance(questions, dict) or not questions:
        return "questions must be a non-empty dict"
    if len(questions) > 16:
        return "too many questions (max 16)"
    for name, question in questions.items():
        if not isinstance(question, dict):
            return f"question {name!r} must be a dict"
        qtype = question.get("type")
        if qtype not in ("noul", "choice", "score"):
            return f"question {name!r} has unknown type {qtype!r}"
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or len(instructions) > 2000:
            return f"question {name!r} instructions must be a str of at most 2000 chars"
        if qtype == "noul" and "criteria" in question:
            criteria = question.get("criteria")
            if (not isinstance(criteria, dict)
                    or set(criteria) != {"true", "false"}
                    or not all(isinstance(v, str) for v in criteria.values())):
                return f"question {name!r} noul criteria must map 'true'/'false' to strings"
        elif qtype == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, dict) or len(criteria) < 2 or len(criteria) > 64:
                return f"question {name!r} criteria must be a dict with 2..64 entries"
            if not all(isinstance(k, str) and isinstance(v, str)
                       for k, v in criteria.items()):
                return f"question {name!r} criteria keys and values must be strings"
        elif qtype == "score":
            criteria = question.get("criteria")
            if (not isinstance(criteria, list) or len(criteria) < 2
                    or len(criteria) > 64
                    or not all(isinstance(v, str) for v in criteria)):
                return f"question {name!r} score criteria must be a list of 2..64 strings"
    return None


def _spend_load(today: str) -> dict:
    """Best-effort read of spend.json; corrupt/unreadable -> fresh zero state."""
    try:
        with open(SPEND_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        calls = data.get("calls")
        if (isinstance(data, dict)
                and isinstance(data.get("day"), str)
                and isinstance(calls, int)
                and not isinstance(calls, bool)
                and 0 <= calls <= _MAX_SPEND_CALLS):
            return data
    except Exception:
        pass
    return {"day": today, "calls": 0}


def _spend_save(state: dict) -> None:
    """Atomic best-effort write; any file error is swallowed (never raises)."""
    tmp_path = f"{SPEND_PATH}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        os.makedirs(os.path.dirname(SPEND_PATH), exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(tmp_path, SPEND_PATH)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _budget_check_and_count(cfg: dict) -> str | None:
    """Local-day decision-CALL counter; returns "budget_cap" when exhausted.

    Counts decision CALLS (each ~$1.4e-5 worst case), not tokens. The counter
    increments before the HTTP send, so a crashed-but-dispatched call still
    counts (conservative). Resets by local date (time.strftime — the host runs
    CST, no tz config needed). Any file error is swallowed so a broken
    spend.json can never block a turn.
    """
    try:
        cap = int(cfg.get("daily_cap_calls", 0))
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        return None
    lock_fd = None
    try:
        if fcntl is not None or msvcrt is not None:
            os.makedirs(os.path.dirname(SPEND_PATH), exist_ok=True)
            lock_fd = os.open(SPEND_PATH + ".lock",
                              os.O_RDWR | os.O_CREAT, 0o600)
            if fcntl is not None:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            else:
                # Windows: blocking exclusive lock on byte 0 (msvcrt).
                # os.open lacks O_BINARY here; locking works on the raw fd.
                while True:
                    try:
                        msvcrt.locking(lock_fd, msvcrt.LK_LOCK, 1)
                        break
                    except OSError:
                        time.sleep(0.01)
        with _spend_lock:
            today = time.strftime("%Y-%m-%d")  # local date, host is CST
            state = _spend_load(today)
            if state.get("day") != today:
                state = {"day": today, "calls": 0}
            if state["calls"] >= cap:
                _log({"event": "budget_cap", "calls": state["calls"], "cap": cap})
                return "budget_cap"
            state["calls"] += 1
            _spend_save(state)
        return None
    except Exception:
        return None
    finally:
        if lock_fd is not None:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            elif msvcrt is not None:
                try:
                    os.lseek(lock_fd, 0, os.SEEK_SET)
                    msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


def _decide(cfg: dict, key: str, prompt: str, questions: dict | None = None) -> dict:
    """POST one Jev decision batch and return the raw JSON (fail-open on error).

    ``questions`` defaults to the tier+risk pair used by the router; the
    direct-answer intercept reuses the same safe HTTP facility with a single
    question dict ({"q": {...}}).

    Pre-send guardrails run before any HTTP send and raise PrecheckError on
    violation (caught by callers -> fail-open). The daily decision-call budget
    gate also runs here; over cap -> PrecheckError("daily decision call cap
    reached") and fail-open.
    """
    if questions is None:
        questions = {"tier": TIER_QUESTION, "risky": RISK_QUESTION}
    state = "用户消息：\n" + prompt
    reason = _precheck(state, questions)
    if reason:
        _log({"event": "precheck_reject", "reason": reason})
        raise PrecheckError(reason)
    body = json.dumps({
        "model": cfg["decision_model"],
        "state": state,
        "questions": questions,
    }).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        reason = f"serialized decision body must be at most {MAX_REQUEST_BYTES} bytes"
        _log({"event": "precheck_reject", "reason": reason})
        raise PrecheckError(reason)
    cap_hit = _budget_check_and_count(cfg)
    if cap_hit:
        # _budget_check_and_count already logged {"event": "budget_cap", ...}.
        raise PrecheckError("daily decision call cap reached")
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


def _finite_float(value, label: str = "value") -> float:
    """Coerce a decision value to a finite float; raise on missing/bad/NaN."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} not numeric: {value!r}")
    if not math.isfinite(num):
        raise ValueError(f"{label} non-finite: {value!r}")
    return num


def _direct_triggered(user_text: str, da_cfg: dict) -> bool:
    prefixes = da_cfg.get("trigger_prefixes") or []
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    stripped = user_text.strip()
    return any(isinstance(prefix, str) and prefix != "" and stripped.startswith(prefix)
               for prefix in prefixes)


def _direct_question(da_cfg: dict) -> dict:
    qtype = da_cfg.get("type")
    question = str(da_cfg.get("question") or "")
    options = da_cfg.get("options") or []
    if isinstance(options, str):
        options = [o.strip() for o in options.split(",") if o.strip()]
    if qtype not in ("noul", "choice", "score"):
        raise ValueError(f"unknown direct_answer type {qtype!r}")
    q: dict = {"type": qtype, "instructions": question}
    if qtype == "noul":
        # noul criteria is optional; {"true","false"} is the legal form.
        if len(options) >= 2:
            q["criteria"] = {"true": str(options[0]), "false": str(options[1])}
        elif options:
            raise ValueError("noul options need two labels")
    elif qtype == "choice":
        if len(options) < 2:
            raise ValueError("choice needs at least two options")
        q["criteria"] = {str(o): str(o) for o in options}
    else:  # score
        if len(options) < 2:
            raise ValueError("score needs a level list")
        q["criteria"] = [str(o) for o in options]
    return q


def _max_probability(probs) -> float | None:
    if not isinstance(probs, dict) or not probs:
        return None
    values = [_finite_float(v, "probability") for v in probs.values()]
    return max(values)


def _extract_direct_answer(raw, qtype: str, min_confidence: float) -> dict:
    """Parse Jev's answers.q for the direct-answer intercept (raise = fail-open)."""
    answers = raw.get("answers") if isinstance(raw, dict) else None
    if not isinstance(answers, dict):
        raise ValueError("answers missing")
    ans = answers.get("q")
    if not isinstance(ans, dict):
        raise ValueError("answers.q missing")

    res: dict = {"type": qtype, "probability": None}
    confidence: float | None = None

    if qtype == "noul":
        prob = _finite_float(ans.get("noul"), "noul")
        res["probability"] = prob
        res["verdict"] = prob >= 0.5
        if ans.get("confidence") is not None:
            confidence = _finite_float(ans["confidence"], "confidence")
        else:
            confidence = max(prob, 1.0 - prob)
    elif qtype == "choice":
        choice = ans.get("choice")
        probabilities = ans.get("probabilities") or {}
        if not isinstance(probabilities, dict):
            raise ValueError("probabilities not a dict")
        probs = {k: _finite_float(v, f"probability[{k}]") for k, v in probabilities.items()}
        if choice is None:
            choice = max(probs, key=lambda k: probs[k]) if probs else None
        if not isinstance(choice, (str, int)):
            raise ValueError("choice invalid")
        res["choice"] = choice
        res["probabilities"] = probs
        if ans.get("confidence") is not None:
            confidence = _finite_float(ans["confidence"], "confidence")
        elif choice in probs:
            confidence = probs[choice]
        else:
            confidence = max(probs.values()) if probs else None
        res["probability"] = confidence
    else:  # score
        score = ans.get("score")
        if score is None:
            raise ValueError("score missing")
        score_num = _finite_float(score, "score")
        legend = ans.get("legend") or {}
        if not isinstance(legend, dict):
            legend = {}
        label = legend.get(str(int(round(score_num))))
        res["score"] = score_num
        res["label"] = label
        res["legend"] = legend
        if ans.get("confidence") is not None:
            confidence = _finite_float(ans["confidence"], "confidence")
        else:
            confidence = _max_probability(ans.get("probabilities"))
        res["probability"] = confidence

    if confidence is not None and confidence < min_confidence:
        raise ValueError(f"low confidence {confidence}")
    return res


def _format_probability(prob) -> str:
    if prob is None:
        return "None"
    try:
        num = float(prob)
    except (TypeError, ValueError):
        return str(prob)
    return f"{num:.4f}" if math.isfinite(num) else str(num)


def _format_direct_answer(res: dict, decision_model: str, cost) -> str:
    cost_s = f"${cost:.7f}" if isinstance(cost, (int, float)) else "n/a"
    meta = f"backend=jev model={decision_model} cost={cost_s}"
    if res["type"] == "noul":
        verdict = "成立" if res["verdict"] else "不成立"
        return f"判断结论: {verdict}  p={_format_probability(res['probability'])}\n{meta}"
    if res["type"] == "choice":
        return f"choice: {res['choice']}  p={_format_probability(res['probability'])}\n{meta}"
    label = res.get("label")
    label_s = f" ({label})" if label is not None else ""
    return f"score: {res['score']}{label_s}  p={_format_probability(res['probability'])}\n{meta}"


def _make_synthetic_response(content: str, decision_model: str):
    """OpenAI chat.completion-shaped object (host reads attribute-style fields)."""
    message = SimpleNamespace(content=content, tool_calls=None, refusal=None, reasoning=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(
        id=f"jev-direct-{int(time.time() * 1000)}",
        object="chat.completion",
        created=int(time.time()),
        model=decision_model,
        choices=[choice],
        usage=None,
    )


def _try_direct_answer(cfg: dict, da_cfg: dict, key: str, user_text: str,
                       session_id=None, turn_id=None):
    """Attempt the direct-answer intercept; return a synthetic response or None."""
    t0 = time.time()
    try:
        max_chars = int(da_cfg.get("max_prompt_chars", 4000))
    except (TypeError, ValueError):
        max_chars = 4000
    da_prompt = user_text[:max_chars]
    try:
        q = _direct_question(da_cfg)
        raw = _decide(cfg, key, da_prompt, {"q": q})
        res = _extract_direct_answer(raw, q["type"],
                                     float(da_cfg.get("min_confidence", 0.6)))
        raw_usage = raw.get("usage") or {}
        raw_cost = raw_usage.get("cost") if isinstance(raw_usage, dict) else None
        try:
            cost = float(raw_cost) if raw_cost is not None else None
        except (TypeError, ValueError):
            cost = None
        latency = round(time.time() - t0, 2)
        decision_model = cfg["decision_model"]
        content = _format_direct_answer(res, decision_model, cost)

        entry = {"event": "direct_answer", "type": res["type"],
                 "question": q.get("instructions"), "latency": latency, "cost": cost,
                 "model": decision_model, "session": session_id, "turn": turn_id}
        if res["type"] == "noul":
            entry["verdict"] = res["verdict"]
        elif res["type"] == "choice":
            entry["choice"] = res["choice"]
        else:
            entry["score"] = res["score"]
            entry["label"] = res["label"]
        entry["probability"] = res["probability"]
        if cfg.get("log_prompt_head", True):
            entry["prompt_head"] = da_prompt[:80]
        _log(entry)
        return _make_synthetic_response(content, decision_model)
    except Exception as ex:
        _log({"event": "direct_answer_fail_open",
              "reason": f"{type(ex).__name__}: {str(ex)[:150]}",
              "latency": round(time.time() - t0, 2),
              "session": session_id, "turn": turn_id})
        return None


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

        user_text = _latest_user_text(request.get("messages"))
        if not user_text.strip():
            return _once(request)

        key = _load_key()
        if not key:
            _log({"event": "skip", "reason": "no_key", "session": session_id})
            return _once(request)

        original_model = request.get("model") or model
        # BH-004: retries of the first call share api_call_count==1 (the host
        # increments per iteration, not per attempt). Cache decisions per
        # (session, turn, model) so retries never re-bill Jev. The same rule
        # now applies to the direct-answer intercept (its own cache below).
        cache_key = (str(session_id), str(turn_id), str(original_model))
        api_mode = kwargs.get("api_mode")

        # Optional direct-answer intercept (接法B). Explicit, conservative
        # trigger: configured prefixes only; no fuzzy semantic matching, so a
        # normal conversation is never hijacked. Terminal on success; every
        # failure falls through to the tier router below.
        #
        # The synthetic response is OpenAI chat.completion-shaped; non
        # chat_completions transports (anthropic_messages / bedrock / codex
        # responses) read a different response object, so the intercept is only
        # offered for the OpenAI-compatible api_mode (None = unknown host).
        da_cfg = cfg.get("direct_answer")
        if (isinstance(da_cfg, dict) and da_cfg.get("enabled")
                and api_mode in (None, "chat_completions")
                and _direct_triggered(user_text, da_cfg)):
            direct_key = ("direct", str(session_id), str(turn_id), str(original_model))
            with _decision_lock:
                cached_direct = _direct_cache.get(direct_key)
            if cached_direct is _DIRECT_FAILED:
                direct = None
            elif cached_direct is not None:
                direct = cached_direct
            else:
                direct = _try_direct_answer(cfg, da_cfg, key, user_text,
                                             session_id=session_id, turn_id=turn_id)
                with _decision_lock:
                    if len(_direct_cache) >= _CACHE_MAX:
                        _direct_cache.clear()
                    _direct_cache[direct_key] = direct if direct is not None else _DIRECT_FAILED
            if direct is not None:
                return direct

        prompt = user_text[: int(cfg["prompt_char_limit"])]
        if not prompt.strip():
            return _once(request)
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
        elif not isinstance(cfg["routes"].get(tier), str) or not str(cfg["routes"].get(tier)).strip():
            reason = f"invalid_route_target:{tier}"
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
