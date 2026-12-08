#!/usr/bin/env python3
"""
judge.py — 判断层统一入口（jev-1.14 优先，clef-flash 兜底）

把「判断/分级/筛选/路由」从主模型剥离，成本降到 1/1000 量级：
  jev-1.14  : $0.042/M 输入，输出免费 —— 实测一次判断 $1.4e-5
  clef-flash: Cloudflare 免费，仅 noul / choice

与 jev-router 插件的分工（接法B 分层架构）：
  - 本 CLI   : 批量/脚本场景的判断类活儿（分级、筛选、是非），独立可用，不依赖插件；
  - jev-router: 挂进 Hermes 会话的 llm_execution 中间件，管对话轮次的 tier 路由，
                 并提供可选的 direct-answer 直答拦截（判断类消息由 Jev 直接回结构答案，
                 不烧主模型）。两者共用同一套「判断类活儿不占主模型」的思路。

用法:
  judge.py --text "..." --question "是否构成基本面恶化" --type noul
  judge.py --text "..." --question "放哪台机" --type choice --options "云上,NAS"
  judge.py --text "..." --question "风险等级" --type score --options "低,中,高"
  judge.py --text "..." --question "..." --type noul --backend clef
  judge.py --text "..." --question "..." --type noul --json

退出码: 0 成功 / 1 参数错 / 2 全部后端失败
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

__version__ = "1.0.0"

JEV_EP = "https://openrouter.ai/api/alpha/decisions"
JEV_MODEL = "typesafe/jev-1.14"
CF_EP = "https://api.cloudflare.com/client/v4/accounts/{aid}/ai/run/@cf/cloudflare/clef-flash"

HERMES_HOME = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
# 路径可移植：优先 $HERMES_HOME，保留 /root 旧路径作 fallback（老容器平滑迁移）。
_ENV_PATHS = (HERMES_HOME / ".env", Path("/root/.hermes/.env"))
_CF_CRED_PATHS = {
    "account": (HERMES_HOME / ".cf.account", Path("/root/.cf.account")),
    "token": (HERMES_HOME / ".cf.token", Path("/root/.cf.token")),
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """拒绝 30x 重定向：urllib 会把 Authorization 跟着重定向带到新 host，等于泄 key。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# ─────────────────────────── 凭据 ───────────────────────────
def _env(key: str) -> str:
    v = os.environ.get(key, "").strip()
    if v:
        return v
    for path in _ENV_PATHS:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def _cred(name: str) -> str | None:
    for path in _CF_CRED_PATHS[name]:
        try:
            val = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if val:
            return val
    return None


# ─────────────────────── 共用 HTTP（总 deadline + 1MB cap + 拒绝重定向） ───────────────────────
def _post_json(url: str, body: bytes, headers: dict, timeout: float):
    """POST JSON 并整包读回；timeout 是总预算而非 per-socket。

    移植自 jev-router 的 BH-003/BH-005 加固：拒绝重定向（key 不外泄）、
    总 deadline（慢滴响应不能拖过预算）、响应 ≤1MB。
    """
    req = urllib.request.Request(url, data=body, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect)
    deadline = time.monotonic() + timeout
    with opener.open(req, timeout=timeout) as resp:
        chunks = []
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("total deadline exceeded")
            # read1() 一次只拿当前可用的一小块，慢滴 body 无法长期占住单次 read。
            chunk = resp.read1(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > 1_048_576:
                raise ValueError("response too large (>1MB)")
            chunks.append(chunk)
        return json.loads(b"".join(chunks))


def _build_question(qtype: str, question: str, options) -> dict:
    q: dict = {"type": qtype, "instructions": question}
    if qtype == "noul":
        # 实测: 省略 criteria 或 {"true","false"} 合法；{"yes","no"}/{"True","False"}/[] 均 400。
        if options:
            if len(options) < 2:
                raise ValueError("noul 需要 0 或 2 个 labels")
            q["criteria"] = {"true": str(options[0]), "false": str(options[1])}
    elif qtype == "choice":
        if not options or len(options) < 2:
            raise ValueError("choice 至少需要 2 个选项")
        q["criteria"] = {o: o for o in options}
    elif qtype == "score":
        if not options or len(options) < 2:
            raise ValueError("score 需要等级数组")
        q["criteria"] = list(options)   # 实测: score 必须数组，传 record 会 400
    else:
        raise ValueError(f"未知题型 {qtype}")
    return q


# ─────────────────────── 后端: jev-1.14 ───────────────────────
def _is_jev_rate_limit_401(err: urllib.error.HTTPError) -> bool:
    """401 User not found 在 Jev/OpenRouter 上是限流/冷 key 的表现，不是 key 失效。"""
    try:
        return "user not found" in err.read().decode("utf-8", errors="ignore").lower()
    except Exception:
        return False


def call_jev(state: str, question: str, qtype: str, options, timeout: int = 60):
    key = _env("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY 缺失")
    q = _build_question(qtype, question, options)
    body = json.dumps({"model": JEV_MODEL, "state": {"input": state},
                       "questions": {"q": q}}, ensure_ascii=False).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in (1, 2):
        try:
            d = _post_json(JEV_EP, body, headers, timeout)
        except urllib.error.HTTPError as e:
            # 429 或「401 User not found」都是限流而非 key 失效：sleep 2s 重试一次，仍败走 clef 兜底。
            if attempt == 1 and (e.code == 429 or (e.code == 401 and _is_jev_rate_limit_401(e))):
                time.sleep(2)
                continue
            raise
        ans = (d.get("answers") or {}).get("q")
        if ans is None:
            raise RuntimeError(f"jev 无 answers: {json.dumps(d, ensure_ascii=False)[:200]}")
        usage = d.get("usage") or {}
        return {"answer": ans, "model": d.get("model", JEV_MODEL),
                "cost_usd": usage.get("cost"), "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens")}


# ───────────────────── 后端: clef-flash ─────────────────────
def call_clef(state: str, question: str, qtype: str, options, timeout: int = 30):
    aid = _cred("account")
    tok = _cred("token")
    if not aid or not tok:
        raise RuntimeError(f"clef 凭据缺失，应放 $HERMES_HOME/.cf.account|.cf.token（fallback /root/.cf.*）")

    if qtype not in ("noul", "choice"):
        raise RuntimeError(f"clef-flash 不支持 {qtype}（只支持 noul / choice）")
    q = _build_question(qtype, question, options)

    body = json.dumps({"model": "clef-flash", "state": state,
                       "questions": {"q": q}}, ensure_ascii=False).encode()
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
    payload = _post_json(CF_EP.format(aid=aid), body, headers, timeout)
    if not payload.get("success"):
        raise RuntimeError(f"clef API 报错 {payload.get('errors')}")
    ans = (payload["result"].get("answers") or {}).get("q")
    if ans is None:
        raise RuntimeError("clef 无 answers")
    usage = payload["result"].get("usage") or {}
    return {"answer": ans, "model": "clef-flash", "cost_usd": 0.0,
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}


# ─────────────────────────── 归一化 ───────────────────────────
def _coerce_probability(value):
    """Numeric answer values arrive as JSON numbers, but a malformed backend may
    hand back "0.7"/"nan". Coerce losslessly; leave non-numeric values alone
    so downstream formatting stays safe instead of raising."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def normalize(qtype: str, answer: dict, threshold: float = 0.5) -> dict:
    if qtype == "noul":
        p = _coerce_probability(answer.get("noul"))
        return {"type": "noul", "probability": p,
                "verdict": (isinstance(p, (int, float)) and p >= threshold)}
    if qtype == "choice":
        probs = answer.get("probabilities") or {}
        if not isinstance(probs, dict):
            probs = {}
        probs = {k: _coerce_probability(v) for k, v in probs.items()}
        # 边界: best 可能是空串或 0——不能再用 `or` 判空（0/"" 会误回退）。
        best = answer.get("choice")
        if best is None or best == "":
            try:
                best = max(probs, key=lambda k: probs[k]) if probs else None
            except TypeError:
                best = None
        probability = probs.get(best) if best is not None else None
        return {"type": "choice", "choice": best,
                "probability": probability, "probabilities": probs}
    if qtype == "score":
        s = answer.get("score")
        legend = answer.get("legend") or {}
        label = None
        if s is not None and legend:
            try:
                label = legend.get(str(int(round(s))))
            except Exception:
                label = None
        return {"type": "score", "score": s, "label": label,
                "legend": legend, "probabilities": answer.get("probabilities")}
    return answer


def decide(state, question, qtype="noul", options=None, backend="auto",
           threshold=0.5, timeout=60):
    """返回 {ok, backend, ...归一化结果, latency_ms, cost_usd, errors}"""
    if isinstance(options, str):
        options = [o.strip() for o in options.split(",") if o.strip()]

    order = {"jev": ["jev"], "clef": ["clef"],
             "auto": (["clef"] if qtype == "score" else ["jev", "clef"])}[backend]
    # score 只有 jev 支持；自动模式下 jev 失败即失败
    if backend == "auto" and qtype == "score":
        order = ["jev"]

    errors = []
    for name in order:
        t0 = time.time()
        try:
            raw = call_jev(state, question, qtype, options, timeout) if name == "jev" \
                else call_clef(state, question, qtype, options, timeout)
            out = normalize(qtype, raw["answer"], threshold)
            out.update({"ok": True, "backend": name,
                        "model": raw.get("model"),
                        "latency_ms": int((time.time() - t0) * 1000),
                        "cost_usd": raw.get("cost_usd"),
                        "input_tokens": raw.get("input_tokens"),
                        "output_tokens": raw.get("output_tokens"),
                        "errors": errors})
            return out
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
            continue

    return {"ok": False, "backend": None, "latency_ms": 0,
            "errors": errors or ["无可用后端"]}


def _fmt_prob(p) -> str:
    """p 可能为 None/NaN/非数值：格式化不能崩（quiet/json/普通三路共用防护）。"""
    if p is None:
        return "None"
    try:
        return f"{p:.3f}"
    except (TypeError, ValueError):
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser(description="判断层统一入口（jev-1.14 / clef-flash）")
    ap.add_argument("--text", help="待判断文本")
    ap.add_argument("--state-file", help="从文件读文本")
    ap.add_argument("--question", required=True, help="判断问题")
    ap.add_argument("--type", default="noul", choices=["noul", "choice", "score"])
    ap.add_argument("--options", default=None,
                    help="choice: '是,否'；score: '低,中,高'；noul 可选 '成立,不成立'")
    ap.add_argument("--backend", default="auto", choices=["auto", "jev", "clef"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="只输出结论，无元信息")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args()

    state = a.text
    if a.state_file:
        try:
            state = Path(a.state_file).read_text(encoding="utf-8", errors="ignore")
        except OSError as e:
            print(f"✗ 无法读取 --state-file: {e}", file=sys.stderr)
            return 1
    if not state:
        print("✗ 需要 --text 或 --state-file", file=sys.stderr)
        return 1

    r = decide(state, a.question, a.type, a.options, a.backend, a.threshold)

    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    elif not r["ok"]:
        print(f"✗ 判断失败: {' | '.join(r['errors'])}", file=sys.stderr)
    elif a.quiet:
        if r["type"] == "noul":
            print(f"{r['verdict']} {_fmt_prob(r.get('probability'))}")
        elif r["type"] == "choice":
            print(r["choice"])
        else:
            label = r.get("label")
            print(f"{label if label is not None else ''} {r['score']}".strip())
    else:
        if r["type"] == "noul":
            print(f"{'成立' if r['verdict'] else '不成立'}  p={_fmt_prob(r.get('probability'))}")
        elif r["type"] == "choice":
            print(f"{r['choice']}  p={_fmt_prob(r.get('probability'))}")
        else:
            label = r.get("label")
            legend = r.get("legend") or {}
            print(f"{label if label is not None else '?'}  score={r['score']}  "
                  f"(0..{len(legend)-1 if legend else '?'})")
        cost = r.get("cost_usd")
        cost_s = f"${cost:.7f}" if isinstance(cost, (int, float)) else "免费"
        print(f"  backend={r['backend']} ({r['model']}) {r['latency_ms']}ms "
              f"in={r.get('input_tokens')} out={r.get('output_tokens')} cost={cost_s}",
              file=sys.stderr)

    return 0 if r["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
