# qora-Hermes-jev

> Formerly `jev-router` (repo renamed 2026-12-08; the plugin ID and install path remain `jev-router`).

**Jev decision-routing middleware for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

Before the first main-model call of each turn, a tiny decision model
(OpenRouter `~typesafe/jev-latest`) classifies the user request into
`simple / medium / hard` and assesses risk. The middleware then rewrites
`request["model"]` to a cheaper model when it is safe to do so — same
provider, same client, zero changes to Hermes core.

```
user turn ──► Jev decision (~2s, ~$0.00003)
              ├─ simple + low risk ──► cheap fast model
              ├─ medium + low risk ──► mid-tier model
              ├─ hard / risky / low confidence ──► flagship (unchanged)
              └─ timeout / error / no key ──► flagship (fail-open)
```

## Measured results (author's deployment, 2026-12-06/07)

57 real-traffic events / 52 decisions logged (gateway + CLI + cron turns), flagship `qwen4-max`:

| metric | value |
|---|---|
| turns downgraded to a cheaper model | **25 / 52 (48%)** — 22× flash, 3× mid |
| turns kept on flagship (hard/risky/low-confidence) | 27 |
| fail-open events (router never blocked a turn) | 4 |
| decision latency | mean 1.98s, median 1.89s, max 5.07s |
| decision cost | mean **$0.000028**, total $0.0014 for 52 decisions |

Decision overhead is ~3 hundredths of a cent per turn; a single downgraded
turn on a typical flagship-vs-flash price spread saves orders of magnitude
more than that. Verify the wire-level effect with `response.model` in your
provider logs — Hermes' local usage accounting records the *configured*
model, not the routed one.

## Design & safety

- **One decision per turn**: only fires when `api_call_count == 1`. Tool-loop
  iterations pass through untouched. Retries of the first call reuse the
  cached decision (one Jev call per turn even across provider retries).
- **Fail-open everywhere**: decision timeout (8s default, enforced as a
  TOTAL deadline — a slow-drip response cannot stretch it), HTTP error,
  malformed response, missing key, or any internal exception → the original
  request proceeds unchanged. Exceptions raised by the downstream provider
  call propagate untouched, so the host's error classification and retry
  logic keep working. The router can never block your agent.
- **Risk gate**: `risky ≥ 0.5` (irreversible ops, production config, real
  money) or `tier confidence < 0.3` → keep the flagship model. Non-finite
  values (NaN/inf, including JSON string `"nan"`) are treated as
  low-confidence + high-risk → flagship.
- **No redirect following**: the decision HTTP client refuses 30x redirects
  (fail-open) so the API key can never be forwarded to another host.
- **Same-provider only**: rewrites `request["model"]` and nothing else.
  `base_url`/`api_key` come from the agent's client lifecycle
  (`client_lifecycle.py`), so cross-provider routing is intentionally out of
  scope. All route targets must exist on your current gateway.
- **Auditable**: every decision appended to
  `<HERMES_HOME>/logs/jev-router.jsonl`
  (`tier, confidence, risk, latency, cost, original_model, routed_model, action`).
- **Config without code**: `<HERMES_HOME>/jev/router.json` overrides routes,
  thresholds, timeouts, and the enable switch.

## Install

Requires a Hermes build with the plugin middleware API
(`ctx.register_middleware("llm_execution", fn)`).

```bash
# 1. copy the plugin folder into your Hermes plugins dir
cp -r jev-router  <HERMES_HOME>/plugins/jev-router

# 2. credentials — env var (preferred) or config file
export OPENROUTER_API_KEY=sk-or-...
#   or: <HERMES_HOME>/jev/config.json  ->  {"openrouter_api_key": "sk-or-..."}

# 3. remap routes to models on YOUR gateway (check GET /models first!)
cp router.example.json <HERMES_HOME>/jev/router.json
# edit routes: simple/medium/hard -> your model names

# 4. enable — plugins.enabled is an ALLOW-LIST: keep your existing entries!
hermes config set plugins.enabled '["<your-existing-plugins>","jev-router"]'

# 5. restart the gateway, send a trivial message ("hi"), then verify:
tail -1 <HERMES_HOME>/logs/jev-router.jsonl
# expect: "tier":"simple","action":"routed","routed_model":"<your cheap model>"
```

No key configured? The plugin logs `skip/no_key` and passes everything
through — safe to install before you have credentials.

## Config

Defaults ship in `router.example.json`; override by editing
`<HERMES_HOME>/jev/router.json`. The precheck bounds are our own
cost/latency/correctness **guardrails, not API limits** — the API has been
tested to accept 128 options / 16 questions / 200KB state as of 2026-12-08.

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | master switch; `false` = instant pass-through |
| `routes` | placeholders | `simple/medium/hard` model names on your gateway |
| `timeout_seconds` | `8` | total deadline for one Jev decision call |
| `min_confidence` | `0.3` | below this confidence → keep flagship |
| `max_risk_for_downgrade` | `0.5` | at/above this risk → keep flagship |
| `prompt_char_limit` | `1500` | chars of user text sent to Jev for routing |
| `daily_cap_calls` | `0` | max decision calls per local day; `0` = unlimited |
| `direct_answer` | off | optional prefix-triggered judgment intercept |

`daily_cap_calls` caps **decision calls** (not tokens) per local day — the
host runs CST, no timezone config is needed. The counter lives in
`<HERMES_HOME>/jev/spend.json`, resets when the local date changes, and any
file error fails open (a turn is never blocked by a broken counter); corrupt,
negative, or implausibly large counters reset to zero. The counter increments
before the POST, so a call that dispatches and then fails (connect/HTTP error)
still consumes quota. Routing decisions and direct-answer intercept calls
draw from the same counter. The serialized decision body is capped at 512 KB
regardless of the per-question bounds.

## Pitfalls (learned the hard way)

- `hermes plugins enable jev-router` can hang >90s on some Windows setups;
  setting `plugins.enabled` via `hermes config set` is reliable. Remember it
  **replaces** the whole allow-list.
- Jev is a *decision* model, not a chat LLM. The body must be
  `{model, state, questions}` with `choice`/`noul` question primitives, and
  answers are read from `answers.tier.choice` / `answers.risky.noul`.
  Posting chat-style `messages` fails.
- Local usage tables (`state.db`) show the configured model even when
  routing worked. Trust the wire `response.model` and the router log.
- Route targets must be verified against your gateway's `/models` list —
  a name that exists on OpenRouter may not exist on your provider.

## Layered usage (接法B)

Two layers, one principle: judgment-style work (grading / filtering / yes-no)
should not burn main-model tokens.

```
                 ┌────────────────────────────────────────────┐
 user turn ──►    │ jev-router llm_execution middleware        │
                  │  api_call_count == 1 ?                     │
                  └───────────────┬────────────────────────────┘
                                  │
                ┌─────────────────┴─────────────────┐
                │ direct_answer (opt-in, 接法B)      │
                │ prefix hit?  e.g. "/judge "        │
                └──────┬──────────────────┬─────────┘
                       │ yes              │ no
                       ▼                  ▼
              Jev answers directly   tier+risk routing
              (noul/choice/score)    simple/medium/hard
              synthetic chat          ──► main model
              completion, no          (conversational work)
              main-model call
```

- **Judgment layer** — `scripts/judge.py` (CLI, standalone, stdlib-only) for
  batch/scripted grading and filtering, or the optional `direct_answer`
  intercept for prefixed judgment turns inside a Hermes session. Jev output is
  structured and costs ~$0.00003 per call — 100–1000× cheaper than one
  main-model turn.
- **Conversational layer** — the existing tier router. Everything the judgment
  layer doesn't claim keeps flowing through normal routing.

### direct_answer config

```json
{
  "direct_answer": {
    "enabled": false,
    "trigger_prefixes": ["/judge "],
    "question": "这条用户消息的判断结论是什么？",
    "type": "noul",
    "options": ["成立", "不成立"],
    "max_prompt_chars": 4000,
    "min_confidence": 0.6
  }
}
```

- Trigger is **explicit prefixes only** — the stripped user message must start
  with one of `trigger_prefixes`. An empty list never intercepts, and no fuzzy
  semantic matching is ever attempted, so a normal conversation cannot be
  hijacked.
- On a hit, the middleware calls Jev once and returns a synthetic
  `chat.completion` (`choices[0].message.content` holds a formatted
  verdict/choice/score plus backend + cost). `next_call` is not invoked, so the
  main model is never billed.
- On any failure — timeout, malformed answer, NaN/inf probability, low
  confidence — it logs `direct_answer_fail_open` and falls back to the tier
  router, then `next_call`. The router can never block a turn.
- `max_prompt_chars` truncates only the Jev state copy; the original request is
  unchanged. `log_prompt_head` applies to direct-answer logs too.

### scripts/judge.py

```bash
# yes/no (noul), auto backend (jev then clef fallback)
python3 scripts/judge.py --text "半年内连续两个季度毛利率下滑" \
  --question "是否构成基本面恶化" --type noul

# multiple choice
python3 scripts/judge.py --text "小改动，改几行代码就行" \
  --question "放哪台机器跑" --type choice --options "云上,NAS"

# score + JSON output (machine-readable)
python3 scripts/judge.py --text "..." --question "风险等级" \
  --type score --options "低,中,高" --json
```

Exit codes: `0` success / `1` bad arguments / `2` all backends failed.
Credentials: `OPENROUTER_API_KEY` from `$HERMES_HOME/.env` (falls back to
`/root/.hermes/.env`); Cloudflare fallback reads `$HERMES_HOME/.cf.account` and
`.cf.token`.

## Privacy

By default the first 80 chars of the user message are logged
(`prompt_head`) for debugging. Set `"log_prompt_head": false` in
`router.json` to log decisions with no user content. No API key is ever
logged or bundled.

## Changelog

### 1.4.0 — pre-send guardrails + daily budget gate

- Pre-send `_precheck` runs at the top of `_decide` and bounds `state`
  (≤250000 chars), `questions` (≤16, typed `noul`/`choice`/`score`),
  per-question `instructions` (≤2000 chars), `choice` criteria (dict of 2..64
  string→string entries), and `score` criteria (list of 2..64 strings, since
  Jev requires an array for score). A separate serialized-body cap (≤512 KB)
  catches oversized criteria values. These are our own guardrails, not API
  limits — the API has been tested to accept 128 options / 16 questions /
  200KB state as of 2026-12-08. Violations log `precheck_reject` and fail
  open.
- New `daily_cap_calls` config (default `0` = unlimited) caps decision CALLS
  per local day. The counter is written atomically to
  `<HERMES_HOME>/jev/spend.json`, resets on day rollover, and any file error
  fails open so a turn still completes on the original model. A cap of `0`
  leaves spend.json untouched (identical side effects to v1.2.0). Both
  routing and direct-answer intercept calls draw from the same counter, and
  the increment happens before the HTTP send (conservative).

### 1.3.0 — layered usage (接法B)
Optional direct-answer intercept + portable judge.py CLI.
- New `direct_answer` config (default `enabled: false`): an explicit
  `trigger_prefixes` match on the first call of a turn sends the question to
  Jev and returns a synthetic chat.completion (noul/choice/score) without a
  main-model call. Failure/timeout/NaN/low-confidence always fail-open to the
  original tier route, then `next_call`.
- `scripts/judge.py` ships standalone (stdlib-only): portable `$HERMES_HOME`
  paths, total-deadline + 1 MB cap + redirect refusal, 429/401-rate-limit
  retry with clef fallback, `--version`, and None-safe probability formatting.
- Default configuration remains byte-for-byte equivalent to v1.2.0 apart from
  the version number.

### 1.2.0 (2026-12-07)
Hardened after an adversarial code audit (Hunter → Skeptic → Referee, all
findings reproduced against the real host middleware chain; 11/11 regression
tests pass):
- Downstream provider exceptions now propagate untouched instead of being
  masked by a second `next_call` invocation (host retry classification kept).
- NaN / `"nan"` confidence or risk values can no longer bypass the safety
  gates; non-finite → keep flagship.
- Retries of the first API call reuse one cached decision (no duplicate
  Jev billing per turn).
- Decision timeout is a total deadline (slow-drip responses fail open on
  budget); response size capped at 1 MB.
- HTTP redirects are refused (API key never forwarded cross-host).
- `benchmark.py` tolerates non-numeric cost/latency rows.

### 1.1.0
Initial distributable package (plugin + example config + handoff + benchmark).

## License

MIT
