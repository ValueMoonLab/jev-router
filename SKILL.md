---
name: jev-router-typed-questions
description: Use when authoring or tuning jev-router decision questions and tags.
---

# jev-router: writing good decision questions

Use this guide when you write or tune questions for the jev-router plugin
(`__init__.py`, OpenRouter `~typesafe/jev-latest`). Well-typed questions are
what make routing and judgment reliable; sloppy phrasing is the usual reason
a decision mis-classifies.

## Question types

| type | use when | answer shape |
|---|---|---|
| `noul` | yes/no judgment (risky? valid? complete?) | probability 0..1 |
| `choice` | picking one bucket from a fixed set | label + probabilities |
| `score` | ordering on a numeric scale (risk 1..5, urgency) | numeric score + legend |

- `noul` is for binary gates. Keep it to one yes/no question.
- `choice` is for mutually-exclusive buckets such as `simple/medium/hard`.
- `score` is for monotone scales; give levels from low to high.

## Instructions

Write instructions as one clear ask, no compound questions.

- Good: "这条请求需要哪个档位的模型来处理？"
- Avoid: "判断这条消息的模型档位、风险等级以及是否适合直接回答。"

## Criteria: behavior, not labels

Describe what each bucket *looks like* in the input, not the label itself.

- Good:
  `"simple": "寒暄、闲聊、简单事实问答"`,
  `"hard": "多步推理、复杂架构设计、高风险金融/运维决策"`
- Weak:
  `"simple": "简单"`, `"hard": "难"`

For `choice`, criteria must be a dict of 2..64 string→string descriptions.
For `score`, criteria must be a **list** of 2..64 strings (Jev requires an
array for score; a dict is rejected with 400). For `noul`, criteria is
optional; when used, the legal form is `{"true": "...", "false": "..."}`.

## min_confidence tuning

- Router default `0.3`: below this tier confidence the flagship is kept.
- Direct-answer default `0.6`: judgment turns need stronger confidence.
- Raise it when mis-routes are expensive; lower it only if you accept more
  downgrades on weak signals. NaN/inf are always treated as low confidence.

## Cost model

- Input `$0.042/M`, output free.
- A typical decision costs ~`$1.4e-5`; a downgraded main-model turn usually
  saves far more than the decision cost.

## Latency

Median decision latency is ~2s in the author's deployment. Budget for it only
on the first main-model call of a turn; later tool-loop calls pass through.

## Caching

- Only `api_call_count == 1` is decided; one decision per turn.
- Retries of that first call reuse the cached decision (no re-billing).
- Direct-answer failures are cached per (session, turn) and reused.

## Fail-open contract

Any precheck rejection, daily cap, timeout, HTTP error, or malformed answer
fails open: the original model proceeds unchanged. Never let a question or
budget mistake block a turn.

## Budget guardrails

- `prompt_char_limit` (default `1500`): chars of user text sent for routing.
- `daily_cap_calls` (default `0` = unlimited): max decision **calls** per
  local day, not tokens. Counter lives in `<HERMES_HOME>/jev/spend.json` and
  resets on local-date rollover (host runs CST).
- Routing decisions and direct-answer intercept calls draw from the same
  counter. The increment happens before the POST, so a dispatched call that
  later fails (connect/HTTP error) still consumes quota.

Precheck also bounds the serialized decision body to 512 KB. A corrupt,
unreadable, negatively-counted, or implausibly large `spend.json` is reset to
zero and never blocks a turn; `daily_cap_calls: 0` does not touch the counter
file.

Precheck bounds are router guardrails, not API limits: the API has been tested
to accept 128 options / 16 questions / 200KB state. Keep questions small and
specific anyway.
