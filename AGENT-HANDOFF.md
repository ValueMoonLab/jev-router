# Agent handoff — install & verify jev-router on another Hermes instance

Audience: a Hermes agent (not a human). Execute in order; every step has a
hard verification. Do not claim success without the stated evidence.

> **v1.2.0 status**: audited with Bug Hunter 3.2.1 (Hunter→Skeptic→Referee).
> 5 confirmed bugs fixed (downstream exception masking, non-finite decision
> values, retry re-billing, per-socket-only timeout, benchmark crash) +
> redirect hardening (decision POST never follows redirects; key cannot leak
> cross-host). Regression suite: 11/11 pass against the real host middleware
> chain. See README Changelog.

## Preconditions (check, don't assume)
1. `hermes --version` — record it. Middleware API required:
   `grep -n "register_middleware" <install_dir>/hermes_cli/plugins.py`
   must show the plugin context method, and `llm_execution` must be a
   supported kind. If absent, STOP: this Hermes build is too old.
2. Identify HERMES_HOME (`hermes config get` / env). All paths below are
   relative to it.
3. Ask the user for an OpenRouter API key OR confirm
   `OPENROUTER_API_KEY` is already set in the environment the gateway runs
   with. Never read keys out of unrelated config files without permission.
4. List the gateway's models (`GET {base_url}/models` with the gateway key)
   and pick three real model names for simple/medium/hard. A model that
   exists on OpenRouter but not on this gateway is a routing failure.

## Install
5. Copy this folder to `<HERMES_HOME>/plugins/jev-router/`
   (needs `plugin.yaml` + `__init__.py` at the folder root).
6. Write `<HERMES_HOME>/jev/router.json` from `router.example.json` with the
   three verified model names. Keep `enabled: true`.
7. Key: env var preferred; else `<HERMES_HOME>/jev/config.json`
   `{"openrouter_api_key": "..."}`. Never log the key.
8. Enable WITHOUT dropping existing plugins (allow-list is replaced whole):
   read current `plugins.enabled`, append `"jev-router"`, then
   `hermes config set plugins.enabled '<full JSON list>'`.
   Avoid `hermes plugins enable` (can hang >90s on Windows).
9. Restart the gateway using this machine's established restart procedure
   (see skill operations/hermes-ops if present). Verify the PID changed.

## Verify (all three, in order)
10. CLI smoke: `hermes -z "hi"` completes normally.
11. Log evidence: last line of `<HERMES_HOME>/logs/jev-router.jsonl` shows
    `"event":"decision"`, `"tier":"simple"`, `"action":"routed"`,
    `routed_model` = your cheap model. No key → `skip/no_key` is expected
    pass-through, not a crash.
12. Wire evidence: the provider response for that turn reports the cheap
    model (`response.model`). Local usage tables record the CONFIGURED
    model — they are not routing proof.
13. Fail-open proof: temporarily set an invalid `decision_url` in
    router.json, send one message, confirm the turn still completes and the
    log shows `fail_open`. Restore router.json afterwards.
14. Run `python benchmark.py` after a day of traffic; report downgrade
    rate, decision latency/cost, fail-open count to the user.

## Rollback
Remove `"jev-router"` from `plugins.enabled` (keep the rest), restart the
gateway. Or set `"enabled": false` in router.json — instant pass-through,
no restart needed.
