# Bug Hunter 3.2.1 对抗审计 — jev-router `feat/direct-answer-layer`

- 对象: `feat/direct-answer-layer`（基线 `main` = v1.2.0，PR 变更 `e104cff..6cee7c4`）
- 参考宿主: `/root/.hermes/hermes-agent` 的 `hermes_cli/middleware.py`、`agent/turn_api_call.py`、`agent/transports/chat_completions.py`、`agent/transports/anthropic.py`
- 结论: 4 个 finding 经三段式审判确认并已修复；回归 27/27 通过。

## 三轮概览

### 1. Hunter（有罪推定）

攻击面逐项核对：合成响应 schema、拦截层绕过/误触发、fail-open 单次调用约束、`_decide` 重构回归、缓存交互、`judge.py` 边界、隐私、Murphy 场景。

#### Finding 表

| # | 标题 | Hypothesis | Hunter 初步 |
|---|------|-----------|-------------|
| H1 | direct-answer 未按 (session,turn) 缓存 | 拦截失败转 tier 后，同调用重试会再次扣 Jev | 复现：一次 turn 内 3 次 `_decide`；模式在路由/直答之间翻转 |
| H2 | 合成响应仅适配 `chat_completions` | Anthropic/Bedrock/Codex 传输层会按各自 schema 读 `response.content` 等属性 | AnthropicTransport.validate=False，normalize 抛 `AttributeError: 'SimpleNamespace' object has no attribute 'content'` |
| H3 | `judge.py` 字符串概率/非数值边界 | `normalize`/`_fmt_prob` 对 malformed 后端返回抛 TypeError/ValueError | 复现：`normalize('noul', {'noul':'0.7'})` 抛 TypeError；choice 字符串概率可触发 `_fmt_prob` ValueError |
| H4 | `judge.py --state-file` 不可读 | `Path.read_text` 未捕获 OSError | 复现：打印 traceback，而非文档承诺的退出码 1 |

以下假设经 Skeptic 否决：合成对象缺 `choice.index`/`message.role`；`usage=None` 会计崩溃；流式路径返回非迭代对象；`trigger_prefixes` 多模态 content list 绕过；`next_call` 在拦截分支调用两次/零次；密钥落日志。

### 2. Skeptic（逐条证伪）

- H1: **confirmed**。前置条件成立——宿主重试不递增 `api_call_count`（BH-004 已论证并测试覆盖），拦截失败会 fallthrough 到 tier 路由；mgr 链测试与实际宿主一致，非 stub 假阳性。
- H2: **confirmed**。条件为“用户在非 OpenAI 兼容宿主启用 direct_answer”这一未文档限制的配置；但 README 无任何 api_mode 限制，且中间件签名已接收 `api_mode`，故属真实可达缺陷而非测试环境假象。
- H3: **confirmed**（Low）。真实后端返回数值时不可触发，但 CLI 是独立工具，面向 malformed/第三方后端输入，应优雅失败。
- H4: **confirmed**（Low）。纯 UX/退出码缺陷，与安全无关。
- 否决项：H5 `index`/`role` 缺失、流式路径、`usage=None`、双 `next_call`、密钥日志——宿主读取路径均使用 `getattr()`/短路空值保护，双调用受 `next_called` 标志约束；无真实触发前提。

### 3. Referee（最小复现 + 修复）

#### F1 — direct-answer 未缓存导致的重复扣费/模式翻转（Medium）

复现（旧代码，两帧 `api_call_count=1`、同 session/turn）：

```text
attempt1: result=str
attempt2: result=SimpleNamespace
JEV calls across two retry-identical frames: ['direct', 'tier', 'direct']
```

修复 (`__init__.py`)：新增 `_direct_cache` + `_DIRECT_FAILED` 哨兵，按 `(session, turn, original_model)` 缓存直答结果；失败也被缓存，后续重试走同一 tier 决策。修复后：

```text
attempt1: result=str
attempt2: result=str
JEV calls across two retry-identical frames: ['direct', 'tier']
```

#### F2 — 合成响应与传输层失配（Medium）

复现：

```text
anthropic validate: False
anthropic normalize error: AttributeError 'types.SimpleNamespace' object has no attribute 'content'
```

修复 (`__init__.py`)：`direct_answer` 仅在 `kwargs["api_mode"] in (None, "chat_completions")` 时启用；其他传输层 fallthrough 到 tier 路由。`chat_completions` 合成对象经宿主 `ChatCompletionsTransport.normalize_response` 验证通过。

#### F3 — `judge.py` 非数值概率崩溃（Low）

修复 (`scripts/judge.py`)：新增 `_coerce_probability` 对数值字符串做 `float()` 归一；choice 的 `max()` 回退容错；`_fmt_prob` 对 TypeError/ValueError 返回 `str(p)`。复现后验证：

```text
noul '0.7' -> {'type':'noul','probability':0.7,'verdict':True}
_ fmt_prob('abc') -> 'abc'
```

#### F4 — `judge.py --state-file` 不可读崩溃（Low）

修复 (`scripts/judge.py`)：捕获 `OSError`，打印人读错误并 `return 1`。

## 最终验证

- `python3 -m py_compile __init__.py scripts/judge.py tests/regress.py` → 通过
- `HERMES_AGENT_SRC=/root/.hermes/hermes-agent python3 tests/regress.py` → `27/27 PASS`
- 新增回归：`direct_answer retry reuses one decision`、`direct_answer skips non-chat_completions api_mode`

## 严重度计数

- Critical: 0
- High: 0
- Medium: 2（F1、F2）
- Low: 2（F3、F4）
