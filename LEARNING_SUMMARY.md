# Agent 编排模块（LangGraph StateGraph + MemorySaver）— 学习总结

> 给审查方的说明：这份总结是学习者本人写的，配套源码是同目录的 `langgraph_m1_state.py`（396 行）。
> 请逐条对照行号核对；第 7 节是我主动列出的已知缺口，不要替我遮掩。
> 全部命令使用 `uv run`（uv 0.13.13 / Python 3.14.5）。

---

## 0. 一句话定位

这是一个**会查订单、会退款、还记得上一轮说过什么**的电商客服 Agent 骨架，外加一组自检题。
它**不训练模型**——模型是现成的（Groq 上的 `openai/gpt-oss-20b`）。Python 只干三件事：把工具说明书递给模型 → 执行模型选中的函数 → 把结果记进账本。

记这一句就够：**模型负责"决定调哪个工具"，Python 负责"执行 + 记账"，7 道题负责"证明没记错"。**

---

## 1. 术语（先用大白话定义）

| 术语 | 一句话定义 | 代码锚点 |
|---|---|---|
| **StateGraph** | 一张流程图：节点是干活的人，边决定下一步去哪 | `build_graph()` 278–289 行 |
| **节点 / 条件边** | 节点 = 执行一段 async 函数；条件边 = 看一眼 state 再选路由 | `agent_node` / `tools_node` / `should_continue()` 271–275 行 |
| **MemorySaver** | 给每个 `thread_id` 一个小本子记住聊到哪；**进程重启就擦掉** | 289 行 compile 参数 |
| **`thread_id`** | 小本子的编号，也是幂等键的前半段 | 144 行、255 行 |
| **`add_messages` reducer** | 新消息**追加**到列表，不覆盖旧消息 | 139 行 `Annotated[..., add_messages]` |
| **ToolMessage** | 工具干完活写给模型的回条，必须带 `tool_call_id` | 266 行 |
| **幂等键** | 给每次操作发唯一编号，重复提交系统认出是同一件，只做一次 | `f"{thread_id}:{tool_call_id}"` 255 行 |
| **checkpointer** | 每轮结束把整个本子按 `thread_id` 存起来的管理员 | 289 行 |

---

## 2. 代码分成 6 块

| 行号 | 这块是什么 | 大白话 |
|---|---|---|
| 40–44 | `ORDERS` / `REFUNDS` | 假的订单表和退款记录表，模拟数据库 |
| 58–63 | `SYSTEM_PROMPT` | 给模型的行为规则（含英/中/马三语退款说法） |
| 69–132 | 两个业务函数 + `TOOLS` + `TOOL_FUNCS` | 真函数 / 给模型看的说明书 / 名字到函数的查表 |
| 138–144 | `AgentState` | 小本子的格式：4 个格子 |
| 147–289 | 翻译器 + 两个节点 + 路由 + 建图 | 流程图：谁问模型、谁干活、下一步去哪 |
| 295–392 | `run_acceptance` | 7 道自检题，跑完打印 PASS |

### 2.1 `AgentState`（138–144 行）— 本子的四个格子

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    last_order_id: str | None
    refund_status: str | None
    thread_id: str | None
```

- **`messages`**：对话流水账。`add_messages` 让节点返回的 `messages` **追加**到旧列表后面，不是替换。删掉它，第二轮之后本子里只剩最后一轮，模型就失忆。
- **`last_order_id`**：专门记订单号。工具节点每看到带 `order_id` 参数的调用就写一次（249–250 行）。它存在的唯一理由：用户下一轮说"退款"却不给单号。
- **`refund_status`**：记退款状态。删掉程序照样跑，但图上看不出"这单退过款"。
- **`thread_id`**：**必须显式写在这里**，不能只放在调用配置 `config` 里——节点函数只能读 `state`，读不到 `config`。删掉它，255 行 `state.get('thread_id','default')` 拿默认值，所有客户的退款键全变成 `default:xxx`，G6 当场挂。

### 2.2 `tools_node`（242–268 行）— 整个模块的心脏

```python
    for tc in last.tool_calls:
        name, args = tc["name"], dict(tc["args"])
        if "order_id" in args:
            updates["last_order_id"] = args["order_id"].upper()

        if name == "submit_refund_request":
            args["idempotency_key"] = f"{state.get('thread_id', 'default')}:{tc['id']}"
            updates["refund_status"] = "submitted"

        try:
            content = await asyncio.wait_for(TOOL_FUNCS[name](args), timeout=TOOL_TIMEOUT)
        except asyncio.TimeoutError:
            content = f"Tool '{name}' timed out after {TOOL_TIMEOUT}s. Tell the user; do not retry automatically."
        except Exception as exc:
            content = f"Tool '{name}' failed: {type(exc).__name__}: {exc}"
        content = str(content)
        results.append(ToolMessage(content=content, tool_call_id=tc["id"]))

    return {**updates, "messages": results}
```

逐行要点：
1. 243 行 `last = state["messages"][-1]` 一定是带 `tool_calls` 的 AIMessage——因为条件边只在 `last.tool_calls` 非空时才转到这里。这是图和节点之间的默契。
2. 247 行是**循环**不是取第一个：模型一次可能请求多个工具，必须全量回填。
3. 248 行 `dict(tc["args"])` 复制一份参数，因为下一步要往里塞 `idempotency_key`，直接改原对象会污染 `messages` 里那条 AIMessage。
4. 249–250 行：G2 记忆的根本来源。**记忆不是模型给的，是这行写的。**
5. 254–256 行：只有退款工具才拼幂等键；`thread_id` 来自本子，`tc['id']` 是模型给这次调用的唯一编号。
6. 259 行 `asyncio.wait_for(...)`：调用方掐表，工具本身不知道超时。删掉它，工具卡住就永久挂死。
7. 260–263 行：超时和普通异常都**转成字符串**而不是 `raise`。在这里 `raise`，FastAPI 层就是 500，本子永远卡在"有工具调用、没有回条"的残缺状态。
8. 266 行 `tool_call_id=tc["id"]`：回条必须带同一个 ID，否则模型对不上是哪次请求。

### 2.3 `agent_node`（215–239 行）— 问模型

- `temperature=0.0`：同一句话尽量给同样的决定，验收才可重复。
- 223 行：`SYSTEM_PROMPT` + **全部历史消息** + `TOOLS` 说明书一起发给模型。
- 224 行 `tools=TOOLS`：传的是**手写原生 OpenAI schema**（93–125 行），不是从 Python docstring 自动生成的。模型看到的描述是 98、113 行那两句。
- 229–238 行：`json.loads(tc.function.arguments)` 把 OpenAI 那边的字符串参数转回 Python 字典，后面才能用 `args["order_id"]` 取值。删掉这段，条件边永远走不到 `tools`。

### 2.4 `_openai_messages`（147–169 行）— 翻译器

LangGraph 内部用 `HumanMessage`/`AIMessage`/`ToolMessage` 记账；Groq 只认 `{"role":..., "content":...}` 字典。三个分支：用户话 → `role=user`；工具回条 → `role=tool` **且必须带 `tool_call_id`**；模型旧话 → `role=assistant`，如果当年发过工具调用要把 `tool_calls` 一起带回去（163 行 `json.dumps`，因为 OpenAI 要求 `arguments` 是字符串）。这是"多轮"成立的基础——模型每次拿到完整历史，不是只拿最新一句。

### 2.5 `should_continue` + `build_graph`（271–289 行）— 谁决定下一步

```python
def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

def build_graph() -> Any:
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=MemorySaver())
```

条件边挂在 `agent` 上：模型想调工具 → `tools`；不想 → END。`tools` 跑完**固定回到 `agent`**，形成循环——这是 Agent 和一次性 API 的区别。`MemorySaver` 是进程内内存，重启就没了；多 worker 各存一份，同一 `thread_id` 可能落到不同进程，所以启动必须 `--workers 1`。

真实图结构（用 `graph.get_graph()` 导出）：

```
nodes: ['__start__', 'agent', 'tools', '__end__']
edges: [('__start__','agent'), ('agent','__end__'), ('agent','tools'), ('tools','agent')]
state: ['messages', 'last_order_id', 'refund_status', 'thread_id']
tools: ['check_order_status', 'submit_refund_request']
```

---

## 3. 一次对话怎么走（放电影，每帧三拍）

### 帧 1–4｜第 1 轮：`Check order SO-12345`

- **① 看到什么**：日志 `tool=check_order_status args={'order_id': 'SO-12345'} -> Order SO-12345: status=shipped, amount=RM259.00`
- **② 哪行代码跑**：307 行 `graph.ainvoke` 塞进 `messages` → 215 行 `agent_node` 问 Groq → 229 行模型回 `tool_calls` → 271 行条件边转 `tools` → 243 行取最后一条 → 248 行复制参数 → 249–250 行记订单号 → 259 行 `wait_for` 执行 → 266 行包成 `ToolMessage`
- **③ 账本如何变化**：`messages` 追加 4 条（Human → AI 带工具调用 → ToolMessage → AI 最终答复）；`last_order_id = SO-12345`

### 帧 5–6｜第 2 轮：`Please refund it`（不给订单号）

- **① 看到什么**：`PASS G2`；日志 `submit_refund_request args={'idempotency_key': 'customer-A:call-refund-5', 'order_id': 'SO-12345'}`
- **② 哪行代码跑**：316 行第二次 `ainvoke` 输入里**没有** `last_order_id`，但 `cfg_a` 让 `MemorySaver` 把上一轮本子取回来。223 行把整段历史发给模型，61 行 prompt 告诉它"退款不给单号就复用前面的"，模型发出 `submit_refund_request(order_id='SO-12345')`。255 行拼键。
- **③ 账本如何变化**：`messages` +2；`refund_status = submitted`；`last_order_id` 仍是 `SO-12345`；`REFUNDS` 多一条 `customer-A:fc_xxx`

### 帧 7｜马来文：`Tolong pulangkan duit saya`

- **① 看到什么**：`PASS G7`，日志 `submit_refund_request ... idempotency_key='customer-BM:call-refund-5'`
- **② 哪行代码跑**：live 靠 61 行 prompt 的三语提示 + 模型语义理解；mock 靠 184–185 行词典 `("退款", "refund", "pulangkan", "bayar balik", "wang balik")`
- **③ 账本如何变化**：同 G2，退款记录落在 `customer-BM:` 前缀下

### 帧 8｜工具卡住

- **① 看到什么**：`tool=... -> Tool 'check_order_status' timed out after 0.2s.`
- **② 哪行代码跑**：259 行 `wait_for` 到 0.2 秒掐断 → 260 行接住 `TimeoutError` → 261 行变成人话 → 266 行包成 ToolMessage
- **③ 账本如何变化**：`messages` 多一条超时回条；`last_order_id` 照常更新；进程没挂，图继续回到 `agent`

> 注意：**7 帧 ≠ 7 道题**。7 帧是一次运行的慢放；7 道题是验收脚本给自己出的判断题。

---

## 4. 七条 Gate：干什么 → 怎么运作 → 防什么翻车

先定词：这里的"请求"不是 HTTP 请求，是"往图里喂一次输入"（`graph.ainvoke`）或直接"调一次工具函数"。裁判是本地 Python 的 `assert`，模型只是被测链路里的一环。

| 题 | 请求形式 | 调 Groq？ | 判分看什么 |
|---|---|---|---|
| G1 | 读 `TOOLS` 清单 | ❌ | 工具名集合 |
| G2 | 同一 `thread_id` 连发两句 | ✅ | `last_order_id` + ToolMessage |
| G3 | 给另一个 `thread_id` 发一句 | ✅ | `last_order_id` 是 None |
| G4 | 直接调退款函数两次 | ❌ | `REFUNDS` 条数 + 返回文本 |
| G5 | 把工具换成慢的，再发一句 | ✅ | ToolMessage 里有 `timed out` |
| G6 | 检查 `REFUNDS` 的键 | ❌ | 键的前缀 |
| G7 | 同一 thread 发马来文退款 | ✅ | 退款 ToolMessage |

### G1｜业务工具体检（299–303 行）
- **干什么**：确认工具清单里没有 `get_weather`，只剩查订单和退款。
- **怎么运作**：抽 `TOOLS` 名字成集合 → 断言 `get_weather` 不在、集合恰好等于两个业务工具。
- **防什么翻车**：防"教程 Demo 残留"，面试官看到天气工具就判复制粘贴。

### G2｜同会话多轮记忆（305–322 行）
- **干什么**：第 1 轮查 `SO-12345`，第 2 轮只说"退款"，看还记不记得。
- **怎么运作**：同一个 `cfg_a` 连发两次；`MemorySaver` 取回旧本子；`_openai_messages` 把整段历史发给模型。
- **防什么翻车**：防"每次失忆的普通 API"。真实用户不会每句都重复订单号。

### G3｜跨会话隔离（324–336 行）
- **干什么**：从没来过的客户 B，本子里不能混进 A 的单号。
- **怎么运作**：新 `thread_id=customer-B` → 无旧账本 → 用传入的 `None` 初始化 → 模型看到 "Hello, any update?" 不调工具 → END。
- **防什么翻车**：防串号泄密。若 state 写成全局 Python 变量而非按 `thread_id` 分区，并发时张三能看到李四的订单——电商场景 P0。

### G4｜退款幂等（338–345 行）
- **干什么**：同一个键提交两次，只记一笔。
- **怎么运作**：**绕过图**直接调两次 `submit_refund_request`；第一次写入 `REFUNDS`（89 行），第二次 79–80 行早退。
- **防什么翻车**：防"用户点两下，后台退两笔"。中断恢复时节点会从头重跑，没有幂等键就直接重复打钱。

### G5｜工具超时熔断（347–367 行）
- **干什么**：工具卡住时返回"超时了"而不是崩掉。
- **怎么运作**：把工具掉包成 `sleep(5)`，超时压到 `0.2` 秒；`wait_for` 抛 `TimeoutError`，被转成字符串包进 ToolMessage。
- **防什么翻车**：防账本卡成"有提问无回条"——LangGraph 里模型发了 `tool_calls`，下一条必须是 `ToolMessage`，否则该用户以后每次请求都报错。

### G6｜真实 thread_id 绑定（369–371 行）
- **干什么**：扒开 `REFUNDS` 的键，确认前缀是 `customer-A:` 不是 `default:`。
- **怎么运作**：G2 跑时 255 行用 `state['thread_id']` 拼了键；这里遍历检查前缀。
- **防什么翻车**：防隐藏深坑。`thread_id` 没进 `AgentState` 时，255 行退化成 `default:xxx`，所有用户凭证挤在一起，撞键且查不出是谁退的。

### G7｜马来文退款识别（373–389 行）
- **干什么**：马来西亚项目，BM 退款请求要能触发退款。
- **怎么运作**：两轮同 thread，第 1 轮查单，第 2 轮发 `Tolong pulangkan duit saya`，断言出现退款 ToolMessage。
- **防什么翻车**：防"只覆盖英文"的验收盲区——本地雇主面向多语用户，纯 `pulangkan duit` / `bayar balik` 若漏检就是真实事故。

---

## 5. 我亲手做的改造 + 挖出的两个真 bug

### 5.1 按要求改的三处

1. **SYSTEM_PROMPT 第 61 行**：从只写英文 `if the user says "refund"` 改成列出英/中/马三语说法。
2. **mock 词典第 184 行**：`(退款, refund, pulangkan, bayar balik, wang balik)`，替换原来硬写的两个词。
3. **新增 G7**（373–389 行）：真实模型路径下验证马来文退款。

### 5.2 改的过程中挖出两个真 bug（顺手修了）

- **`_mock_agent` 原第 177 行**：原来 `any(isinstance(m, ToolMessage) for m in state["messages"])` 扫整个历史。多轮时第一轮的工具回条会让第二轮永远跳过工具调用——**文档声称可离线验收，实际上从来没通过过**。改成只看最后一条消息（179 行）。
- **G4 固定键撞车**：原键 `customer-A:call-refund-5` 和 mock 自动生成的 id 撞了，G2 一旦成功退款，G4 就假失败。改成 `customer-A:call-refund-G4`（340 行）。

### 5.3 中文验收输出（295–392 行的文案）

6 条 PASS 文案和结尾汇总行改成中文，G1–G7 编号保留方便对照。**断言逻辑一个字没动**，英文工具回条（`timed out` / `Refund submitted` / `idempotent hit`）也没改——那是断言匹配的目标。

---

## 6. 验证输出（真实，用 uv）

```
cd "C:/Users/User/Desktop/111/New folder/fastapi-async-gateway"
LLM_API_KEY= uv run python langgraph_m1_state.py
```

```
PASS  G1 业务工具已替换掉天气工具
PASS  G2 同一 thread 继承订单号并完成退款
PASS  G3 跨 thread 隔离
PASS  G4 幂等键阻止重复退款
PASS  G5 工具超时返回 ToolMessage
PASS  G6 幂等键使用真实 thread_id
PASS  G7 马来文退款被正确识别

全部 7 条验收通过（mode=mock）。
```

G7 的关键日志：`tool=submit_refund_request args={'order_id': 'SO-12345', 'idempotency_key': 'customer-BM:call-refund-5'} -> Refund submitted: ...`

uv 环境：`uv 0.13.13`，`uv run python --version` → `Python 3.14.5`。`uv run` 自动同步 `pyproject.toml` 依赖。

### live 模式（用户本地实跑，2026-12-09 09:58）— 最大缺口已补

```
.venv/Scripts/python.exe langgraph_m1_state.py
→ 11 次 Groq chat/completions 全部 HTTP/1.1 200 OK
→ PASS G1 … G7
→ 全部 7 条验收通过（mode=live）
```

三条硬证据（真实模型，不是 mock）：

| 题 | 日志原文 | 为什么它是 live 的证据 |
|---|---|---|
| G2 | `customer-A:fc_0613b80c-b040-4abd-ae16-e155767909d4` | `fc_` 前缀是 Groq 真实 tool_call_id，mock 生成的是 `call-refund-N` |
| G7 | `customer-BM:fc_3ad72547-3ae1-4853-a464-1644e39485b5` | 马来文 `Tolong pulangkan duit saya` 让**真实模型**发出退款调用，不是词典命中 |
| G5 | `Tool 'check_order_status' timed out after 0.2s.` | 超时经 `ToolMessage` 回填，图未崩 |

结论：第 7 节缺口 1（live 未验证）**已关闭**。其余 6 条缺口仍在。

---

## 7. 已知缺口（主动交代，请逐条审）

| # | 缺口 | 现状 | 影响 |
|---|---|---|---|
| 1 | ~~live 未验证~~ **已关闭** | 用户本地实跑通过：`mode=live`，11 次 Groq 200，G7 用 `fc_` 真实 id 完成马来文退款 | 见第 6 节 live 证据块。审查方现在可以确认不是 mock |
| 2 | **G3 偏弱** | 只给 B 发一轮，断言 `last_order_id is None`（335 行）；文档要求 A/B 各交替 3 轮 | 证明不了交替场景下不串号 |
| 3 | **G5 加速版** | `TOOL_TIMEOUT=0.2` + `sleep(5)`（351/353 行）；文档写 `10` / `sleep(20)` | 功能等价但字面不符；生产默认 `TOOL_TIMEOUT=10`（49 行） |
| 4 | **无 Python docstring** | 两个业务函数（69/76 行）没有 docstring，模型看到的描述来自 `TOOLS` schema 98/113 行（224 行传原生 schema） | 若审查方按"docstring 决定选对率"判，需说明这个项目不走自动转换 |
| 5 | **G4 绕过图** | 手工固定键直接调函数两次，没走 `graph.ainvoke`，也不是真实 `tool_call_id` | 幂等逻辑本身测到了，但没测到图内这一层 |
| 6 | **订单号差异** | 用 `SO-12345`，文档举例 `SO-123` | 示例差异，不必改代码 |
| 7 | **MemorySaver 进程内** | 重启丢状态，多 worker 各自一份 | 启动必须 `--workers 1`，README 已注明 |

---

## 8. 面试三问（我准备的答法）

1. **"Why is `thread_id` in the state when it's already in the config?"**
   config 里的 `thread_id` 决定 checkpoint 取哪本本子，但节点函数只能读 `state`。255 行用 `state.get('thread_id','default')` 拼幂等键；不在 State 里就退化成 `default:xxx`，370 行断言就是防这个回归。依据：144/255/370 行。

2. **"Why `add_messages` instead of plain `list`?"**
   普通字段 node 返回什么就覆盖什么，`messages` 会被截成只剩最后一轮；`Annotated[list[BaseMessage], add_messages]` 是追加语义，多轮历史和 tool 回条才留得住。266 行的 `ToolMessage(tool_call_id=...)` 让模型把结果对回具体调用。

3. **"Your tool timed out — did FastAPI return 500?"**
   不会。`asyncio.wait_for(..., timeout=TOOL_TIMEOUT)` 默认 10 秒（49 行），`TimeoutError` 和普通异常都被转成字符串包进 `ToolMessage` 回填（258–266 行），图继续跑，模型被明确告知不要自动重试。测试里 0.2 秒只是加速，不是降低阈值——要主动说。

---

## 9. 诚实边界

- 已证明（mock + live 双模式，7/7 PASS）：7 条 Gate 逻辑、图的节点/边结构、`add_messages` 追加、幂等键构造、超时回填、多语言退款识别。
- live 硬证据：G2/G7 的幂等键是 Groq 真实 `fc_` tool_call_id，G7 证明真实模型理解马来文；11 次 HTTP 200。
- 仍未覆盖：第 7 节缺口 2–7（G3 交替轮数、G5 字面秒数、docstring、G4 绕过图、订单号示例、MemorySaver 单 worker）。
- 代码改动**已落盘并 push**：commit `c3dbea5`。本文件在 live 验证后补入了证据块与缺口 1 的关闭记录。
