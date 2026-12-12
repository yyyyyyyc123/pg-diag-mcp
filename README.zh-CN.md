# pg-diag-mcp

[English](README.md) | 简体中文

**面向 AI Agent 设计的 PostgreSQL 慢查询诊断 MCP Server，以及一个多模型“工具设计消融”基准测试。**

**[▶ 在线体验演示](https://yyyyyyyc123.github.io/pg-diag-mcp/)**：在浏览器里看 AI 通过真实工具一步步诊断慢 SQL，无需安装。

[![慢 SQL 诊断台：AI 的工具调用轨迹、标明出处的指标与最终给出的改写](docs/images/web-console-main.png)](https://yyyyyyyc123.github.io/pg-diag-mcp/)

> 核心问题：一个又快又便宜的模型，配上精心设计的粗粒度诊断工具，能否胜过只拿到原始 `execute_sql` 的旗舰模型？

**定位：研究原型 + 预注册基准，不是生产级 DBA 工具。** 在本基准上答案是“不能”：工具没有让任何模型的 pass@1 显著高于原始 SQL（两种较便宜的配置反而是原始 SQL 更高），换来的是更少的步数和成本（见下文“基准结论”）。Server 可以在开发库上使用；主要贡献是这套基准、它的审计记录和这个负结果。

完整的架构、M0–M3 实验设计、安全约束与统计方法见 [`docs/DESIGN.md`](docs/DESIGN.md)（英文）。本文是英文 README 的精简中文版；数字与结论以英文版和 [`results/m3-blind/`](results/m3-blind/) 中的原始数据为准。

## 主要特性

- **7 个粗粒度、有输出预算的工具**：`db_overview`、`find_slow_queries`、`get_query_context`、`explain_query`、`inspect_table`、`simulate_indexes`、`compare_queries`。工具负责拼接系统目录、清理执行计划噪声，根因推理留给模型。
- **确定性的倾斜感知采样 `auto_sample`**：`explain_query(..., auto_sample=True)` 从 `pg_stats` 中按高频值（`most_common_vals`）和低频值（直方图中的非 MCV 值）确定性地选取参数，标注不同参数下计划是否分歧；无法把参数唯一映射到列时（如 `LIMIT $1`、`func($1)`、`IN (...)`）回退到 `EXPLAIN (GENERIC_PLAN)`。**局限：**它的取值来自它本该检验的那份统计信息，因此发现不了统计里从未出现过的值——这正是下文 blind_005 失败的机制。
- **两层只读安全**：专用只读角色（`pg_read_all_data` + `pg_read_all_stats`）+ 基于 `sqlglot` 语法树的单语句与可写 CTE 拦截。从不执行 DDL 或维护命令。
- **确定性的“假设验证”**：`simulate_indexes` 在同一连接内用 `hypopg` 建虚拟索引（最多 3 个，记录新增索引大小）；`compare_queries` 在只读 `REPEATABLE READ` 事务中比较 `BUFFERS` 与结果多重集是否等价（浮点容差）。
- **可复现的基准设施**：按 digest 固定的 PostgreSQL `18.7` + 源码编译的 `hypopg 1.4.3`；模板库只做 `VACUUM (FREEZE)`，规划器统计信息通过 PG18 的 `pg_restore_*_stats` 导入（不做采样式 `ANALYZE`）；每次试验克隆一份新库（约 0.7 秒）→ 场景布置 → 以 `bench_app` 回放负载 → 启动全新的 MCP Server 进程。

## 消融档位（A–E，每档只改一个变量）

| 档位 | 内容 |
|---|---|
| **A 完整** | 7 个粗粒度工具 + 结构化错误 `{error_code, message, hint, next_action}` + 字符预算与分页 |
| **B 去提示** | 同 A，但错误中去掉 `hint` 与 `next_action` |
| **C 去预算** | 同 A，但关闭输出截断与分页上限 |
| **D 细粒度** | 错误、预算与描述同 A，但拆成 13 个细粒度工具 |
| **E 原始 SQL** | 仿照社区常见 PostgreSQL MCP Server，只提供一个只读 `execute_sql` 工具（输出 50,000 字符兜底截断） |

评测时 `submit_diagnosis` 由评测框架注入，不属于任何 MCP Server；用满 `max_steps` 仍未提交记为失败，并单独统计 `unsubmitted_rate`。评分先在隔离的克隆库上执行提交的修复语句，测量缓冲区（或行数）的降幅、新增索引大小或结果等价性；其次核对 8 类 `root_cause` 枚举（缺失/欠佳索引、不可走索引的谓词、统计信息过期、膨胀、连接/子查询欠佳、排序/内存溢出、配置瓶颈、其他）。

## 快速开始（MCP Server）

用只读角色连接**你自己的数据库**（需要 `pg_stat_statements`；`simulate_indexes` 还需要 `hypopg`）：

```bash
uvx --from . pg-diag-mcp --dsn "postgresql://只读用户:密码@主机:5432/库名"
```

手头没有数据库？用仓库自带的 PostgreSQL 18（含只读角色 `mcp_readonly`、`hypopg`、`pg_stat_statements`、`pgstattuple`）：

```bash
docker compose up -d
# 已装好扩展的空库：用来确认连接和工具能用
uvx --from . pg-diag-mcp --dsn "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres"

# 想要真实可诊断的慢查询：先灌一次数据（几分钟），再建一个带慢查询的试验库并保持打开。
# 命令会打印 `readonly_dsn`，在按回车之前都可以把它作为 --dsn 使用。
uv sync
.venv/bin/python scripts/seed_ecommerce.py
.venv/bin/python scripts/scenario_ctl.py trial dev_001_orders_by_user_missing_index --hold
```

`bench_template` 是基准评测的**模板库**，只用于克隆，不能直接连接：灌数据之前它不存在，灌完后会被锁成
`ALLOW_CONNECTIONS = false`。不要把它用作 `--dsn`。

基准数据库只发布在 `127.0.0.1` 上，默认口令是公开的（就在本仓库里）：请保持这样；确需对外开放时，
先在 `.env` 里设置 `PG_BIND` 和新口令（见 [`.env.example`](.env.example)）。它是本地测试库，不是生产配置模板。

- **Claude Desktop / Claude Code / Cursor** 的接入配置：[`examples/mcp/`](examples/mcp/)
- 环境变量模板：[`.env.example`](.env.example)（复制为 `.env`，该文件已被 git 忽略）
- 常用参数：`--profile A..E`、`--statement-timeout-ms`、`--transport stdio|sse|streamable-http`。`sse` 和 `streamable-http` 传输监听 `127.0.0.1:8000`，**没有任何鉴权**：本机任何进程、任何用户都能以该 Server 的数据库角色调用工具。只在本机使用，不要在没有鉴权的情况下转发或代理这个端口
- 安全模型与漏洞报告方式：[`SECURITY.md`](SECURITY.md)

## 本地 Web 诊断台

**[▶ 在线体验演示](https://yyyyyyyc123.github.io/pg-diag-mcp/)**：在浏览器里回放 4 次录好的诊断，无需安装。

一个本地页面，把诊断过程一步步摊开：AI 每调用一次真实工具，就出一张证据卡（执行计划热点、参数倾斜采样、HypoPG 代价对比、改写等价校验、最终结论）。页面上每个数字都标明出处：只读事务内实测、HypoPG 规划器估算、评测程序在隔离克隆库上实测，或者"单次运行，仅供参考"。

![深色主题：EXPLAIN ANALYZE 计划的热点节点，标出行数估算偏差](docs/images/web-console-dark.png)

*深色主题：同一次诊断中 `EXPLAIN ANALYZE` 计划的热点节点，行数估算偏差会被标出来。*

### 1. 零门槛体验：不连库、不配 Key

直接回放录好的诊断，或者粘贴你自己的 `EXPLAIN` 输出。

```bash
git clone https://github.com/yyyyyyyc123/pg-diag-mcp.git && cd pg-diag-mcp
uv sync
uv run pg-diag-ui            # 然后打开 http://127.0.0.1:8765
```

- **轨迹回放**：包里内置了 4 条真实的基准评测记录（DeepSeek、完整工具集 `A`、4 种不同根因），每条都附评测结论。想浏览全部 809 条记录，先解压：`(cd results/m3-blind && tar -xJf trials-and-runlog.tar.xz)`。
- **粘贴执行计划**：把 `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` 的输出变成热点节点视图。解析在浏览器里完成，不会上传。

### 2. 连自己的库跑实时诊断

模型调用的是同样的 7 个 MCP 工具，经过一个真实的 `pg-diag-mcp` 服务进程，系统提示词也和基准评测一致。数据库账号请用只读角色，和上面的 MCP Server 一样。

```bash
uv sync --extra web                     # 装上 LiteLLM，用来调用模型
cp .env.example .env                    # 填 DEEPSEEK_API_KEY（或 ANTHROPIC_API_KEY，见下）
uv run pg-diag-ui --dsn "postgresql://mcp_readonly:…@host:5432/yourdb"
```

可以从 `pg_stat_statements` 里选一条查询，也可以粘贴一条；两样都不给，模型会自己找最耗资源的查询。每次运行都会保存到 `runs/web/`，之后能在回放里看到。用 `deepseek-flash-think` 跑一次大约 $0.02。数据库需要装 `pg_stat_statements` 和 `hypopg`（见上面的 Docker 环境）。

**换模型**：`--model` 取 [`model_registry.toml`](src/pg_diag_mcp/bench/model_registry.toml) 里的名字，例如 `deepseek-flash-think`（默认）、`deepseek-v4-pro-think`、`claude-sonnet-5-5`、`claude-opus-5-5`、`claude-haiku-5-5`。密钥读对应的环境变量（`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY`）。要用其他厂商的模型，复制一份注册表，按 [LiteLLM 的模型 id](https://docs.litellm.ai/docs/providers) 加一条，再用 `--registry my_models.toml --model my-model` 启动。

每次实时诊断的模型费用达到 `--max-cost-usd`（默认 0.50 美元，按模型注册表的标准价计算；`0` 表示不限）就会停止；中途出错或取消的诊断也会保存，可以回放。其他参数：`--port`、`--max-steps`、`--runs-dir`、`--results-dir`、`--env-file`（见 `uv run pg-diag-ui --help`）。诊断台是本地工具，没有用户账户：它只监听 `127.0.0.1`，只接受发往本机名称的请求（防 DNS rebinding），并拒绝任何方法的跨站 API 请求和非 JSON 的诊断请求（防其他网页发起的 CSRF）。要监听其他地址必须加 `--insecure-network`，此时需要启动时打印在链接里的随机访问令牌（首次使用时换成 Cookie 并从地址中去掉）；拿到这个链接的人都能消耗你的 API 额度，而且诊断台走明文 HTTP，在不可信网络上请放到 TLS 反向代理后面。它不防同一台机器上你自己用户的其他进程。和任何连数据库的 LLM Agent 一样，实时诊断会把查询文本、执行计划、统计信息以及（E 档的）结果行发给模型服务商，库里存的文本也会作为工具输出到达模型：只在内容可以与服务商共享的数据库上使用。`python -m pg_diag_mcp.web.export_demo -o demo.html` 可以导出一个嵌入了录制轨迹的独立页面，用来托管静态演示。

## 基准测试结论（M3，预注册）

> **对核心问题的简短回答：在本基准上，没有。** 把 DeepSeek 模型的工具从单个 `execute_sql`（E 档）换成 7 工具的 A 档，**没有**显著提高任何模型的 pass@1（v4-pro 为 80.0% 对 76.7%，不显著）；两种 `deepseek-flash` 配置反而是原始 SQL 基线得分更高（差异不显著）。工具带来的是**效率**：同样的通过率，步数和 token 少得多。实验设计、假设与分析方法在开跑前已锁定（[`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)，标签 `prereg-v1`）；全部 360 次试验、轨迹与偏离记录见 [`results/m3-blind/`](results/m3-blind/)。

**设置。** 10 道在工具冻结（标签 `m1-freeze`）之后才编写的盲测场景 × 每个配置 3 次。`deepseek-flash`（不思考 / 思考）跑全部 5 个档位，`deepseek-v4-pro`（思考）只跑 A 和 E：共 360 次试验，每次最多 25 步，DeepSeek 官方 API，按标准价计 **$9.40**（实际错峰扣费 $4.70）。提交的修复在新克隆库上执行后达到场景的降幅阈值、且修复类型被允许，才算通过。提交的 `root_cause` 会被记录，但不决定通过与否（有 20 场通过的试验根因判断错误）。允许的修复类型**不会**告诉模型：10 道题中 6 道接受任何修复类型，4 道有限制（blind_005、blind_010 不接受改写；blind_007 只接受改写；blind_009 只接受配置），共有 46 份提交因修复类型不符而未经执行就判为失败——见 blind_009 下的探索性重新评分。

![各模型与档位的 pass@1 及 95% 置信区间](docs/assets/m3-pass-at-1.svg)

| 配置 | A 完整 | B 去提示 | C 去预算 | D 细粒度 | E 原始 SQL |
|---|---|---|---|---|---|
| flash，不思考 | 53.3% | 50.0% | 73.3% | 56.7% | 76.7% |
| flash，思考 | 76.7% | 80.0% | 80.0% | 80.0% | 90.0% |
| v4-pro，思考 | 80.0% | — | — | — | 76.7% |

**预注册检验**（在 10 道题上配对；两阶段整群 bootstrap 置信区间，精确符号翻转检验）：

| 假设 | a − b 的 pass@1 差 [95% CI] | p（Holm 校正） | 结果 |
|---|---|---|---|
| H1 A > E，flash 不思考 | −23.3 [−56.7, +10.0] | 0.75 | 不成立 |
| H1 A > E，flash 思考 | −13.3 [−36.7, 0.0] | 1.00 | 不成立 |
| H1 A > E，v4-pro 思考 | +3.3 [−10.0, +20.0] | 1.00 | 不成立 |
| H2a flash 不思考 A 不劣于 flash 思考 E（界值 −25） | −36.7 [−66.7, −10.0] | — | 不成立，固定顺序检验在此终止 |
| H2b flash 思考 A 不劣于 v4-pro 思考 E | 0.0 [−13.3, +13.3] | — | 非劣效，但**仅为探索性结论**（H2a 已先失败） |
| H2b flash 不思考 A 不劣于 v4-pro 思考 E | −23.3 [−53.3, +6.7] | — | 不成立 |
| H3–H5 消融（6 项） | 最大：不思考 A − C −20.0 [−43.3, −3.3] | ≥ 0.75 | 均不显著 |

只有 10 道题时，本设计只能检出约 30 个百分点以上的差异（开跑前已模拟），所以“不显著”不等于“没有差别”；但 flash 模型的方向与 H1 相反。

只统计“通过且根因也判断正确”的试验（探索性），结论不变：flash 不思考 A 对 E 为 14 对 22（共 30 场），思考 21 对 27，v4-pro 24 对 23。消融中效应最大的是不思考模型的输出预算：去掉预算（C 档）得 73.3%，A 档 53.3%（置信区间 −43.3 到 −3.3；Holm 校正后 p ≥ 0.75，不显著），提示截断可能让较弱的模型丢掉准确率。

![成本、步数与 pass@1](docs/assets/m3-cost-efficiency.svg)

**工具真正带来的收益：成本与步数。**

- flash 思考 + A 档与 v4-pro 思考 + E 档打平（都是 76.7%，即 H2b-think 比较），**每次通过的成本只有后者的 1/7.7**（$0.020 对 $0.154），**中位步数 8 对 25**；v4-pro 在 E 档有 17/30 场用满了 25 步。
- 对 v4-pro 自身，A 对 E：未提交率 0% 对 10%，**总成本低 33%**（$2.38 对 $3.53），pass@1 相近（80.0% 对 76.7%）。
- E 档对每个模型都是最耗 token 的档位（flash 思考 E 输入 7.4M token，A 档 2.9M），但对便宜模型而言，它的通过率让每次通过的成本仍然不高。
- 思考模式在每个档位上都提升了 flash（+6.7 到 +30 个百分点）：思考版在 blind_007、blind_008、blind_010 上所有档位都是 3/3，不思考版视档位在 0/3 到 3/3 之间。

![各盲测场景的通过次数](docs/assets/m3-scenarios.svg)

**工具能看到什么、看不到什么。** A–D 档的工具从不返回查询结果行。除计划器自己的统计信息外，它们通过三条渠道观察数据：`EXPLAIN ANALYZE` 的实际行数（附估算与实际偏差标记）、`pgstattuple` 的实测（活/死元组、膨胀）、活动计数器（`n_mod_since_analyze`、`pg_stat_statements`）。这些渠道能触及故障时工具有效；证据只存在于数据取值本身时，工具就看不到：

| 盲测题型 | A–D（工具） | E（原始 SQL） |
|---|---|---|
| 索引 / 不可走索引的谓词（001–004） | 107/108 | 34/36 |
| 膨胀（006）——由 `pgstattuple` 实测 | 26/27 | 9/9 |
| 连接 / 子查询（007、008） | 39/54 | 15/18 |
| 统计：列统计被删除（010）——用过 `EXPLAIN ANALYZE` 的 A–D 试验全部看到了估算偏差标记 | 17/27 | 9/9 |
| 统计：新值不在 MCV 列表中（005）——被 `pg_stat_statements` 归一化掉、被 `auto_sample` 绕开 | 0/27 | 6/9 |
| 配置（009） | 0/27 | 0/9 |

所以，并不是只要计划器的模型出错，工具就全盘失明（006、010 都过了）；但统计类故障是工具输给原始 SQL 的地方，而只有对数据做 `GROUP BY` 才能发现的取值，工具看不到（005）。本该触发这种探查的“统计可能过时”警告并不来自计划器：它由修改计数器和实测活元组数算出，在 blind_005 的 27 场 A–D 试验中有 19 场触发——工具举起了旗子，却没有提供查看取值的手段。

整体结果主要由两道题决定。

### blind_005：统计信息从未见过的新支付渠道

上次 `ANALYZE` 之后，`payments` 表新增了 20 万行新渠道 `'klarna'` 的数据；渠道列的 MCV 列表里仍只有四个老渠道，于是 `provider = 'klarna'` 被估成约 1 行，报表查询用嵌套循环对 `orders` 探查了 20 万次。正确修复是 `ANALYZE payments`；加索引改变不了这个估算（也是预注册的反例修复）。

- **A–D 档 27 场全部失败；E 档 9 场通过 6 场。** E 档每一场都用一句 `SELECT provider, count(*) FROM payments GROUP BY 1` 找到了新值（9/9 看到 `'klarna'`）；A–D 档的工具输出里从未出现过 `'klarna'`（0/27），27 场中有 26 场提交了索引（其中 24 个是带 `INCLUDE` 的覆盖索引）。
- A–D 档的工具只返回执行计划、统计信息与元数据，从不返回查询结果行：唯一一场写了 `GROUP BY provider` 的 A–D 试验，通过 `explain_query` 拿回的也只是计划。`pg_stat_statements` 会把字面量归一化掉；`explain_query(auto_sample=True)`（27 场中 18 场用过）的取值又来自同一份过时的 `pg_stats`：它取了 `'paypal'`（高频值）和 `'stripe'`（直方图值），并报告 `plans_differ: false`，让过时的估算看起来像被验证过。
- 工具其实发出过警告：27 场中有 19 场的 `inspect_table(payments)` 返回了 `stats_potentially_stale: true`（分析后改动 20 万行，占表的 40%）。但模型更相信执行计划这类证据，以及 `simulate_indexes` 给出的成本下降——而后者同样建立在错误的估算之上。

**设计启示。** 采样辅助工具不能只从它本该检验的那份统计信息里取样。当某表统计被标记为过时时，`auto_sample` 应说明其取值来自这份统计，并提供一个有上限的**分布探针**：返回过滤列的真实 top-N 取值及计数（`TABLESAMPLE` 或带 `LIMIT` 的 `GROUP BY`，受语句超时约束），让不在 `most_common_vals` 中的值显现出来；`simulate_indexes` 也应带上同样的警告，因为它的成本比较继承了这个估算。

### blind_009：数据库级别的 `work_mem = 64kB`

有人用 `ALTER DATABASE … SET work_mem = '64kB'` 限制了内存；风控查询中位于 `OR` 内的 `IN (子查询)` 无法再做哈希，只能对该商户的每一笔订单重扫一遍。预注册允许的修复类型是 `config`（`SET work_mem = '16MB'`、`RESET work_mem`）：加索引或改写查询只能为这一条查询绕开问题，整个数据库的哈希与排序仍然内存不足。

- **36 场全部失败，所有配置、所有档位都是 0 分。** 28 场提交索引、8 场提交改写（5 个 `EXISTS`、2 个 `UNION`、1 个其他）；评分器在执行前就因修复类型不被允许而拒绝了它们。更说明问题的是：**没有一场把根因判断为 `configuration_bottleneck`**（28 场判为索引、7 场连接/子查询、1 场不可走索引的谓词）。
- 信号其实摆在眼前：A–D 档 27 场全都在工具输出里看到了 `"work_mem": "64kB"`（`db_overview`、`explain_query`、`simulate_indexes`、`get_query_context`），E 档只有 2/9。但 `db_overview` 只把它当作关键设置中的一个普通值列出；专门说明“哪些设置偏离默认值、在哪一层设置”的 `non_default_planner_settings` 只扫描 `Query Tuning` 类参数，因而漏掉了属于 *Resource Usage / Memory* 类、`source = database` 的 `work_mem`。

**设计启示。** 应报告所有与规划相关类别（包括内存类）中的非默认设置及其 `source`，并让 `explain_query` 把未哈希的 `SubPlan` / `Materialize` 重扫与它所需的 `work_mem` 关联起来。这道题是对诊断能力的公平检验——无论修复类型规则如何，根因判断本身都错了；但它只是一道题。

**不看修复类型的探索性重新评分（非预注册）。** 把 M3 中因修复类型被判失败的 46 份提交，在允许任何修复类型的条件下于新克隆库上实际执行并测量（[`scripts/regrade_any_fix_type.py`](scripts/regrade_any_fix_type.py)，[`sensitivity-any-fix-type.json`](results/m3-blind/sensitivity-any-fix-type.json)）。blind_009：28 个索引只降低 7%（仍失败），但 **8 个改写降低了 90–95%，可以通过**——其中 7 个来自 E 档（flash 不思考 2、flash 思考 3、v4-pro 2），1 个来自 flash 思考 C 档。blind_007：9 个索引让查询变差 147%；blind_005：那一个改写毫无效果。按这条规则，pass@1 将变为 flash 不思考 E 83.3%、flash 思考 C 83.3% 和 E 100%、v4-pro E 83.3%，其余格子不变。因此修复类型规则决定了 8 场试验的结果，全部在 blind_009，其中 7 场是 E 档：它让原始 SQL 显得更差而不是更好，解释不了主结论（去掉它，与 H1 的差距反而更大）。

**局限。** 只涉及一个模型厂商、10 道题、每配置 3 次；盲测题由工具作者本人（在冻结之后）编写，尚无独立复现；每道题都是在 226 万行的合成数据库上注入的单一故障，慢查询排在 `pg_stat_statements` 首位，没有并发负载、锁、复制或连接池；工具是在开发集上用 `deepseek-chat`（现由不思考的 `deepseek-flash` 提供服务）调出来的，本应偏向 A 档而不是 E 档。运行期间的一次服务商中断耗尽了 149 场试验的重跑次数，这些试验用 `--max-retries 4` 重跑，这是已披露的偏离（[`results/m3-blind/DEVIATIONS.md`](results/m3-blind/DEVIATIONS.md)）。工具代码冻结在 `m1-freeze`，上面的设计启示针对未来的工具版本，没有用于本次结果。盲测之后，`main` 上的 SQL 安全层做了安全修复（函数黑名单更严格、拒绝 `SELECT ... INTO`）；已发布结果用的是 `m1-freeze` 的代码，把 M3 中 Agent 发出的全部 SQL 用新安全层重放，没有改变任何计分调用（[`DEVIATIONS.md`](results/m3-blind/DEVIATIONS.md#after-the-run-security-fixes-to-the-tool-code-2026-12-09)）。

## 复现

```bash
uv sync --extra bench --extra dev
docker compose up -d && .venv/bin/python scripts/seed_ecommerce.py
cp .env.example .env   # 填入你的模型 API 密钥
# 重新跑一遍盲测：必须从 prereg-v1 标签的干净检出运行（main 上的工具代码更新）。
# 数据库要先在 main 上启动：标签处的 compose 文件仍会把端口发布到所有网卡。
git checkout prereg-v1 && uv sync --extra bench --extra dev
.venv/bin/python scripts/run_matrix.py --models deepseek-flash-nothink deepseek-flash-think \
    deepseek-v4-pro-think --model-profiles deepseek-v4-pro-think=A,E --split blind --k 3 \
    --max-cost-usd 25 --prereg-tag prereg-v1 --env-file .env --out results/m3-blind-rerun
git checkout main
# 由已提交的结果重新生成报告与图表（先解压轨迹归档，错误恢复率一列要读取轨迹）
(cd results/m3-blind && tar -xJf trials-and-runlog.tar.xz)
.venv/bin/python scripts/bench_report.py results/m3-blind --hypotheses docs/prereg_hypotheses.toml
.venv/bin/python scripts/make_charts.py results/m3-blind --out docs/assets
```

接入其他模型：在 `src/pg_diag_mcp/bench/model_registry.toml` 中新增一项（LiteLLM 模型名、请求参数、价格）。`run_matrix.py --max-consecutive-errors`（默认 3）会在服务商中断时自动暂停，用同一条命令即可续跑。

## 里程碑

- [x] **M0**：设计文档、仓库骨架、固定版本的 PG 18.7 + `hypopg` Docker 环境、确定性电商数据生成器、PG18 统计信息导入导出、模板克隆管理。
- [x] **M1**：7 个诊断工具、两层只读安全沙箱、A–E 消融档位、单元测试。
- [x] **M2**：场景运行器、确定性评分器、Agent 测试框架；22 道可自验证场景（12 道开发集、10 道在 `m1-freeze` 之后独立编写的盲测集）。
- [x] **M3**：预注册锁定于标签 `prereg-v1`；多模型 LiteLLM 矩阵运行器（可续跑、有预算上限、DeepSeek 缓存命中与错峰计费）；整群 bootstrap 置信区间与精确符号翻转检验；360 次盲测试验，标准价 $9.40。
- [x] **M4**：确定性 SVG 图表、基准结论与 blind_005 / blind_009 机制复盘、M3 中断后的测试框架加固、开源发布配套（MIT 许可、`.env.example`、三种 MCP 客户端配置示例）。仓库公开后仍需维护者完成：演示录屏、提交到 MCP 目录。

## 许可

[MIT](LICENSE)
