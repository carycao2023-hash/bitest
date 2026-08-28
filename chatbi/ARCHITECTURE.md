# ChatBI MVP 架构说明（会话压缩上下文）

> 本文件是后续开发会话的入口上下文：先读本文件，再动代码。
> 设计依据：`../智能问数系统详细设计方案.md` v2.0（冻结基线）；
> 任务分解：`../P0试点实施任务分解.md`。

## 技术栈与务实决策

- Python 3.13 + 标准库 + PyYAML + pytest；查询引擎 SQLite（`mode=ro` 只读 URI）。
- SQLite → StarRocks/DuckDB 的切换点是 `chatbi/engine.py` + 编译器方言层（方案 §8.2）。
- 语义层定义为单文件 `semantic/sales_domain.yaml`（编辑台 UI 未实现，P0 任务 T0.7）。
- LLM 链路未接入：NLU 为确定性规则实现，`raw_confidence` 为启发式分；
  接入 LLM 后仅替换 raw_confidence 来源，校准与三段门控不变。

## 模块地图

| 模块 | 职责 | 对应方案章节 |
|---|---|---|
| `chatbi/metamodel.py` | 元模型 + YAML 加载 + 敏感度上确界传播 + 加载期校验 | §3.1/§3.2、第二轮 #7 |
| `chatbi/timeparser.py` | 确定性时间解析器（LLM 只抽相对表达式） | 第二轮 #4 |
| `chatbi/dsl.py` | Query DSL + 闸门 1（Schema，枚举限死资产） | §4.1/§4.2 |
| `chatbi/permissions.py` | 资产权限/RLS 参数化绑定/快照/值域收窄 | §6、第二轮 #2/#23、第三轮 #21 |
| `chatbi/compiler.py` | 闸门 2-4 + DSL→SQL（复合 CTE、yoy 双期、fan-out 检测） | §4.2/§4.3、第二轮 #3/#4 |
| `chatbi/engine.py` | 只读执行（SQLite `mode=ro`，数据库层面兜底） | §4.3 |
| `chatbi/duckdb_engine.py` | DuckDB 引擎（同接口，日期列映射 DATE）→ 多引擎差分 | §8.2、T1.5 |
| `chatbi/nlu.py` | 规则快筛 + 槽位抽取 + 澄清候选（确定性） | §2.2 级联第 1 级 |
| `chatbi/calibration.py` | 可靠性图分桶 + PAV 单调化 + 漂移监控 | 第二轮 #5 |
| `chatbi/dialogue.py` | 对话状态：槽位继承/下钻承接/版本钉住/理解回显 | §2.3、第二轮 #11 |
| `chatbi/skills.py` | Skill 契约：指标查询/趋势(3σ)/下钻(TopN+其他) + 不支持意图引导 | §5、§6.3 |
| `chatbi/orchestrator.py` | 编排层：快照→NLU→校准→三段门控→闸门→执行→解读校验→溯源（含 trace 埋点） | §2、§4.4、§9 |
| `chatbi/observability.py` | Tracer（环形缓冲+JSONL）+ SLO 统计（分位时延/成功率/门控分布） | §9、T9.1/T9.2 |
| `chatbi/llm.py` | LLM NLU：OpenAI 兼容 function calling + 资产校验 + 失败回退规则（`Orchestrator(nlu=...)` 注入） | §2.2 级联第 2 级 |
| `chatbi/audit.py` | 审计日志：权限决策链路只追加 JSONL | §9/安全 |
| `chatbi/feedback.py` | 反馈闭环：👍/👎 标签 + 校准样本导出（`pairs_for_calibration`） | 第二轮 #5 闭环 |
| `chatbi/domain_editor.py` | 语义层编辑核心：upsert 校验/列探测/版本升级/备份后落盘 | T0.7 |
| `chatbi/ratelimit.py` | 令牌桶限流（web 入口） | §4.2 外围保护 |
| `web/server.py` + `web/index.html` | Web 问答界面：溯源卡片、三身份切换、反馈按钮、规则/LLM 开关（默认规则） | T8.1/T8.2 |
| `web/admin.html` | 语义层管理台：指标自助维护（校验+热更新），维度只读 | T0.7 |
| `data/gen_synthetic.py` | 合成销售数据集（种子 20260825，6 万单 + 促销明细） | — |
| `eval/` | 评测集 + 扩样（326 例）+ `run_eval.py` 校准拟合（`--nlu llm` 灰度）+ `multi_engine_diff.py` | §8、T7.1–T7.3、T1.5 |
| `tests/` | 98 项测试：时间解析/权限/编译器/编排/可观测/审计/限流/反馈/编辑台/LLM 契约与切换/多引擎差分 | §4.5 思想 |

## 关键约定（改代码前必读）

1. **闸门顺序**：schema → semantic → permission → cost，错误统一 `GateError(gate, code, msg)`；
   需要用户澄清的抛 `ClarificationNeeded`（值确认场景，编排层转澄清卡片）。
2. **权限语义**：一切策略解析失败 = `PermissionDenied`（fail-closed）；快照 TTL 60s，
   按查询取快照，禁止会话级缓存；RLS 谓词只出占位符 + 绑定参数，属性值过类型白名单。
3. **值域收窄**：越权值一律回"在您的权限范围内无匹配值"，禁止模糊提示泄露存在性；
   可见值域内的拼写错误才允许模糊匹配（返回 `CONFIRM:<候选>`）。
4. **口径保护**：`non_additive` 指标禁止参与计算模板二次汇总；复合指标走
   "分子分母先汇总再相除"的 CTE；Join 必须声明关系类型，N:M 路径上的维度拒绝编译。
5. **时间语义**：解析器输出绝对区间 + assumption 文案；fiscal 历法显式抛错不静默。
6. 测试期望值一律用独立 SQL 现算（防止"改答案过门禁"，第二轮 #26 精神）。
7. **门控用校准分**：三段门控（≥0.85 直通 / 0.6~0.85 标注理解 / <0.6 澄清）消费
   `CalibrationService.calibrate(raw)`，禁止直接使用自报原始分；规则/模型变更后必须
   重跑 `eval/run_eval.py` 重新拟合 `eval/calibration.json`。
8. **解读来源集**：解读文本中的数字只可取自结果集 ∪ 算法输出（移动平均/占比等
   findings），编排层后置校验失败则抑制解读（§4.4）。

## 运行

```
cd chatbi
python data/gen_synthetic.py     # 生成 data/sales.db（已生成可跳过）
python -m pytest tests -q        # 60 passed
python demo.py                   # 第一阶段：8 个 DSL 直给场景（含越权拒绝）
python demo2.py                  # 第二阶段：自然语言多轮对话（承接/澄清/拒绝）
python eval/gen_cases.py         # 评测扩样（可选，已生成 326 例）
python eval/run_eval.py          # 348 用例评测 + 校准拟合（输出 calibration.json）
python web/server.py             # Web 界面 http://127.0.0.1:8000（问答 /admin 管理台）
```

接入真实 LLM（已灰度验证：DashScope qwen3.7-max，原始评测集 22/22 通过）：
配置写在 `chatbi/.env`（已就位，列入 .gitignore，勿提交）：
```
CHATBI_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CHATBI_LLM_API_KEY=sk-...
CHATBI_LLM_MODEL=qwen3.7-max
```
优先级：构造参数 > 系统环境变量 > `.env`。在构建 `Orchestrator` 时传入
`nlu=LLMNlu(domain)` 即启用；未配置或任何调用失败自动回退规则 NLU（fail-safe），
失败原因记录在 `LLMNlu.last_error`。**默认（含 web 服务）仍用规则 NLU 兜底。**

## 已实现 / 未实现

已完成：
- WP0 语义层定义（YAML 形态，含 RLS 策略与资产 ACL）
- WP1 编译器 + 四道闸门 + fan-out 检测 + golden 测试（T1.1–T1.4、T1.6；T1.5 完成 3/4：
  golden 结果集、值域/注入用例、属性测试雏形；多引擎差分与 fuzz 待补）
- WP2 时间解析器（自然历；fiscal 显式未实现）
- WP3 权限引擎核心（T3.2/T3.4/T3.5/T3.6 的引擎部分；审计日志、IAM 对接未做）
- WP6 执行保护雏形（只读账号、成本闸门基础规则；限流未做）
- 编排层：规则快筛 NLU + 校准（可靠性图+PAV）+ 三段门控 + DialogueState
  （槽位继承/"那X呢"替换/下钻承接/版本钉住）（T2.1–T2.5 的 MVP 形态）
- Skills：MetricQuery / Trend（前置窗口移动平均 + 残差 3σ）/ DrillDown（TopN20+其他）；
  不支持意图（归因/对比/预测/开放问答/越界请求）诚实引导
- 评测：意图 10 + 槽位 7 + 红队 5 用例，`run_eval.py` 出报告并拟合校准（22/22 通过）
- Web 前端：纯标准库 HTTP 服务 + 对话界面（表格/溯源卡片/三身份切换/新会话）（T8.1/T8.2）
- 可观测：trace 事件（阶段耗时）+ JSONL 落盘 + SLO 面板（p50/p95/成功率/澄清率/拒绝率）
  （T9.1/T9.2；漂移指标由 `CalibrationService.drift` 提供，看板聚合待接入）
- LLM 接入：`LLMNlu` function calling 契约 + 资产校验 + 失败回退；真实灰度已通过
  （DashScope qwen3.7-max：A/B 与规则结果一致、原始评测集 22/22、红队载荷不绕过闸门）
- 安全外围：审计日志（权限决策链路）、令牌桶限流（429）
- 评测扩样：326 例确定性生成用例并入，校准拟合 343 样本（348/348 通过）
- 多引擎差分（T1.5）：DuckDB 引擎 + 7 场景差分（聚合/分组/月度粒度/同比/复合/RLS/fan-out
  一致拒绝）全部一致；SQL 未改一行，验证编译器方言中立性（方案 §8.2 切换点成立）
- 反馈闭环：问答页 👍/👎 → `data/feedback.jsonl`（含 trace_id 与双置信度），
  `pairs_for_calibration()` 直接产出线上校准样本；`GET /api/feedback` 出汇总
- 语义层管理台（T0.7）：`/admin` 自助维护指标（显示名/口径表达式/同义词/敏感度/状态），
  保存走完整 `load_domain` 校验 + 表达式列探测，失败不落盘；通过则备份原文件、
  版本号升级、编排链路热更新；维度/RLS/ACL 只读防误操作（`CHATBI_ADMIN_TOKEN` 可选保护）
- Web NLU 开关：问答页顶部切换 规则/LLM（默认规则）；`/api/nlu` 探测可用性，
  未配置自动禁用；请求级 `nlu` 参数，LLM 失败自动回退规则并在响应 `nlu_note` 说明

未实现（下一阶段，按顺序）：
1. **线上重标定**：反馈样本攒够（建议 200+）后用 `pairs_for_calibration()` 重拟合
   校准并对比漂移，决定 LLM 是否放量。
2. **fuzz 测试**（T1.5 余项）：随机 DSL 属性测试扩量。
3. **生产化**：审计改不可篡改存储、IAM 对接、多租户、缓存与异步取数（任务分解第 7 节）。

## 已知偏差（相对设计文档）

- 微服务拆分未做：单包多模块，进程内调用（MVP 决策，接口按服务边界划分）。
- 缓存/异步取数/多租户/编辑台未实现（P1+ 范围，见任务分解第 7 节）。
- `value_mapping` 放在 province 维度（设计示例在 region 维度，语义上省份值更正确）。
