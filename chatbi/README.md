# ChatBI MVP

基于《智能问数系统详细设计方案》v2.0 的 Python-first 最小实现：
语义层 → 四道确定性闸门 → DSL 编译 SQL → 只读执行；
自然语言编排（NLU→校准→三段门控→Skills→解读校验→溯源卡片），
权限与口径保护全程生效，含审计日志、限流与可观测。

```
python data/gen_synthetic.py     # 生成合成销售数据（6 万单，已生成可跳过）
python -m pytest tests -q        # 98 项测试（duckdb 缺失时差分用例自动跳过）
python demo.py                   # DSL 直给演示（含越权拒绝场景）
python demo2.py                  # 自然语言多轮对话演示（承接/澄清/拒绝）
python eval/gen_cases.py         # 评测扩样（326 例，已生成可跳过）
python eval/run_eval.py          # 348 用例评测 + 校准拟合（--nlu llm 灰度模式）
python eval/multi_engine_diff.py # SQLite vs DuckDB 差分（需 pip install duckdb）
python web/server.py             # Web 界面 http://127.0.0.1:8000（/admin 语义层管理台）
```

接入真实 LLM（已灰度验证 qwen3.7-max）：密钥配置在 `chatbi/.env`
（优先级：构造参数 > 系统环境变量 > .env），构建 `Orchestrator` 时传入
`nlu=LLMNlu(domain)`（失败自动回退规则，原因见 `LLMNlu.last_error`）。
默认（含 web 服务）保持规则 NLU 兜底。`.env` 已列入 .gitignore，勿提交。

架构与后续路线见 `ARCHITECTURE.md`。
