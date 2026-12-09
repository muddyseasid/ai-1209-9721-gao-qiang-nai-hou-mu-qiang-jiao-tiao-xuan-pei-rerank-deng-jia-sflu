> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高强耐候幕墙胶条选配重排等价与微批梯度累积 (`gasket_fit_rank`)

面向建筑幕墙三元乙丙（EPDM）密封胶条截面选配场景的纯 Python 3.11 标准库排序权重训练与版本治理引擎。系统围绕幕墙抗风压等级、邵氏硬度（Shore A）、压缩永久变形率、槽口配合余量与耐臭氧/紫外老化余量四维特征，提供乱序微批等价归约、微批梯度累积、气象老化漂移门控及 SQLite WAL 检查点回滚能力。

## 目录结构

- `src/gasket_fit_rank/curtain_req_in/`：幕墙风压选配查询批次接入、时间窗边界校验与定长微批切分（含填充槽位标记）
- `src/gasket_fit_rank/shore_pad_filter/`：邵氏硬度与压缩变形指标归一化、缺失哨兵/非有限值隔离及填充槽位零掩码
- `src/gasket_fit_rank/profile_tree_red/`：跨截面分片与微批的规范键排序成对二叉树确定性归约
- `src/gasket_fit_rank/seal_weight_accum/`：列表级平稳归一化排序梯度累积、L2 范数裁剪与分版本学习率衰减
- `src/gasket_fit_rank/weather_drift_gate/`：耐候老化漂移隔离、高压/高硬度长尾样本保真与排序权重发布门控
- `src/gasket_fit_rank/gasket_ckpt_wal/`：SQLite WAL 选配规则版本账本、检查点快照、幂等提交与乐观锁回滚/撤回
- `src/gasket_fit_rank/seal_reconcile_log/`：批前后守恒对账摘要、流水线编排与可观测审计日志
- `src/gasket_fit_rank/gasket_bench_cli/`：五态等价对拍验证器（逐条/微批/整批/乱序/分片）、故障回放与线性 `tracemalloc` 基准
- `src/gasket_fit_rank/rule_rollout_gate/`：送检规则（邵氏硬度/紫外老化门槛）确定性合格判定与排序、乱序分片堆式合并对拍、双版本同批影子试跑（不进正式账本）、独立规则版本账本与系统自动换版门控
- `src/gasket_fit_rank/cli.py`：CLI 入口（`demo` / `bench` / `rule-bench` / `fault-replay` / `fuzz` / `serve`）
- `src/gasket_fit_rank/http_api.py`：基于 `ThreadingHTTPServer` 的 HTTP 服务与直接分发路由（含规则登记、影子试跑、换版门控与原子激活接口）

## 快速启动

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m gasket_fit_rank.cli demo

# 运行线性基准测试
PYTHONPATH=src python3 -m gasket_fit_rank.cli bench --items 1500 --batch-size 50

# 运行送检规则排序基准（整批 vs 乱序分片，校验严格等价与有界峰值内存）
PYTHONPATH=src python3 -m gasket_fit_rank.cli rule-bench --items 3000 --shards 4 --top-k 100

# 运行五态等价与异常故障回放（含规则换版门控与重放拒绝场景）
PYTHONPATH=src python3 -m gasket_fit_rank.cli fault-replay

# 启动 HTTP API（默认 0.0.0.0:8000，Docker Compose 映射宿主机 18410）
PYTHONPATH=src python3 -m gasket_fit_rank.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18410/healthz
```

## 送检规则换版治理（`rule_rollout_gate`）

邵氏硬度或紫外老化门槛一改，合格判定与推荐排序就会变化。系统不再依赖“先上线、被合格单误卡后再回滚”的被动流程，而是先影子试跑、再由门控决定换版时机：

1. **双版本同批试跑**：候选规则与当前生效规则对同一批送检样本（同一 `payload_digest`）各自独立排序，输出新增拒绝/新增放行清单与排序差异；试跑结果只写入独立的规则账本（`inspection_rule_versions`、`rule_trial_runs`），不触碰正式权重 WAL 账本。
2. **确定性排序与分片等价**：合格优先，随后按匹配度、紫外余量、硬度、样本 ID 的全显式 tie-breaker 排序，任意到达顺序结果一致；乱序分片经 k 路堆合并复现整批顺序，合格片段支持 `top_k` 截断以约束峰值内存，`rule-bench` 对拍两种执行路径的排序摘要。
3. **系统自动换版门控**：综合试跑批次数、样本量、合格率跌幅（采购延迟容忍）、新增拒绝比例、排序抖动以及“候选规则是否放行基线拒绝的不耐候样本”（耐候风险一票否决）给出 `promote` / `keep_baseline` 裁决。
4. **原子激活与重放拒绝**：激活在单事务内完成，失败时旧规则保持生效；成功后旧修订标记 `superseded`，旧版试跑/激活重放由版本状态门禁与乐观锁拒绝（HTTP 409）。

HTTP 接口：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/api/v1/inspection-rules/active` | 当前生效送检规则与修订号 |
| POST | `/api/v1/inspection-rules/candidates` | 登记候选规则（不激活） |
| POST | `/api/v1/inspection-rules/trials` | 同批数据双版本影子试跑 |
| GET | `/api/v1/inspection-rules/trials` | 查询试跑记录（独立账本） |
| POST | `/api/v1/inspection-rules/promotions/evaluate` | 门控评估换版时机 |
| POST | `/api/v1/inspection-rules/promotions/activate` | 原子换版；证据不足或重放返回 409 |
