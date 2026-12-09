# 接口与数据契约规范（`gasket_fit_rank`）

## 1. 核心数据模型

### 1.1 幕墙胶条选配候选 (`GasketCandidate`)
- `query_id: str` — 幕墙分区与风压选配查询标识
- `profile_id: str` — 三元乙丙胶条截面型号编码
- `event_ts_ms: int` — 选配采样时间戳（毫秒）
- `shore_hardness: float` — 邵氏硬度（Shore A，有效范围 `[20.0, 95.0]`）
- `compression_set_pct: float` — 压缩永久变形率（% 有效范围 `[0.0, 90.0]`）
- `wind_load_kpa: float` — 设计抗风压载荷（kPa，有效范围 `[0.0, 15.0]`）
- `uv_aging_margin: float` — 耐臭氧/紫外老化余量评分（有效范围 `[0.0, 100.0]`）
- `fit_relevance: float` — 历史选配匹配度标签（`>= 0.0`）
- `is_padding: bool` — 微批定长补齐槽位标志（填充槽位权重掩码为 `0.0`）

### 1.2 策略版本与检查点 (`GasketPolicyRecord` / `CheckpointRecord`)
- `version_id: str` — 规则版本标识（如 `v1.0.0`）
- `revision: int` — 单调递增乐观锁修订号
- `weights: tuple[float, float, float, float]` — 4 维排序权重
- `frozen: bool` — 策略回滚或撤回触发的冻结标记

### 1.3 送检规则与换版治理（`rule_rollout_gate`）
- `InspectionRuleSpec` — 合格门槛：`shore_hardness_min/max`（邵氏硬度闭区间）与 `uv_aging_margin_min`（紫外老化余量下界）；构造时校验有限、非负且下界不大于上界。
- `InspectionSample` / `RankedSample` — 送检样本与携带合格判定、拒绝原因、名次的排序记录。
- 合格排序键（全显式 tie-breaker）：合格优先 → `fit_relevance` 降序 → 紫外余量降序 → 硬度升序 → `sample_id` 升序，保证任意到达顺序与分片方式结果唯一。
- `RuleComparison` — 同 `payload_digest` 下两版规则的新增拒绝、新增放行、双方拒绝集、Top 序差异与排序摘要比对。
- `RuleVersionRecord` 生命周期：`candidate → active → superseded`，失败候选置 `rejected`；试跑仅接受 `candidate` 修订，激活仅接受 `candidate` 且校验活跃指针乐观锁。
- `PromotionGateConfig` / `PromotionDecision` — 换版门控参数与系统裁决；门控在试跑批次数、样本量、合格率跌幅、新增拒绝比例、排序抖动及“放行基线拒绝样本”一票否决之间做确定性权衡。

## 2. 数值与窗口不变性要求

1. **时间窗边界**：仅接纳满足 `window_start_ms - late_grace_ms <= event_ts_ms <= window_end_ms` 的样本；未来时间窗与超期迟到样本按类别剔除并记录拒绝明细。
2. **哨兵与零方差保护**：`NaN`、`Inf` 及常见传感缺失哨兵（`-9999.0`、`-999.0`、`-1e9`）在归一化前被隔离；常量特征通道使用最小尺度下界 `min_scale_floor` 避免除零。
3. **五态数值等价**：对于同一有效选配查询集，逐条（`batch_size=1`）、微批（`batch_size=k`）、整批（`batch_size=N`）、查询/候选随机乱序以及多物理分片归并后的最终权重与平均损失必须严格一致。
4. **平移稳健性**：特征矩统计与得分指数归一化均采用锚点/峰值平移，确保大基线偏移或极端得分不出现有效位丢失与上溢。

## 3. HTTP API 规范

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活与 SQLite WAL 连通探针 |
| `GET` | `/routes` | 列出全部已注册 API 路由 |
| `GET` | `/api/v1/gasket/state` | 查询当前活跃规则版本、权重向量、步数与冻结检查点统计 |
| `POST` | `/api/v1/gasket/batches` | 提交幕墙胶条选配批次，执行清洗、树归约、累积、门控与幂等落库 |
| `POST` | `/api/v1/gasket/policies/rollback` | 回滚选配规则至指定历史版本并冻结受影响批次与检查点（支持乐观锁 `expected_revision`） |
| `GET` | `/api/v1/gasket/audit` | 查询对账审计日志、版本切换与迟到撤回记录 |
| `GET` | `/api/v1/inspection-rules/active` | 查询当前生效送检规则门槛与修订号 |
| `POST` | `/api/v1/inspection-rules/candidates` | 登记候选送检规则修订（保持 `candidate` 不激活） |
| `POST` | `/api/v1/inspection-rules/trials` | 同批送检数据双版本影子试跑，返回合格差异与排序对比（不写正式账本） |
| `GET` | `/api/v1/inspection-rules/trials` | 查询影子试跑记录（支持 `rule_id` / `batch_id` 过滤） |
| `POST` | `/api/v1/inspection-rules/promotions/evaluate` | 系统门控评估换版时机，返回 `promote` / `keep_baseline` 与量化原因 |
| `POST` | `/api/v1/inspection-rules/promotions/activate` | 原子激活通过门控的候选；证据不足、状态失效或重放返回 HTTP 409 |

## 4. CLI 规范

- `python3 -m gasket_fit_rank.cli demo`：运行端到端示范批次并打印结构化 JSON 诊断摘要。
- `python3 -m gasket_fit_rank.cli bench --items 1500 --batch-size 50`：运行线性耗时、P95 延迟与 `tracemalloc` 峰值内存基准。
- `python3 -m gasket_fit_rank.cli rule-bench --items 3000 --shards 4 --top-k 100`：送检规则整批排序与乱序分片堆合并的严格等价对拍、吞吐与有界峰值内存基准。
- `python3 -m gasket_fit_rank.cli fault-replay`（别名 `fuzz`）：运行五态等价对拍及异常场景故障回放（含规则换版门控与旧版重放拒绝）。
- `python3 -m gasket_fit_rank.cli serve --host 0.0.0.0 --port 8000`：启动 HTTP API 服务。
