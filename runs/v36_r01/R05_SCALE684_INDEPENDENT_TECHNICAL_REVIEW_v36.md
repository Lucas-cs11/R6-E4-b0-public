# R-05 独立技术复核记录 — 五族 684 正式生产

- 日期：2026-12-11
- 机制：`INDEPENDENT_TECHNICAL_REVIEW_PLUS_OWNER_WRITTEN_CONFIRMATION`（v11 简化书面授权 + v33 指定审核角色 + v36 角色确认）
- 范围：五族规模实验 684 主调用正式生产工作流（`implementations/scale/scale_production.py`、`scripts/run_scale_684_hosted.py`、`.github/workflows/scale-684-production.yml`）
- 结论：**LIMITED_SCOPE_ACCEPTED**（见限制项）

## 一、身份与冻结资产

| 项 | 值 | 核验 |
|---|---|---|
| 配置名册 `configs_180.csv` | sha256 `c77d8e40…5e908` | 与 v36 逐模型语义核验同一文件 |
| 调用名册 `calls_684.csv` | sha256 `f828df5e…b27ac` | 684 行 = 180 配置 × 方法集，`selection_basis=ALL_684_PREREGISTERED_MAIN_CALLS` |
| 逻辑模型原件 | `runs/scale_logic_47663701393` sha256 `5b1f1e03…6017a` | 108 模型，与语义核验字节一致 |
| 概率模型原件 | `runs/scale_probability_47663824221` sha256 `7e98d836…5e624` | 72 模型，与语义核验字节一致 |
| 方法集 | L1/L2：S1E1/S1E0/S0E1/S0E0 + INDEPENDENT_LOGIC_COMPARATOR；P1/P2/P3：SUBJECT_PROBABILITY + INDEPENDENT_PROBABILITY_COMPARATOR | 与 `design.json` call_decomposition 一致（432+108+72+72=684） |

## 二、真实入口（不重写求解器）

| 方法 | 入口 | 说明 |
|---|---|---|
| 四消融 | `implementations.logic.engine.verify`（engine=tcscg） | 预算按族规模参数 k 线性放大（`max_states=400k` 等） |
| 逻辑独立比较器 | `scripts.audit_scale_logic_inputs.audit` | 解析支持区间 + expected_v_L |
| 概率主体 | `implementations.probability.subject_entry.solve_subject`（Q1 连续观测） | A2 线请求格式；设计观测（奇偶/切点/64 箱）由独立比较器另行求值 |
| 概率独立比较器 | `scripts.check_probability_scale_assets.p1/p2/p3` | 精确 conditional/joint mass + Pe_exact/Γ_exact |

## 三、实测抽检（本地烟雾，非正式计数）

| task_id | 结果 | 墙钟 |
|---|---|---|
| L1-1-A-1 S1E1 | 判 1，与 expected_v_L=1 一致 | 0.07s |
| L1-1-A-1 独立比较器 | expected_v_L=1 | 0.00s |
| L1-6-A-1 S1E1 | **PERP / INCOMPLETE**（k=8 真实规模结果） | 69.1s |
| L2-1-D-1 S0E0 | 判 0 | 0.00s |
| P1-1-A-1 主体 | 判 0，Pe=1/2（Q1 连续） | 0.04s |
| P1-1-A-1 独立 | Pe_exact=1/6（设计奇偶箱） | 0.00s |
| P2-1-A-1 主体 | 判 0，Pe=8/25 | 0.01s |
| P2-2-A-1 主体 | **UNRESOLVED**（k=3 并发竞争超精确片段，frontier 非空） | 0.05s |
| P3-1-A-1 独立 | Pe_exact=15/64（64 箱） | 0.00s |

两套观测图如实并存：主体 Q1 连续身份映射 vs 独立设计观测（奇偶/切点/64 箱）。Pe 不可直接横比，已在 result 中标注 `observation_map`。

## 四、预算与安全帽

- 单调用安全帽：墙钟/CPU 各 90s（`SCALE684_CALL_WALL/CPU` 可调）；超帽记 ERROR，不杀批次。
- 逻辑预算随 k 线性：`max_states=400k, max_paths=1800k, max_pairs=400k, max_depth=40k`。
- 概率预算：`max_nodes=8000k, max_depth=40k, max_splits=1000k`。
- 工作流 `timeout-minutes: 180` 为分片安全帽；整批共享截止由派发方登记。
- `github.run_attempt == 1` 禁自动重试；仓库白名单 `R6-E4-experiments` / `R6-E4-b0-public`。

## 五、限制项（如实）

1. **P2 k≥3 主体**：连续引擎对多路并发均匀竞争落在 exact fragment 外，mass 留在 frontier → 记 UNRESOLVED/⊥，不伪判。独立比较器仍给出精确箱质量。
2. **L1/L2 大档**：k=8 在 90s 帽下可能 PERP/BUDGET_EXHAUSTED——这是规模结果，不是失败；不得换小档或补造判决。
3. **观测图差异**：SUBJECT_PROBABILITY 用 Q1 连续；INDEPENDENT_PROBABILITY_COMPARATOR 用设计观测。Pe/Γ 跨图不可比，只做同图内核验。
4. **本记录不冒充外部自然人签名**：按 v36 简化机制，本记录为真实独立技术复核意见，授权效力来自负责人书面确认（v36 合同），不伪造第三方签名。
5. **58,320 敏感性层 / 经典基线 18 / CL01–08** 不在本生产范围。

## 六、验收条件（生产后）

- 684/684 调用 RETURNED 或 ERROR（有记录），无静默缺失。
- 四消融与独立比较器在双方均 DECIDED 的 ID 上判决一致（不一致须单独列出）。
- PERP/UNRESOLVED 按族×档统计，不填成时间上限。
- 工件含 receipt.json + 每 call 目录（call.json / result.json）。

## 七、结论

在上述限制项内，生产入口真实、名册冻结、预算明确、失败闭合。**接受进入正式生产派发**；生产结果按第六节验收，不通过则只针对实际差异重开，不重开本复核总判。
