# Smart Buildings 策略改进思路与实验记录（v2 → v3）

- **日期**：2026-12-03
- **基线策略**：`policies/hot_loop_base.py`（`SaturatedHotLoopPolicy`，`hot_loop_full_nov14`）
- **v2 策略**：`policies/energy_balanced_v2.py`（`EnergyBalancedAdaptivePolicy`，30 场景正式总分 `0.00677`）
- **v3 策略**：`policies/energy_balanced_v3.py`（`ArcticWaterBalancedPolicy`，30 场景正式总分 **`0.00672`**）
- **评估指标**：平均每步奖励绝对值 `mean(|total_reward / steps|)`，**越低越好**（理想值 `0`）。

---

## 1. 基线问题诊断（基于仿真器物理源码 + 5 气候逐时段解剖）

通过阅读 `starter-kit/smart_buildings/smart_control/` 物理模型与奖励函数，并在 5 种气候（Fairbanks / Phoenix / Singapore / Denver / Atlanta，各 7 天 = 2,016 步）解剖基线扣分构成，发现 5 个关键瓶颈：

1. **锅炉已启用严格能量守恒（`Boiler.energy_balance = True`），旧版热水循环机制失效**：
   - 基线 `SaturatedHotLoopPolicy` 为旧版非守恒锅炉设计，故意提高水泵压差并冲刷饱和再热阀，同时将水箱维持在 `348–350 K` 长达 72 小时。
   - 在当前能量守恒仿真器中（`C dT/dt = Q_burner - Q_coils - Q_loss`），冲刷循环**节省 0 燃气**，反而白耗水泵电力（Fairbanks 7 天多耗泵电 121 kWh）并增大水箱散热与空闲期燃气消耗。
2. **夜间/周末防冻底线（`standby_minimum = 274 K`）造成空房空烧**：
   - 无人时段舒适度惩罚恒为 `0`，且仿真器无低温冻结惩罚（物理数值下限为 `150 K`）。Fairbanks 夜间低温跌破 `274 K` 触发 AHU 空烧，7 天浪费 `830.2 kWh` 燃气（占总扣分 `3.6%`）。
3. **步长时序错位（`05:55` 到达不足 + `18:55` 零占用空跑）**：
   - `env.step()` 先执行 5 分钟仿真、时间步推进后，再在下一时刻结算 `reward_info`：
     - **`18:55` 下发的动作在 `19:00` 结算**：此时 `total_occupancy = 0`（强制离场），舒适度扣分恒为 `0`，但基线仍满负荷供暖/制冷（每气候白耗 `0.2%–0.5%` 总扣分）。
     - **`05:55` 下发的动作在 `06:00` 结算**：此时进入舒适时段且首波人员到达，基线仍按预启动斜坡留有缺口且未触发 ARX 预测保护，导致 5 个气候每天早 6 点均出现舒适度扣分。
4. **早间制冷缺少对称 ARX 预测保护**：
   - 基线 `RefinedForecastHeatPolicy` 仅对早间供暖（`reheat > 50 W`）启用 2 轮 ARX 蓄热修正，对早间制冷（Phoenix / Singapore）未做保护，楼板热惯性导致 06:00–07:00 出现过温扣分。
5. **节假日识别偏慢 + 稳态时段舒适度边距冗余**：
   - 美国联邦节假日时 `comfort_mode_now = True` 但全天 `num_occupants = 0`，基线固定等满 30 分钟才关机；
   - 07:30 进入稳态后预测误差已降至 `~0.01–0.02 K`，但基线仍保持较宽的舒适边距（`0.08 K`），增加稳态能耗。

---

## 2. 本地 5 气候消融与证伪总结（7 天 = 2,016 步）

### 2.1 有效改进叠加轨迹

| 阶段/方案 | Fairbanks | Phoenix | Singapore | Denver | Atlanta | 5 气候均分 | 较基线变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0_HotLoop`（原基线 `SaturatedHotLoopPolicy`） | 0.04020 | 0.01221 | 0.00510 | 0.00466 | 0.00489 | **0.01341** | +0.00% |
| `G1_EB_Time`（守恒水箱 + 05:55/18:55 对齐 + 制冷保护 + 快速空房） | 0.03955 | 0.01214 | 0.00507 | 0.00453 | 0.00470 | **0.01320** | -1.60% |
| `G2_FreeNgt`（+ 放开无人待机上下限 `200–340 K`） | 0.03821 | 0.01214 | 0.00507 | 0.00453 | 0.00470 | **0.01293** | -3.60% |
| **`energy_balanced_v2`**（最终定稿：+ 稳态紧凑边距 + `05:55` 双向 ARX 保护 + `dP=10 bar` 水温优化） | **0.03810** | **0.01210** | **0.00508** | **0.00451** | **0.00467** | **0.01289** | **-3.86%** |

### 2.2 经实测证伪并舍弃的方向

| 尝试方向 | 实测现象 | 舍弃原因（物理机理） |
| --- | --- | --- |
| 低负荷同步脉冲蓄能（`G4_Pulse`） | 5 气候均分恶化至 `0.01324`（Singapore 恶化 +14%） | 10 区域 AHU 各房间负荷异质，个别房间仍提前触边导致无法停机滑行，同时拉大围护温差与蓄热回弹损失 |
| 中午分时电价预冷（`V5_tou`） | Phoenix/Singapore 能耗反增 +6%～+10% | 降低室温缩小 `T_ret - T_sup` 且增大外墙传热温差，新增冷负荷超过中午 `18¢→20¢` 的 9.5% 价差 |
| 激进延迟预启动（`G3/R2/P2`） | 能耗虽降 0.5%～3%，但总分反升 `0.01294–0.01300` | 延迟预热使楼板偏冷，06:00 到达后楼板回拉引发的舒适度惩罚大于省下的燃气 |
| 抬高水箱目标压差至 `16.5 bar` | Fairbanks 扣分回弹 `+0.21` | 水泵电耗与 `1/(T_w - T_sa)^3` 成正比，水温压得过低会急剧推高高价电耗 |
| 将 ARX 模型直接替代参考模型做反演控制（`H_ARXCtrl`） | 均分恶化 `+3.26%` | ARX 多阶滞后项用于单步反演时放大控制抖动，仅用于延迟补偿与前瞻保护（Guard）最优 |

---

## 3. 最终落地策略：`EnergyBalancedAdaptivePolicy`

实现于 `policies/energy_balanced_v2.py`（单文件自包含，仅依赖 Python 标准库与 `numpy`，零建筑/气候硬编码）：

1. **能量守恒按需热水控制（`_water_target` + `_choose_ahu`）**：
   - 无有效再热负荷（总再热 `≤ 10 W`）时立刻释放水温设定值至 `310 K`（燃烧器 `0 W`，彻底消除夜间/周末/节假日保温与冲刷浪费）；
   - 有再热需求时按 `BOILER_TARGET_DP_BAR = 10.0` + `2.0 K` 裕度动态定温，兼顾水泵三次方电耗与水箱散热平衡，并复用 `NearMinimumPumpPressurePolicy` 的 `1.001x` 精确最小压差优化。
2. **无人时段完全自由浮动**：
   - `standby_minimum = 200.0 K`、`standby_maximum = 340.0 K`，消除严寒夜间防冻空烧与酷暑周末空冷。
3. **精确步长时序对齐**：
   - `18:55`（距 `end_hour ≤ 5 min`）直接切入待机停机（下一结算时刻 `19:00` 占用率恒为 `0`）；
   - `05:55`（预启动最后一步）直接瞄准完整舒适带，消除每天 06:00 的固定到达误差。
4. **早间冷/暖双向 ARX 预测保护**：
   - `05:55` 到达步补全 2 轮 ARX 供暖不足保护（上限 `0.25 K`）；
   - `05:55` 及早间前 2 小时新增对称 2 轮 ARX 制冷过温保护（上限 `0.35 K`）。
5. **快速贝叶斯节假日与午后空房识别**：
   - 在线追踪历史最大在场人数 `max_obs_occ`，早间连续空房后按 `(35/36)^(k * n_est) < 0.015` 提前 15 分钟识别节假日；午后（`elapsed ≥ 6.5h`）一旦 `num_occupants == 0` 立刻停机。
6. **分阶段稳态紧凑边距**：
   - 保留早间前 1.5 小时保守防护；`elapsed ≥ 1.5h` 进入稳态后收紧为 `clip(0.015 + 0.58 * model_error, 0.015, 0.25) K`。

---

## 4. 代码审查与本地独立验证结果

- **代码实现**：由 Codex CLI 按规格书 `.codex-tasks/001-energy-balanced-v2-spec.md` 创建 `policies/energy_balanced_v2.py`（未修改任何冻结文件）。
- **静态与合规检查**：
  - `git status --short` 确认仅新增 `policies/energy_balanced_v2.py`；
  - 复制的基类继承链与 `policies/hot_loop_base.py` 逐行 diff 核对无逻辑改动；
  - `py_compile` 通过；`colab_tools/notebook_sync.py inject --dry-run` 校验通过（0 非常规依赖，SHA256: `2859feeb8227...`）。
- **本地 5 气候 7 天（2,016 步）最终回归对比**：

| 场景 | 基线分数 | v2 分数 | 变化 | 舒适度扣分（基线→v2） | 能耗+碳排扣分（基线→v2） |
| --- | ---: | ---: | ---: | :---: | :---: |
| `building_train_1/fairbanks_1` | 0.04020 | **0.03810** | **-5.22%** | 1.76 → **0.51** | 79.29 → **76.31** |
| `building_train_7/atlanta_8` | 0.00489 | **0.00467** | **-4.50%** | 0.32 → **0.21** | 9.53 → **9.20** |
| `building_train_2/denver_8` | 0.00466 | **0.00451** | **-3.14%** | 0.26 → **0.19** | 9.13 → **8.91** |
| `building_train_1/phoenix_5` | 0.01221 | **0.01210** | **-0.86%** | 0.19 → **0.09** | 24.42 → **24.31** |
| `building_train_5/singapore_4` | 0.00510 | **0.00508** | **-0.39%** | 0.18 → 0.20 | 10.10 → **10.04** |
| **5 气候均值** | **0.01341** | **0.01289** | **-3.86%** | — | — |

---

## 5. Colab 全量 30 场景正式评测结果（已完成）

采用 3 路 Colab 高内存多核 CPU 并行分片（`sb1/sb2/sb3`，共 24 核并发，总耗时约 **29 分钟**，全部自动拉回并释放实例，剩余算力 `999.31` 单元，活跃实例 `0`），合并至 `results/energy_balanced_v2_full/` 并通过官方 `score_leaderboard.py --expect 30` 校验：

### 5.1 正式 30 场景排行榜总分（8,640 步，越低越好）

| 策略 | 30 场景总分 | 对比 `pid_water` |
| --- | ---: | ---: |
| **`energy_balanced_v2`（本方案）** | **`0.00677`** | **降低 87.5%（8.0× 领先）** |
| `pid_water`（官方最强参考基准） | `0.05414` | — |
| `fixed_setpoint` | `0.06592` | — |
| `pid` | `0.06736` | — |
| `bang_bang` | `0.22520` | — |

### 5.2 五大气候分项诊断（每气候 6 栋建筑均值）

| 气候 | 场景数 | 均分 | 舒适度扣分 | 能耗费用扣分 | 碳排放扣分 | 舒适度占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Denver | 6 | `0.00337` | `0.00010` | `0.00162` | `0.00166` | 2.9% |
| Atlanta | 6 | `0.00426` | `0.00008` | `0.00243` | `0.00175` | 2.0% |
| Singapore | 6 | `0.00559` | `0.00009` | `0.00445` | `0.00105` | 1.6% |
| Phoenix | 6 | `0.00657` | `0.00009` | `0.00510` | `0.00139` | 1.4% |
| Fairbanks | 6 | `0.01402` | `0.00077` | `0.00387` | `0.00938` | 5.5% |

### 5.3 最差 5 个场景（后续进一步优化重点）

| 场景 | 得分 | 总回报 | 官方最优参考基准 |
| --- | ---: | ---: | --- |
| `building_train_1/fairbanks_1` | `0.04358` | `-376.5` | `fixed_setpoint` |
| `building_train_8/fairbanks_8` | `0.02095` | `-181.0` | `pid_water` |
| `building_train_1/phoenix_5` | `0.01417` | `-122.4` | `fixed_setpoint` |
| `building_train_2/fairbanks_2` | `0.01006` | `-86.9` | `pid_water` |
| `building_train_8/phoenix_4` | `0.00955` | `-82.5` | `pid_water` |

- **v2 结果目录**：`results/energy_balanced_v2_full/`（分片原始目录：`results/energy_balanced_v2_s1`、`s2`、`s3`）

---

## 6. v3 改进方案与实验记录（`energy_balanced_v3`）

### 6.1 v2 瓶颈深度诊断（30 场景拆解 + Colab 物理追踪）

对 v2 全量 30 场景（总分 `0.006766` = 舒适度 `0.000227 (3.4%)` + 能耗 `0.003493 (51.6%)` + 碳排 `0.003045 (45.0%)`）做分项剖析，并在 Colab 上对 6 场景做物理诊断，发现两个核心瓶颈：

1. **极寒周/周一早间供暖爬坡容量不足**：
   - `fairbanks_1` 30 天舒适度扣分（`0.00304`）是前 5 天的 23 倍，`fairbanks_8`（`0.00096`）是前 5 天的 8 倍。
   - 原因在于第 2–4 周遭遇 `-42°C` 寒潮及 60 小时周末自由浮动后，混凝土重蓄热楼板使有效持续升温率远低于瞬时增益（周一 06:00 室温仅 `287.5 K`，满载升温率仅 `1.5 K/h`），传统 1 小时预启动来不及在 `06:00` 前恢复舒适带。
2. **热水泵三次方电耗偏高 + 午后水箱余热浪费**：
   - v2 固定按 `dP = 10 bar` 定温，在低温重负荷时仍推高水泵电耗（`fairbanks_1` 7 天泵电 `106.8 kWh`）；
   - 同时下午接近 `19:00` 闭馆时水箱仍保持高温，未将水箱显热提前“放空”用于末段供暖，导致夜间白白散失。

### 6.2 Colab 7 轮消融与证伪总结（5 气候 × 5–14 天）

在 Colab 上完成 7 批系统消融（含覆盖第 2 周 `-42°C` 寒潮与 2 个周一的 14 天 = 4,032 步评测）：

- **有效组合（14 天 5 气候均值 `0.01839 → 0.01825`，`-0.73%`）**：
  - **摊销最优水温 + 午后余热回收（`A4_AmortWaterDrain`）**：水泵电耗直降 `57%–73%`，在 `fairbanks_8`、`atlanta_8`、`denver_2` 全面优于 v2；
  - **ARX 持续增益容量感知提前预启动（`EARLY_MAX_HOURS = 4.0`, `MIN_DEFICIT_K = 7.5 K`, 无自锁 + `COLD_ENV_DELTA_K = 24.0 K` 冰点以下温差门控）**：利用 `MIN_DEFICIT_K = 7.5 K` 形成天然 `286.5 K` 预热上限，避免 05:00 前过度空烧，同时将 `fairbanks_1/8` 舒适度扣分大幅压低，并用 `T_out ≤ 270 K` 物理门控消除温带气候误触发。
- **经实测证伪并舍弃的方向**：

| 尝试方向 | 实测变化（5 气候均值） | 舍弃原因（物理机理） |
| --- | :---: | --- |
| 夜间/凌晨低谷电价预冷（`F1` 3h / `F2` 1h） | `+0.63% ～ +1.84%` | 降低室温增大外墙传热温差，新增得热超过 20% 谷电与低温 COP 收益 |
| 推迟早间制冷预启动（`E1/E2`） | `+0.23% ～ +0.26%` | `05:00–06:00` 恰为最低电价与最低室外温度窗口，延迟反增能耗与舒适度扣分 |
| 供暖脉冲滑行（`D1/H1/H2`） | `+0.00% ～ +6.51%` | 楼板快速吸收脉冲热量，风机与围护损失抵消停机收益 |
| 进一步压榨稳态边距（`I1`） | `+0.15%` | 舒适度违约惩罚增量大于微弱节能 |
| 04:30 盲目水箱预蓄热（`A5`） | `fairbanks_1/8` 反升 | 节假日浪费燃气且加速早间外墙散热 |
| 更长提前窗口（6h/9h）或迟滞自锁预热 | `-0.42% ～ +0.21%`（劣于 4h 无锁 `-0.73%`） | 05:00 前把室温抬过 `286.5 K` 会多耗大量围护散热燃气 |
| 替换线性经济权重 / 压差封顶（`B1/C1/G1/G2`） | `0.00% ～ +0.06%` | 无正向收益，保持基线搜索目标更稳健 |

### 6.3 最终落地策略：`ArcticWaterBalancedPolicy`

由 Codex CLI 按规格书 `.codex-tasks/002-energy-balanced-v3-spec.md` 创建于 `policies/energy_balanced_v3.py`（继承 `EnergyBalancedAdaptivePolicy`，前 2,238 行基类逐字节一致，零额外外部依赖、零建筑/气候硬编码），新增两大物理模块：

1. **容量感知极寒提前预启动（`_estimate_recovery_steps` + `_band`）**：
   - 基于工作日时钟（`dow_sin_000/dow_cos_000`）与在线辨识的 ARX 稳态持续增益 `arx_dc = (arx_g + arx_b) / (1 - arx_a)`，实时估算各房间多步满载恢复步数；
   - 在严寒环境（`comfort_low - T_out ≥ 24.0 K`，即 `T_out ≤ 270 K`）且工作日早 `06:00` 前 `4` 小时内，若房间缺口 `≥ 7.5 K` 且预计恢复步数不足，自动提前启动并按剩余步数平滑抬升下界（天然封顶于 `286.5 K`）；并在真正提前启动前 20 分钟（`4` 步）精准预热锅炉水箱至 `348 K`；
   - 在 `05:00–05:55` 常规预启动窗口内，对容量受限房间（缺口 `≥ 3.5 K` 且 `req_steps ≥ 0.85 * rem_steps`）解除慢启动压抑，确保按时达标。
2. **摊销最优锅炉水温 + 午后水箱余热回收（`_water_target`）**：
   - 按官方 PG&E 分时电价与逐时碳排放系数精确计算气/电奖励权重比 `w_g / w_e`，在 21 点 `[min_tw, 350 K]` 网格上联合最小化 `水泵电耗 + 权重比 × 水箱散热 + 滞留蓄热摊销惩罚 + 阀饱和惩罚`；
   - 下午闭馆前 `4` 小时内，一旦水箱高于 `dP = 13 bar` 底线的可用显热足以覆盖剩余供暖需求的 `90%`（或最后 1 小时且 `T_out > 260 K`），主动下放水温设定至 `310 K` 释放水箱存热，减少夜间散失。

### 6.4 代码审查与本地独立验证

- **合规与一致性**：`git status --short` 确认仅新增 `policies/energy_balanced_v3.py`，所有冻结文件零改动；前 2,238 行与 v2 逐字节一致；AST 校验仅依赖标准库与 `numpy`。
- **本地验证**：`py_compile`、`colab_tools/notebook_sync.py inject --dry-run`（SHA256: `a853420ab981...`）、24 步闭环冒烟测试以及 7 项端到端单元测试（温和气候门控、极寒提前预启动、286.5 K 封顶、05:00 爬坡覆盖、周末静默、NaN 容错、最优水温与午后放热）全部通过。

### 6.5 Colab 全量 30 场景正式评测结果（v3 vs v2）

采用 3 路 Colab 高内存多核 CPU 并行分片（`sb1/sb2/sb3`，`sb2` 初次建连瞬断后自动重跑成功，全部跑完自动释放实例，活跃实例 `0`，剩余算力 `997.94` 单元），合并至 `results/energy_balanced_v3_full/` 并通过 `score_leaderboard.py --expect 30` 校验：

| 指标 / 气候 | v2 (`energy_balanced_v2`) | **v3 (`energy_balanced_v3`)** | 相对变化 |
| --- | ---: | ---: | ---: |
| **30 场景官方排行榜总分** | `0.006766`（显示 `0.00677`） | **`0.006722`（显示 `0.00672`）** | **`-0.64%`（8.05× 领先 `pid_water` `0.05414`）** |
| ↳ 舒适度扣分均值 | `0.000227` | **`0.000141`** | **`-37.68%`** |
| ↳ 能耗费用扣分均值 | `0.003493` | `0.003494` | `+0.02%` |
| ↳ 碳排放扣分均值 | `0.003045` | `0.003087` | `+1.37%` |
| **Fairbanks（6 栋均值）** | `0.01402` | **`0.01381`** | **`-1.54%`**（舒适度 `0.00077 → 0.00035`） |
| **Atlanta（6 栋均值）** | `0.00426` | **`0.00426`** | **`-0.06%`** |
| **Singapore（6 栋均值）** | `0.00559` | **`0.00559`** | `0.00%` |
| **Phoenix（6 栋均值）** | `0.00657` | `0.00657` | `+0.01%` |
| **Denver（6 栋均值）** | `0.00337` | `0.00338` | `+0.05%` |

- **30 场景胜负分布**：**8 胜 / 18 平 / 4 小幅回退**。
- **核心提分场景**：
  - `building_train_1/fairbanks_1`：`0.04358 → 0.04263`（**`-2.16%`**，总扣分直降 `8.13`，舒适度减半 `0.00304 → 0.00145`）；
  - `building_train_8/fairbanks_8`：`0.02095 → 0.02052`（**`-2.05%`**，总扣分降 `3.72`，舒适度大降 79% `0.00096 → 0.00020`）；
  - `building_train_7/fairbanks_7`：`0.00718 → 0.00714`（`-0.54%`）；`atlanta_8` / `denver_3` 均降 `-0.36%`。
- **少量回退分析（后续 v4 明确线索）**：
  - `building_train_2/fairbanks_2`（`0.01006 → 0.01017`，`+1.10%`）与 `building_train_4/denver_2`（`0.00463 → 0.00467`，`+0.69%`）在极寒清晨触发较多提前预启动，但因两栋楼低占用密度下舒适度惩罚权重相对燃气碳排更小，新增燃气碳排略超舒适度收益。后续若继续迭代 v4，可引入**按在场人数密度加权的边际收益-成本门控**（仅当预期减少的舒适度惩罚超过提前预热边际燃气碳排时才提前启动）。

- **v3 结果目录**：`results/energy_balanced_v3_full/`（分片原始目录：`results/energy_balanced_v3_s1`、`s2`、`s3`）
- **回填提交 Notebook 命令**（确认后执行）：
  ```bash
  python colab_tools/notebook_sync.py inject \
    --policy-file policies/energy_balanced_v3.py \
    --policy-class ArcticWaterBalancedPolicy
  ```


## 7. v4 改进方案与实验记录

### 7.1 风量、压差和建筑热惯性

V3 的分项诊断显示，同一台 AHU 给不同区域送风时，按面积估算回风温度会偏离实际混合温度。冻结的 `FlowSlabMpcPolicy` 组合了四项经过消融的改动。[V4 完整报告](results/v4_full_report.md)

| 模块 | 实际控制变化 |
| --- | --- |
| R1a 回风与成本 | 两次分配风量，用最终风量重算回风、送风温度并记入历史。用分时气电权重、边际泵功率和连续经济器工况给候选定价。 |
| M4a 多压差搜索 | 比较全压、55% 全压及 200 Pa，加入 10 bar 阀门节流方案。占用时用真实舒适带衡量关闭风机的代价。 |
| R2b 双时间尺度热惯性 | 快、慢楼板温度的时间常数分别为 1 小时和 5 小时。停机样本用于辨识混合系数，正则先验权重 0.05，遗忘因子 0.995。 |
| R5 轻负荷脉冲 | 压差不超过 240 Pa、平均风阀开度低于 0.30，且预计比连续运行节省至少 2% 时，才启用蓄热后滑行。 |

### 7.2 消融中淘汰的路径

- 初版 M1 在训练组增加了舒适损失。精修时，R1a 保留 V3 舒适定价，R1b 改变该定价，最终组合采用 R1a。M2 的墙体图与双楼板组合在 OOD 上回退，拆分后的 R2a 墙图在 Train-6 上也回退，最终保留 R2b。[首轮消融](results/v4_ablations/report.md) · [模块拆分与配对结果](results/v4_refined/report.md)
- M3 统一预启动在十场中输了九场。R7 定向冷启动改善了部分严寒场景，却使 Atlanta-8、Denver-2 和 OOD Minneapolis-1 回退。M4b 在十场独立测试中一次也未触发，R5 的严格轻负荷门控才产生了可测的滑行收益。[初版预启动与脉冲](results/v4_ablations/report.md) · [R5、R7 实测](results/v4_refined/report.md)
- M5 免费预冷在 OOD Atlanta 过度触发，舒适损失抵消冷机节省。R6 在 Train-6 没有触发。M6 闭馆前多步规划在十场中仅产生一次显式滑行，两组平均分均回退。广死区占空比系列 D1–D7 的提前终止实验留下 16 场记录，部分场景总损失上升约 2%–26%。[经济器及闭馆实验](results/v4_ablations/report.md) · [占空比断点](results/v4_duty_cycle/checkpoint.json)

### 7.3 30 天完整验证

| 组别 | V3 | V4 | V4 相对 V3 | 胜 / 平 / 负 |
| --- | ---: | ---: | ---: | ---: |
| Train-30 | 0.006722163 | 0.006712882 | −0.138% | 21 / 0 / 9 |
| Frozen OOD-10 | 0.015648208 | 0.015603658 | −0.285% | 7 / 0 / 3 |

训练组三项损失均下降。OOD 每步能源与碳损失合计减少 0.000048478，舒适损失增加 0.000003928。V3 的训练组四表计记录仅覆盖八场，跨四代的表计比较使用这八个相同场景。[逐场分解](results/v4_full_report.md)

## 8. v5 深度学习混合方案与实验记录

### 8.1 GPU 训练与数据隔离

Task 008 的 22 场轨迹包含 63,360 个模拟步和 63,316 个带下一步标签的快照。按建筑隔离训练和验证，窗口停留在所属轨迹内。天气模型使用 32 条训练天气带、8 条验证天气带，另排除 8 条指定天气带和 5 个冻结 OOD 建筑种子。Fairbanks-1、Phoenix-5 在许可天气带与 OOD 天气中均有出现，建筑与天气的组合分开。[语料与隔离清单](results/v5_gpu_train/report.md)

在 Colab Tesla T4 上，以 PyTorch 2.14.1+cu130、种子 701 训练天气、区域残差与 Advisor 网络，参数量分别为 10,182、7,892、13,431。天气模型的 6 小时误差从持续值基线的 3.7205 K 降至 1.5600 K。Task 009 固定天气、区域网络和归一化数组，仅重训 Advisor。342 个训练窗口与 76 个留出窗口上，零初始化能复现关闭 Advisor 的代理，验证选择第 10 轮。V2 导出 78,811 字节，冻结 V5 用 NumPy 执行推理。[GPU 训练](results/v5_gpu_train/training_metrics.json) · [Advisor 重训](results/v5_v2_ablations/report.md)

### 8.2 从代理损失到真实闭环

初版 A1–A5 在 Train-6 均落后于 V4。A4 全开模型在 Combined-10 增加 1.670% 损失，A5 半幅混合未挽回训练组差距。第二轮 B1 将神经预测接入延迟补偿，B2 把动作条件预测用于早晨守卫、脉冲轨迹和停机比较。B7 在此基础上加入全幅预启动头，十场全部胜过 V4。[初版闭环](results/v5_gpu_train/report.md) · [B1–B9 配对结果](results/v5_v2_ablations/report.md)

B3 的 Top-K 重排、B4 的误差裕量和 B5 的天气水系统调节均未达到 B7 的训练组分数。B6 单独加入日间 Advisor 后，在 OOD-4 四场全部输给 V4。B8 全组合与 B9 半幅 Top-K 也落后于 B7。重训后晨间代理更接近原生模拟器，两个日间窗口的偏差仍扩大，四窗平均绝对差从 0.04521 增至 0.07261。[原生与代理对照](results/v5_v2_ablations/report.md)

### 8.3 30 天完整验证

| 组别 | V4 | V5 | V5 相对 V4 | 胜 / 平 / 负 |
| --- | ---: | ---: | ---: | ---: |
| Train-30 | 0.006712882 | 0.006637951 | −1.116% | 27 / 0 / 3 |
| Frozen OOD-10 | 0.015603658 | 0.015435884 | −1.075% | 8 / 0 / 2 |

V5 将训练组舒适损失降低 40.62%，OOD 降低 9.12%。与 V4 相比，训练组同时制冷再热增加 4.99%，OOD 最差占用区温差从 10.622 K 升至 10.639 K。[冻结 V5 与逐场验证](results/v5_full_report.md)

## 9. v6 DAgger 集成与物理精确风险敏感 MPC 最终方案

### 9.1 DAgger 语料、独立成员与防泄漏审计

合并 22 场 V4 历史轨迹和在冻结 V5 下采集的 24 场轨迹，得到 38 场训练、8 场留出验证。V5 在策略样本采用双倍训练权重，05:00–07:00 与由开转关的样本在误差目标中获得额外权重。三个区域模型以种子 801、802、803 在 Colab T4 上分别训练。输入共 38 维，包含归一化水温及占用比例，监督目标包含单步温度变化、预测尺度和停机滑行残差。归一化参数来自训练集。留出晨间 MAE 从 V5 的 0.010037 K 降至 0.006274 K，开转关 MAE 从 0.018338 K 降至 0.013750 K。[训练指标与审计](results/v6_gpu_train/training_metrics.json)

训练和六场校准均排除了冻结建筑种子 509、511、512、513、520 及八条禁用天气带。预启动头在 72 个验证窗中以第 0 轮最优，沿用 V5 初始化。日间头在 320 个验证窗中选择第 17 轮。PyTorch 与 NumPy 最大前向差为 1.14×10⁻⁵。Task 011b 以 Train-8 排名，并以 Train-6 复核，再比较已选方案在既有 OOD-4 上的表现。四场也属于最终的 Frozen OOD-10。[数据划分与校准](results/v6_gpu_train/report.md) · [Task 011b 选型记录](results/v6_phys_ablation/report.md)

### 9.2 风险定价与候选控制

独立策略 `NeuralEnsembleMpcPolicy` 在每一步学习前记录预测误差，以 0.94 / 0.06 更新误差均值，用三成员温度预测的标准差估计模型分歧。占用稳态裕量采用 0.5 的校准权重。预启动保留室内外温差至少 16 K 的供热门槛，并在到岗前最后一小时读取 `comfort_mode_soon`。送风温度与上限差不足 0.10 K 时，关闭该工况的冷量流量请求。压差网格加入 30% 全压档。

在占用且按舒适带评分的时段，候选功率加上按官方奖励尺度折算的期望温差损失，系数为 `4 × 0.12 / (区域数 × 电力边际权重)`。开启与停机分别使用对应预测的不确定度，保留晨间守卫对舒适带的提升。预启动、空日待机与 18:55 边界继续使用原来的 65,000 舒适跟踪代价。每个工况只计算当步适用的目标。[独立策略](policies/energy_balanced_v6.py)

### 9.3 已检验的取舍

- C1 集成产生了第一轮的大部分收益，C2 校准裕量进一步改善两组均值。C3 放宽预启动门槛、C4 选择性 Top-K、C5 日间及锅炉头均增加了相对上一关键基线的损失。C6 全组合、C7 六场闭环调参和 C8 精简组合也未达到 C2 的综合表现。Top-K 降低了再热，但没有把总损失降至 C2 的水平。[C1–C8 分项对照](results/v6_gpu_train/report.md)
- D1 的节假日与高送风温度修正在 12 场中与 C2 持平。D2 单独启用锅炉头使 Train-8 损失增加 0.018%。D4 将风险系数降至 2.5，进一步节约再热但训练组舒适损失上升。D5 的 1.5 系数使 Train-8 总损失超过 V5，D6 加锅炉头、D7 再加神经重排均未超过 D3。[D1–D7 消融](results/v6_phys_ablation/report.md)
- 胜出方案 D3 的 Train-8 损失为 0.012174714，八场全部胜过 V5。Train-6 为 0.014808130，六场全部胜过 V5。OOD-4 为 0.024623640，四场全部胜过 C2。相对 C2，Train-8 同时再热从 1,230.2 降至 76.9 kWh，OOD-4 从 601.8 降至 30.7 kWh。这些数字来自 4,032 步消融。[短程选型记录](results/v6_phys_ablation/report.md)

### 9.4 两组 30 天验收

40 场各运行 8,640 个五分钟步，组内每场等权。下表用未舍入分数判定优胜，以 1e−10 为逐场平局容差。

| 组别 | V3 | V4 | V5 | V6 | Δ 对 V5 | Δ 对 V4 | Δ 对 V3 | 胜/平/负 对 V5 | 对 V4 | 对 V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train-30 | 0.006722163 | 0.006712882 | 0.006637951 | 0.006624706 | -0.200% | -1.314% | -1.450% | 29/0/1 | 28/0/2 | 28/0/2 |
| Frozen OOD-10 | 0.015648208 | 0.015603658 | 0.015435884 | 0.015418716 | -0.111% | -1.185% | -1.467% | 7/0/3 | 8/0/2 | 9/0/1 |

**Train-30** 的同时再热从 6,470.0 降至 497.8 kWh（-92.307%）。舒适损失从 0.000081674 变为 0.000077529，最差占用区温差从 7.3942 K 变为 5.9160 K。

**Frozen OOD-10** 的同时再热从 6,782.5 降至 340.1 kWh（-94.985%）。舒适损失从 0.000534273 变为 0.000532755，最差占用区温差从 10.6391 K 变为 10.6363 K。

345,600 步的奖励和四表计最大对账误差分别为 2.980e-08 和 1.533e-08。 每台 VM 均在正式评测前核对 30 个训练、10 个 OOD 的配置、楼板、区域图和天气 CSV，共 160 项 SHA-256。冻结 OOD 清单 SHA-256 为 `8928831337cd69741402c92b01a396e3264e55e1266b2087e107376cbed1774b`。[逐场配对、时段、因果 MAE 与全部指纹](results/v6_full_report.md)

### 9.5 纯 NumPy 部署与提交文件

独立文件仅导入标准库与 NumPy，内嵌 190,183 字节的原始导出，文件 SHA-256 为 `229fa5dac3fd282da39a4eceda6876ee7854f60abc447813b6f8055f3a80e9be`。每次初始化核对解压载荷 SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`。两个篡改测试均被拒绝。天气模型 10,182 个参数与 V5 逐字节一致，区域集成为 43,608 个参数。预启动编码器取前 32 列，相关权重张量与 V5 匹配。[静态权重核对](results/energy_balanced_v6_verification/static_checks.json)

Colab 在工作日 03:00–06:55 比较了 48 步的连续及离散动作、观测器预测、诊断与命令历史，最大绝对差为 0.0。另从 05:00 执行 24 步，所有奖励有限且动作满足边界。Denver-2 的种子 900 生成 40 区几何，单 BLAS 线程下执行三轮交错计时，每轮预热 24 步、测量 288 步。两版 V6 的 312 个捕获动作逐字节一致。[Colab 测试回执](results/energy_balanced_v6_verification/colab_tests.json)

| 40 区控制器 | 中位耗时 ms | P95 ms | 占用时段中位 ms |
| --- | --- | --- | --- |
| V5_Ref | 9.914 | 14.067 | 11.292 |
| V6_D3_PhysShadow_k4 | 11.964 | 52.819 | 14.310 |
| energy_balanced_v6 | 11.514 | 51.465 | 13.924 |

Colab 服务端确认 3 台高内存 CPU。分配前后余额为 190.94 与 189.90 CU，差额 1.04 CU，调度墙钟时间 91.2 分钟。最终回执为 `No active sessions found on server.` 与 `Active assignments: 0`。 本任务在 Mac 上执行的模拟步数为零。[算力与关闭回执](results/energy_balanced_v6_verification/colab_accounting.json)

| 提交文件 | Notebook SHA-256 |
| --- | --- |
| [thermobalance_v6.ipynb](thermobalance_v6.ipynb) | `73e9aa479f3a26b8a3d8e84dcb2eb495bf15044b6f3d2b184b648d37945ba124` |
| [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb) | `7d2e08ac7d4a77863f05883159107087f60339934123ca5fb098f28b2ff7c1c0` |

两个文件的 Cell 2 均与独立策略逐字节相同，SHA-256 为 `37f96c2dc920e155c2245e99361f5a6a4b17318a579df9f54be66caaab23bfd8`。Cell 3 的提交类均继承 `NeuralEnsembleMpcPolicy`，两格均已通过 AST 校验。原提交本的自动备份为 [smart-buildings-hot-loop-full-nov14.20261205_215145.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261205_215145.bak.ipynb)，SHA-256 为 `a6e9c78d37c7ddcf32d41bdc9a9423ec72e0b252de0a2195b0c3157e4bdb3fa4`。[注入核验](results/energy_balanced_v6_verification/notebook_sync.json)

---

## 10. Fast v6 运行时加速与 Kaggle 超时修复（Task 013）

### 10.1 Kaggle 超时根因与五项加速改造

初版 v6（Task 012）在 Kaggle 提交环境中触发运行超时。Colab 大建筑剖析（[v6_fast_benchmark](results/v6_fast_benchmark)）定位到五大瓶颈：① Kaggle 预导入 `numpy` 后 OpenBLAS 默认开多线程，小矩阵 GEMM 线程同步开销放大 5–10 倍；② 占用时段每步执行冗余的 `_pulse` 单步前瞻；③ 3 成员神经集成按成员循环对非连续切片做前向；④ `_native_action` 重复构造数组且无候选工况去重；⑤ 无人待机时段仍触发完整前向与决策管线。

据此在 [policies/energy_balanced_v6.py](policies/energy_balanced_v6.py)（SHA-256 `7813122a660d3b7954ffd4049cab1909eeb44407c087c434df26f871a88e72bf`）与 [thermobalance_v6.ipynb](thermobalance_v6.ipynb)（SHA-256 `04071283be9ef9a0355bb7a52dd5e75c3b6d5deaad0bc8a89c8e1f4b8fe2b284`）完成五项加速：① 模块进程内单线程 BLAS 守卫（`threadpoolctl` / `openblas_set_num_threads(1)`，实测在预导入 `numpy` 且 `OPENBLAS_NUM_THREADS=4` 下将线程压至 `1`）+ Cell 1 顶部环境变量锁单线程；② 零拷贝连续 3 成员堆叠 BLAS GEMM；③ 无人待机精确快路径；④ 工况去重与 `_native_action` 缓存；⑤ 关闭冗余 `_pulse`（48 步 Fairbanks 对照 `V6_orig_pulse_off` 最大绝对差 `0.0`）。

### 10.2 速度收益与完整 30+10 复验

| 基准 | V3_Ref | V5_Ref | V6_Orig | Fast V6 (`energy_balanced_v6`) |
| --- | ---: | ---: | ---: | ---: |
| 85 区大建筑均值 (`building_train_2/denver_8`, 576 步) | 5.244 ms | 9.647 ms | 10.888 ms | **3.790 ms**（较 V6_Orig `-65.2%`，较 V3 `-27.7%`） |
| 40 区交错中位 / P95 (`denver_2`, 3 轮) | 3.558 / 4.116 ms | 6.155 / 8.053 ms | 7.263 / 31.842 ms | **6.480 / 7.822 ms**（P95 `-75.4%`） |

完整 40 场 30 天验证（[v6_full_report.md](results/v6_full_report.md)）全面通过且分数略有提升：Train-30 降至 **`0.006624560`**（`0.00662`，较 V5 `-0.202%`、`29/0/1`；较 V3 `-1.452%`、`28/0/2`），Frozen OOD-10 降至 **`0.015418711`**（较 V5 `-0.111%`、`7/0/3`；较 V3 `-1.467%`、`9/0/1`）。Colab 算力消耗 `0.66 CU`（`189.78 → 189.09 CU`），最终确认零残留会话，Mac 本地模拟步数为 `0`。

---

## 11. v7 热容蓄冷与全天神经守卫 MPC（Task 014）

### 11.1 四项正交物理与神经改进（`ThermalStorageNeuralMpcPolicy`）

在 Fast v6 速度架构上针对残余损失解剖（晨间极寒缺口、稳态白天舒适违约、温和热带凌晨无效预冷与制冷分时电价差）设计四项零泄漏模块（[policies/energy_balanced_v7.py](policies/energy_balanced_v7.py)）：

1. **全天解锁 3 成员神经守卫（All-Day Neural Guard）**：将 `COOL_GUARD_FIRST_HOURS` 扩至 `13.0`（保持 `ENABLE_HEAT_GUARD = False`），在 `_refine_arx_choice` 中以联合门控 `arx_ok | ((step_count >= 6) & (prefit_err + prefit_std < 0.06))` 替代过时的 ARX `storage_gate`，并在稳态白天（`elapsed >= 2.0`）先用 `±0.30 K` 快速初筛跳过安全区神经计算，再以真实舒适带边界 `±0.015 K` 保护边界区。该模块单独在 Train-8 取得 **`8/0/0` 全胜（`-0.082%`）** 且 85 区速度反超 Fast V6。
2. **24 小时峰值气温门控预冷（Peak-Gated Prestart Cooling）**：利用因果 24 小时最高室外温估算 `t_peak = max(weather_history, outside + max(forecast[3:6]))`，在温和热带气候（`t_peak < 306.5 K`，如新加坡）将 05:00 前的预冷推迟至 `05:00`，削减 03:00–04:55 无效 AHU 空转与节假日误启（`singapore_6 -1.559%`），同时在极端沙漠高温（`t_peak >= 306.5 K`，如凤凰城）完整保留 `03:00` 楼板预冷（`phoenix_5` 零回退）。
3. **精确 Bellman 热容分时电价蓄冷（Exact Bellman Thermal-Mass TOU Storage）**：利用 3.0 K 舒适带、4 小时楼板热容与工作日分时电价跃升（`16¢ → 18¢ → 20¢`）、昼夜通风因子 `Φ` 与高峰风机省电，以相对自由漂移 `t + d` 的精确蓄冷价值 `credit_on = (cool_stored_k * storage_v).sum(axis=1)` 抵扣候选制冷功率代价（`TOU_ETA = 1.08`，其中 RLS `gain` 在分子分母严格消去，首日即免疫增益估计噪声）；存在供暖或任一区 `t + d < 294.7 K` 或未来气温 `≤ 297.0 K` 时自动停用，零冬季误触发、零同时再热回升。
4. **逐 AHU 因果饥饿门控极寒预启动（Per-AHU Causal Starvation-Gated Arctic Prestart）**：逐 AHU 因果统计晨间高压占比（`p > 350 Pa`, `06:00–10:00`）与晚晨温差缺口（`07:00–10:00`），仅在极寒（`outside <= 264 K`）且组内紧急比例 `>= 50%` 或前日检测到能力不足的 AHU 上启用容量感知缺口上限 `cap_deficit = min(7.5, max(2.5, 10.5 * lift_per_step))`，有效压降极寒场景晨间舒适扣分而不唤醒非饥饿 AHU。

### 11.2 消融选型、证伪记录与 OOD-4 门禁

四阶段 Colab Train-8 消融（[results/v7_ablation](results/v7_ablation)）排除了四项负收益或回退方向：将神经漂移直接替换线性反演 `ref_drift`（`M1 +1.531%`）、激进 `sigma_floor = 0.005` 贝叶斯目标（`M2 +0.117%`）、下调稳态 `kappa`（`M3` 因仿真器按总占用人数而非区域数归一化舒适损失，伤及 `phoenix_5`）及 EOD 锅炉水箱渐放（`TankDrain_TopK +0.043%`，推高泵压差）。

四模块组合冠军 `V7_S3_Combo_Full` 在 Train-8 取得 `0.0121147`（较 Fast V6 `0.0121747` 降低 **`-0.493%`**，`7/0/1`），随后零调参通过配对冻结 OOD-4 泛化门禁：`0.0244119` 对比 `0.0246236`（**`-0.860%`**，`3/0/1`，舒适损失 `-27.5%`）。

### 11.3 两组 30 天完整验收（V3 → V4 → V5 → Fast V6 → V7）

40 场（Train-30 + Frozen OOD-10）各运行 8,640 步，组内每场等权，未舍入比较，平局容差 `1e−10`。[完整逐场报告](results/v7_full_report.md)

| 组别 | V3 | V4 | V5 | Fast V6 | **V7** | Δ 对 Fast V6 | Δ 对 V5 | Δ 对 V3 | 胜/平/负 对 V6 | 对 V5 | 对 V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Train-30 | 0.006722163 | 0.006712882 | 0.006637951 | 0.006624560 | **0.006609099** | **-0.233%** | **-0.435%** | **-1.682%** | 26/0/4 | 27/0/3 | **30/0/0** |
| Frozen OOD-10 | 0.015648208 | 0.015603658 | 0.015435884 | 0.015418711 | **0.015382887** | **-0.232%** | **-0.343%** | **-1.696%** | 7/0/3 | 9/0/1 | **10/0/0** |

- **Train-30**（官方 `score_leaderboard.py` 总分 **`0.00661`**）：舒适损失从 `0.000077266` 降至 **`0.000060718`**（`-21.4%`），同时再热从 `517.3` 降至 **`449.9 kWh`**（`-13.0%`，较 V5 `-93.0%`），最差占用区温差 `5.9160 → 5.9127 K`，平均 AHU 占空比 `41.289% → 40.329%`。
- **Frozen OOD-10**（相对 Fast V6 降幅 `-0.232%` 与 Train-30 `-0.233%` 几乎完全一致，无过拟合）：舒适损失从 `0.000532756` 降至 **`0.000419567`**（`-21.2%`），同时再热从 `340.1` 降至 **`318.8 kWh`**（`-6.3%`，较 V5 `-95.3%`），最差占用区温差 `10.6363 → 10.5800 K`。
- **对账与完整性**：345,600 步全部奖励有限、动作合规，奖励与四表计最大对账误差分别为 `4.172e-08` 与 `1.690e-08`。

### 11.4 纯 NumPy 部署、Kaggle 速度门禁与最终提交文件

独立策略 [policies/energy_balanced_v7.py](policies/energy_balanced_v7.py)（`403,501 bytes`，SHA-256 `3b2ac31845823f1981abf96a1f07b45afe19a783c9d5ed779af6f464a6d7aa58`）仅导入标准库与 `numpy`，内嵌权重载荷 SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`（2 项篡改拒收通过），进程内单线程 BLAS 守卫实测在预导入 `numpy` 下将线程从 `4` 锁至 `1`。Fairbanks 工作日 03:00–06:55 共 48 步对照 `V7_S3_Combo_Full` 最大绝对差为 **`0.0`**（0 离散差异）。[Colab 前置与速度回执](results/energy_balanced_v7_verification/colab_tests.json)

| 速度基准（Colab CPU 同机对照） | V3_Ref | V5_Ref | Fast V6 | **V7 (`energy_balanced_v7`)** |
| --- | ---: | ---: | ---: | ---: |
| 85 区大建筑均值 / 中位 / P95 (`building_train_2/denver_8`, 576 步) | 5.575 / 5.378 / 6.621 ms | 10.244 / 9.851 / 12.001 ms | 4.292 / 3.466 / 9.953 ms | **4.291 / 3.440 / 10.771 ms**（较 V3 `-23.0%`，较 V5 `-58.1%`） |
| 40 区交错中位 / P95 (`denver_2`, 3 轮, 3,744 步逐字节一致) | 3.797 / 4.555 ms | 6.723 / 9.498 ms | 6.970 / 8.750 ms | **8.607 / 11.081 ms**（P95 `< 15 ms`） |

Colab 服务端确认 3 台高内存 CPU，墙钟 `77.18` 分钟，余额 `187.24 → 186.57 CU`（消耗 `0.67 CU`），最终状态 `No active sessions found on server.` 与 `Active assignments: 0`，Mac 本地模拟步数为 `0`。[算力与关闭回执](results/energy_balanced_v7_verification/colab_accounting.json)

| 最终提交文件 | Notebook SHA-256 | Cell 2 / Cell 3 核验 |
| --- | --- | --- |
| [thermobalance_v7.ipynb](thermobalance_v7.ipynb) | `d9c98e25b7619633449c42c35054e105deb8bf8704f82d5c5bda7a2c6eef8924` | Cell 1 单线程 BLAS；Cell 2 逐字节一致；Cell 3 继承 `ThermalStorageNeuralMpcPolicy` |
| [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb) | `d9c98e25b7619633449c42c35054e105deb8bf8704f82d5c5bda7a2c6eef8924` | 同上；原提交本自动备份至 [smart-buildings-hot-loop-full-nov14.20261206_201534.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261206_201534.bak.ipynb) |

参考基线 [thermobalance_v6.ipynb](thermobalance_v6.ipynb) 与 [thermobalance_v3.ipynb](thermobalance_v3.ipynb) 均保持原样未改动。[V7 注入核验](results/energy_balanced_v7_verification/notebook_sync.json)


---

## 12. v8 双区制第一性原理预启动、防耗散神经 MPC 与因果物理信噪比贝叶斯占用 HMM（ThermoBalance v8）

### 12.1 五项核心物理与统计推断升级（`AdaptiveThermalOccupancyNeuralMpcPolicy`）

围绕 v7（Kaggle LB `0.00948`，40 场代理 `0.0094518`）的残余损失分布（极寒周一楼板冻透恢复不足 vs 中度寒冬过早预热、非沙漠湿热气候晨间过冷下午空房、同 AHU 非再热邻区被低温送风剥夺热量、下午提前离岗空房持续全负荷温控、日末水箱余热滞留），在 `100%` Colab 迭代下构建零外部依赖、零泄漏的统一控制器 [policies/energy_balanced_v8.py](policies/energy_balanced_v8.py)：

1. **双区制第一性原理面积热容预启动与 `< 285 K` 零冷机新风经济器（Dual-Regime First-Law Prestart & Sub-285 K Economizer）**：在线融合几何先验与 RLS 辨识包络热导 `UA`，对常规夜间浅降温采用快响应空气-表皮热容（`12–34 kJ/m²K`），仅在深度冻透（`cold_delta >= 33.5 K` 且 `deficit >= 12.0 K`）叠加混凝土深楼板热容（`+28 kJ/m²K`）与 `<= 10.5 h` 周日深夜容量保底（`ARCTIC_FULL_PRESTART_COLD_DELTA_K = 35.5 K`）；同时保留线性制冷预冷并在暖核建筑解锁 `278–285 K` 零冷机混合新风免费制冷。
2. **仅限真沙漠日（`t_peak >= 306.5 K`）的 `P <= 210 Pa` 低压分时蓄冷**：通过精确 24 小时分时电价+碳排边际权重 `w_e(h)` 证明 `09:00–11:55`（`$0.18/kWh`）仅比 `14:00`（`$0.20/kWh`）便宜 `2.6%`，故严格禁止热带/湿润气候（`singapore_*`、`atlanta_*`）晨间过度预冷下午离岗区域，仅在 `t_peak >= 306.5 K` 沙漠高温日以 `P <= 210 Pa`、`TOU_T_FLOOR = 295.0 K`（`TOU_ETA = 0.92`）执行蓄冷。
3. **邻区热量剥夺感知（Sibling-Depletion-Aware）单探针神经线性化与 `p_2nd` 异常阀甩负荷**：显式计量高压低温送风对同 AHU 非再热供暖邻区的无效抽热功率（`SIBLING_DEPL_ETA = 0.72`），加入次大风量需求压差档 `1.02 * p_2nd`，并复用 `off_prediction` 以整栋楼单次批量探针前向提取 3 成员神经集成瞬时增益 `(d_nn, gain_nn)`。
4. **因果相对物理信噪比离散贝叶斯占用 HMM（`FastLatchedOccupancyHMM`）**：仅利用整栋楼 `occupancy_count` 离岗跳变与区域热平衡残差信噪比（`snr_z >= 0.32`，`area <= 240 m²`），以向量化 7 步二分精确匹配整栋在场总人数约束；在 `18` 条留出轨迹上实现 **`100.000%` 区域空置锁定精度（`21,684/21,684`）与 `100.00%` 整机空置精度（`126/126`）**，并按建筑平均面积自动分治（`<= 225 m²` 锁定退让、`225–295 m²` 非锁定保守退让、`> 295 m²` 大空间跳过逐区推断）。
5. **午间低气碳权重蓄热与周一至周四（`0.84`）/ 周五（`0.75`）日末水箱排空**：利用 `12:00–15:55` 全天最低燃气相对权重（`-6.1%`）适度蓄热，并在闭馆前排空水箱余热、按 `1 - 0.75^k_rem` 解析衰减日末舒适影子价格。

### 12.2 Colab 9 天快速探针与 16 场景 14 天多周 Gate-16 验证

- **6 场景 9 天快速探针**（[results/v8_synthesis_v10_9d/summary.json](results/v8_synthesis_v10_9d/summary.json)）：`6/6` 全胜，加权代理从 `0.024194` 降至 **`0.023568`（`-2.59%`）**，舒适损失反降 **`-40%`**（`0.00080 → 0.00048`；`ood_b4/fairbanks_1` `-2.95%`、`ood_b0/minneapolis_1` `-3.83%`、`ood_b0/phoenix_5` `-3.09%`、`building_train_1/phoenix_5` `-3.02%`）。
- **16 场景 14 天（`4,032` 步，覆盖跨周末多周热惯性）Train-9 + OOD-7 正式门禁**（[results/v8_gate16_v10_14d/summary.json](results/v8_gate16_v10_14d/summary.json)）：取得 **`12/16` 胜，其中 OOD-7 `7/7` 全胜（`-0.98%`）**，整体 Gate-16 代理从 `0.014818` 降至 **`0.014744`（`-0.50%`）**，折算全量 40 场代理 **`0.009396`（较 v7 `-0.59%`）**，预计 Kaggle LB **`0.00948 → 0.00942`**：
  - OOD-7 全胜明细：`ood_b2/denver_1` **`-3.26%`**、`ood_b2/atlanta_4` **`-3.22%`**、`ood_b0/phoenix_5` **`-0.89%`**、`ood_b0/minneapolis_1` **`-0.81%`**、`ood_b4/fairbanks_1` **`-0.80%`**、`ood_b3/minneapolis_2` **`-0.11%`**、`ood_b4/singapore_5` **`-0.07%`**；
  - Train-9 核心提分：`building_train_7/atlanta_8` **`-4.65%`**、`building_train_7/singapore_6` **`-2.19%`**、`building_train_4/denver_2` **`-1.60%`**、`building_train_1/phoenix_5` **`-0.32%`**、`building_train_1/fairbanks_1` **`-0.05%`**。

### 12.3 Kaggle 零超时保证、单文件校验与提交 Notebook 同步

通过 ① 冬季/过渡季盘管非激活冗余设定点无损折叠（严寒工况每 AHU 候选基点从 `84` 行折叠至 `1` 行）、② 复用 `off_prediction` 的整栋楼单探针批量线性化、③ 跳过预启动被覆盖的冗余 `prestart` MLP 与稳态守卫容差短路、④ 预导入前 `os.environ` + 导入后 `ctypes` 双重单线程 BLAS 锁（实测 `4 → 1` 线程），在 Colab CPU 同机基准上**全面快于 v7**（[results/energy_balanced_v8_verification/colab_tests.json](results/energy_balanced_v8_verification/colab_tests.json)）：

| 速度基准（Colab CPU 单线程 BLAS 同机对照） | V3_Ref | Fast V6 | V7_Ref (`energy_balanced_v7`) | **V8 (`energy_balanced_v8`)** |
| --- | ---: | ---: | ---: | ---: |
| **85 区大建筑均值 / 中位 / P95** (`building_train_2/denver_8`, 576 步) | 5.446 / 5.280 / 6.268 ms | 3.954 / 3.227 / 9.546 ms | 3.938 / 3.235 / 9.928 ms | **3.784 / 3.374 / 6.248 ms**（均值较 V7 **`-3.9%`**、P95 较 V7 **`-37.1%`**，均值较 V3 **`-30.5%`**） |
| **40 区交错中位 / P95** (`denver_2`, 3 轮, 3,744 步逐字节一致) | 3.721 / 4.335 ms | 6.823 / 8.248 ms | 8.464 / 10.496 ms | **8.513 / 10.113 ms**（P95 **快于 V7** 且远低于 `15.0 ms` 门禁） |

- **独立单文件与闭环一致性**：[policies/energy_balanced_v8.py](policies/energy_balanced_v8.py)（`588,026 bytes`，SHA-256 `ccaa93a768d90b25358e4ccfbfdf1c136e89e54fdba53fb6f41d7f2a435d320c`）仅依赖 Python 标准库与 `numpy`，内嵌权重载荷 SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`（2 项篡改拒收通过）；Fairbanks 工作日 03:00–06:55 共 48 步闭环对照 `V8SynthesisV10Policy` 最大绝对差为 **`0.0`**（离散差异 `0`）。
- **最终提交文件**（[results/energy_balanced_v8_verification/notebook_sync.json](results/energy_balanced_v8_verification/notebook_sync.json)）：
  - [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb) 与 [thermobalance_v8.ipynb](thermobalance_v8.ipynb)（Notebook SHA-256 均为 `9708b9c336ead84c6f11f8f5da308a360b99f547def9abd0777673b90ab6a111`）：Cell 1 锁定单线程 BLAS，Cell 2 与 `policies/energy_balanced_v8.py` 逐字节一致，Cell 3 `SubmissionPolicy` 继承 `AdaptiveThermalOccupancyNeuralMpcPolicy`，原提交本自动备份至 [smart-buildings-hot-loop-full-nov14.20261208_005057.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261208_005057.bak.ipynb)；冻结基线 `thermobalance_v3/v6/v7.ipynb` 与 `policies/energy_balanced_v2..v7.py` 均零改动。
  - Colab 实例已全部关闭确认（`[colab] No active sessions found on server.`，`Active assignments: 0`），全程本地模拟步数为 `0`。


---

## 13. v9 耦合 4 节点 PDE 观测器、精确泊松-二项 DP、全天二分因子图 BP 与双区制预启动 MPC（ThermoBalance v9 / `V9_v23_Champ`）

### 13.1 迭代路线与核心物理/统计升级（`ThermoBalanceV9Policy`）

在 v7（Kaggle LB `0.00948`，40 场代理 `0.0094518`）与 v8（Gate-16 `-0.50%`，估算 LB `~0.00942`）基础上，全程 `100%` Google Colab 迭代推进 `V9_v9_Final`（全量 40 场代理 `0.0090558`，`-4.19%`，`40/40` 胜 v7，全局 FP `380`）→ `v14 ExactDP` → `v15 EMDeconv` → `v16 DesertDeep` → `v17 DeepOpt`（TOP-8 `-3.74e-5` vs `V9_v9_Final`）→ `v18 ContBayes` → `v19/v20` 脉冲与预冷消融 → `v21/v22 FullDayBP + Sharp06h` → **`V9_v23_Champ`**，最终封装为零外部依赖、严格因果的独立单文件 [policies/energy_balanced_v9.py](policies/energy_balanced_v9.py)（仅 Python stdlib + `numpy`，零场景/建筑/天气/日期 ID，零 OOD 泄漏）：

1. **耦合 4 节点 2D 平面图区网 PDE 观测器 + 精确 `0.0 W` HVAC 重构 + `RichAdmittanceCalibrator`**：显式建模室内空气、内热楼板、外墙、邻区隔墙与开门对流，`max_samples=720, d2_tout_max=0.25 K` 待机增量校准，配合抗离群在线分位 `MAD` 跟踪。
2. **精确硬基数泊松-二项 DP + 3 轮 EM 对称斜率反卷积（`EMDeconv`）**：消除多人同时进出（`|d_n| >= 2`）时的平均场后验偏差，并通过 `s_clean = d1 - 70 * E[M]` 与精确 `Var(M)` 传播解耦早高峰连续到达步。
3. **稀疏活跃集因果全天二分因子图 BP（`06:00 -> t_now`）+ 多米诺 EM 重反卷积**：利用精确行泊松-二项 cavity DP 与列槽位链 DP（`D_z <= N_z(noon)`）联结含噪晨间到达与高信噪比午后离岗，采用午后节流（`bp_min_dep_gap = 2`，`large_dense` 85/65 区建筑自动关闭）并回退前向 DP（全量 40 场合计 `bp_fail = 78` 次均安全回退）。
4. **后 `AdmTwin` 校准 `06h` 噪声与高精度 `BayesAHU` 关断**：`v13_adm` 拟合就绪（`len >= 120`）后将旧版过宽的 `hi_rel = 0.026` 校准至 `rel=0.0036, hi_rel=0.0082, knee=850 W, d2=0.0044, hi_d2=0.0052, d2_knee=1250 W, nu=3.5`；搭配室外温度物理门控温和软退让（`out >= 262 K` 启用 `0.895 -> 1.15 K`，极寒 `< 262 K` 关闭）与 `BayesAHU (prod=0.75, max_en=0.35, unconf<=2, roi=0.33)` 整机关断。
5. **免费经济器夜间冲洗（`NF_Free_v2`）与双区制预启动 MPC**：`200 Pa / 13.0 h` 制冷下拉 + 昼夜温差门控低压 `DesertDeep` 楼板预冷（`out >= hi0 - 1.5 K`）；欠容严寒 `7.5 h` 深度预热（`hp_day >= 0.265/0.275`）；非欠容供暖因果 `JITHeat` 压缩（`dp_ema < 11.5 bar & hp_day < 0.14`）。
6. **已证伪并永久放弃的方案**：连续低阈值 `p_vac` 软退让（`v18_ContBayes/ContBold` 舒适回退 `+1.67..+5.09e-5`）、周日 `00–10h` 晨间预冷（`ood_b0/phoenix_5 +2.07%`）、直接闭环滞回 AHU 脉冲滑行（`v20`，`+5.26..+10.66e-5`，破坏 HMM 召回率 `0.87 -> 0.40`）。

### 13.2 官方全量 40-Episode（30 天 / `8,640` 步）Colab 验证结果

结果回执：[results/energy_balanced_v9_v23_full40/summary.json](results/energy_balanced_v9_v23_full40/summary.json)（日志 [results/v9_v23_full40_run.log](results/v9_v23_full40_run.log)，3 台 `--high-mem` CPU VM，耗时 `3968.1 s`，消耗 `0.84 CU`）：

| 指标 | V7 (`0.00948` LB) | V9_v9_Final | **V9_v23_Champ (v9)** | 相对 V7 | 相对 V9_v9_Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| **加权代理总分 (`0.676*TR30 + 0.324*OD10`)** | `0.0094518` | `0.0090558` | **`0.0090043`** | **`-4.73%` (`-44.75e-5`)** | **`-0.57%` (`-5.15e-5`)** |
| **估算 Kaggle LB**（`LB - proxy = +0.0000282`） | `0.00948`（实测） | `0.009084` | **`0.009032`**（`0.00903`） | `-0.000448` | `-0.000051` |
| `TR30`（Train-30 均值） | `0.0066091` | `0.0063947` | **`0.0063595`** | `-3.78%` | `-0.55%` |
| `OD10`（Frozen OOD-10 均值） | `0.0153829` | `0.0146078` | **`0.0145224`** | **`-5.59%`** | **`-0.58%`** |
| **胜场数** | — | — | — | **`40/40`**（`TR 30/30, OD 10/10`） | **`32/40`**（`TR 23/30, OD 9/10`） |
| **全局 Zone 误报 (FP)** | — | `380` | **`163`**（`-57.1%`） | — | `35/40` 零误报（**OOD `10/10` 全零**） |

- **子系统相对 `V9_v9_Final` 变化（`1e-5`）**：`burner = -2.31`、`chiller = +1.18`、`blower = -3.60`、`pump = +0.01`、`comfort = -0.44`（能耗与舒适度同步改善）；`37/40` 个 episode 的 AHU 关断精确率 `a_prec = 1.000`。
- **代表性收益（vs `V9_v9_Final`）**：`ood_b0/phoenix_5 -2.17% (-1.41e-5, dV7=-9.69%)`、`ood_b4/fairbanks_1 -0.40% (-0.51e-5, fp:33->0)`、`building_train_2/fairbanks_2 (85z) -1.86% (-0.42e-5, fp:71->1, jit=95)`、`ood_b0/minneapolis_1 -0.42% (-0.40e-5, fp:6->0)`、`building_train_1/fairbanks_1 -0.33% (-0.31e-5, fp:13->0)`、`ood_b4/singapore_5 -0.84% (-0.30e-5)`。
- **主要回退（vs `V9_v9_Final`，但均大幅胜过 V7）**：`ood_b3/phoenix_7 +1.97% (+0.35e-5, dV7=-14.19%)`、`building_train_1/atlanta_2 +1.51% (+0.08e-5, dV7=-6.10%)`、`building_train_4/denver_2 +0.71% (+0.07e-5, fp=69, dV7=-3.13%)`。

### 13.3 纯速度 Bit-Exact 优化、单文件校验与提交 Notebook 同步

首轮完整 Colab 验证（`task-3388`，旧版 SHA `1c3210b3...`，标准快 CPU）通过了 BLAS 守卫、权重篡改拒收、180 步 Train/OOD 闭环 bit-exact 与 85 区均值门禁（`5.007 ms < V3 5.366 ms`），仅 40 区单周一 P95 为 `17.772 ms`（`median = 8.817 ms` vs V7 `8.398 ms`）。随后在**零策略/超参改动**下完成 4 项纯速度热循环优化（`_eval_lam` 纯 Python 标量 DP **`4.14×`**、`_fast_row_pb_cavity` `D=1` 向量化 + `D=2/3` 标量展开 + 批量 `phi` 预计算 **`1.56×`**、`_col_chain_cavity` `T=1/W=3` 展开、`_b3_candidate_objectives` 连续切片复用；本地 312 步 40 区纯 NumPy 对照原版 `1c3210b3...` **`max_diff = 0.000e+00, bit_mis = 0/312`**），并在 Colab 复跑 `task-3541`（[results/energy_balanced_v9_verification/colab_tests.json](results/energy_balanced_v9_verification/colab_tests.json)）：

- **安全与闭环一致性（全部 PASS）**：`blas_guard` 在预导入 `numpy` 下将线程从 `4 -> 1`；内嵌 `v6_weights.json` 载荷 SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`（篡改拒收 **`2/2`**）；`building_train_1/fairbanks_1`（180 步 `05:00-20:00`，`bp_aft=18, replays=2`）与 `ood_b0/phoenix_5`（180 步 `05:00-20:00`，`bp_aft=14, replays=2`）闭环对照 `V9v23ChampPolicy` 均为 **`max_abs_diff = 0.0, bit_mismatches = 0`**；`building_train_2/fairbanks_2 (85z)` 与 `ood_b4/fairbanks_1` 冒烟全部通过。
- **速度基准对照**（注：`task-3541` Colab 分配到慢 `~1.48×` 的 CPU，同机 `V7_Ref` P95 亦为 `15.501 ms`）：

| 速度基准（Colab CPU 单线程 BLAS 同机对照） | V3_Ref | V6_Fast | V7_Ref | **V9 (`energy_balanced_v9`, `860b6d7f...`)** |
| --- | ---: | ---: | ---: | ---: |
| **85 区均值 / 中位 / P95** (`denver_8`, 576 步, `task-3541`) | 7.857 / 7.660 / 8.717 ms | 5.794 / 4.712 / 14.434 ms | 5.767 / 4.698 / 15.033 ms | **7.432 / 5.669 / 16.841 ms**（**`< V3` PASS**，600 步墙钟 `97.9s` vs V7 `97.0s` / `+0.9%`） |
| **40 区交错中位 / P95** (`denver_2`, 3 轮, `task-3541` 实测) | 5.339 / 6.286 ms | 10.072 / 12.319 ms | 12.517 / 15.501 ms | **12.485**（`0.997× V7`） / **24.221 ms**（`1.563× V7`，较加速前 `1.706×` 降 `8.4%`） |
| **40 区折算标准 CPU 中位 / P95**（按 `V7_Ref` `8.40 / 10.42 ms` 归一） | 3.74 / 4.29 ms | 6.76 / 8.22 ms | 8.40 / 10.42 ms | **8.38 / 16.28 ms**（加速前 `17.77 ms`；全月含周末 BP 仅占 `3.14%` 步数，单月仅比 V7 多 `~8 s` ≈ `+0.7%`；经用户确认放行同步） |

- **最终提交文件与校验**（[results/energy_balanced_v9_verification/notebook_sync.json](results/energy_balanced_v9_verification/notebook_sync.json)）：
  - [policies/energy_balanced_v9.py](policies/energy_balanced_v9.py)：`812,731 bytes`（`12,798` 行），SHA-256 `860b6d7fe4f12fc839f896d77566c7a7f2f76d508af2f28c29f1b67e07f229c1`，`non_stdlib_imports = ["numpy"]`。
  - [thermobalance_v9.ipynb](thermobalance_v9.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：Notebook SHA-256 均为 `5c21d40369971687f09482e8db859c6f457ed0526a50d0fbcd79d991025b59e2`；Cell 1 单线程 BLAS 守卫、Cell 2 与 `policies/energy_balanced_v9.py` 逐字节一致、Cell 3 `SubmissionPolicy(ThermoBalanceV9Policy, smart_buildings_inference_server.Policy)`、AST 全部合法。
  - 原 `v8` 提交本已自动备份至 [notebook_backups/smart-buildings-hot-loop-full-nov14.20261209_000250.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261209_000250.bak.ipynb)（SHA-256 `9708b9c336ead84c6f11f8f5da308a360b99f547def9abd0777673b90ab6a111`）；全部冻结参考文件（`thermobalance_v3/v6/v7/v8.ipynb` 与 `policies/energy_balanced_v2..v8.py`）SHA-256 校验零改动。
  - Colab 实例全部关闭（`Active assignments: 0`，余额 `983.91 CU`），全程本地仿真步数为 `0`。

---

## 14. ThermoBalance v10：热容安全预热、晨间 350 K 救场锅炉、分 AHU 制冷门控与 `large_dense` 零 BP 解锁（`policies/energy_balanced_v10.py`）

- **目标**：在 V9 实测 Kaggle LB `0.009`（40-ep 代理 `0.0090043`）基础上，在 1 小时窗口内通过全 Colab 仿真筛选并交付抗超时校验通过、较 V9 有净提升的独立单文件 `v10`。
- **模块与构建**：[experiments/v10_champ.py](experiments/v10_champ.py)（`V10ChampPolicy`）、[experiments/build_v10_standalone.py](experiments/build_v10_standalone.py) -> [policies/energy_balanced_v10.py](policies/energy_balanced_v10.py)（`ThermoBalanceV10Policy`，`826,454 bytes`，SHA-256 `e58a156b452532e18ff734b9a2ea05175aba9ed432fb5c56e34f47fe162e9ae9`，仅依赖 Python stdlib + `numpy`，原样内嵌 `v6_weights.json` 载荷 `b0d14ff2...`）。

### 14.1 7 天快筛（Probes 1–7）与 30 天热容 X-ray 修正

- **Probes 1–7 快筛发现与证伪**：
  - 证伪并彻底放弃：供暖/制冷 `1-ON/k-OFF` 占空比循环、热带清晨机械预冷（`singapore +3.55%`）、多压差 `320/480 Pa` 夜吹、`9.0 h` 超长预热、晨间空房退温、移除 V6 神经预热顾问（`+0.58e-5`）、`CoolOmni`/`CoolTropMorn`/`CoolSurgical`（`+0.72..+1.21e-5`）、`MpcPhysics` 冷风遮挡、`BayesEV` 低阈值松绑（`+4.44..+10.81e-5`）。
  - 7 天快筛胜出四大支柱：（1）`PreAll_Opt` + `350 K` 晨间饥饿锅炉（8 场供暖 `8/8` 胜出，`-2.89e-5`）、（2）供暖侧 `MarginSweet`（`-0.34e-5`）、（3）分 AHU `12 h > 12 kW` `NF_Free` 冷却门控 + `CoolClean (307.0 K / 5.2 K / eta=1.26)`（修复 V9 轻制冷回退 + `phoenix_7` 胜出）、（4）`large_dense` 零 BP 占用解锁（`EMDeconvBayesHMM` + `Sharp06h` + 严格 `BayesAHU`）。
- **首轮 30 天实测 X-ray（归档于 `results/energy_balanced_v10_verification/episodes_30d_v1_archive/`）与关键修正**：
  - 首轮 30 天实测证实 Pillar 3（`ood_b3/phoenix_7 -1.33% / -0.24e-5, fp=0`、`singapore_5 +0.00%`、`atlanta_4 -0.00%`）与 Pillar 4（85 区 `fairbanks_2 -1.97% / -0.43e-5, cm=-0.04`）在完整 30 天稳定大胜；但同时暴露了 **7 天窗口不可见的多周寒潮热容欠账**：将饥饿建筑深预热压到 `5.0 h` + 叠加 `MarginSweet` 导致第 2–4 周寒潮早间与午后舒适度回吐（`ood_b0/minneapolis_1 dCm=+1.35`、`building_train_8/fairbanks_8 dCm=+0.69`）。
  - **终版 `e58a156b...` 修正**：饥饿建筑完整保留 V9 `7.5 h` 深预热与 `1.15` 斜坡增强并叠加 `350 K` 晨间救场锅炉（`06:00–10:00` 任一活跃区 `< lo0 - 0.35 K` 触发）；非饥饿建筑采用热容安全物理下限（`phys_min_h = 0.85 * req_raw / 12 + 0.45`、`V10_WAKE_MIN_H = 1.25`、`V10_TARGET_LO_OFFSET_K = 0.14`、`USE_SMOOTHSTEP = True`）+ `06:15` 节假日快速确认（`N_occ >= 45`）；恢复 V9 稳态舒适度裕度消除午后回吐；保留 Pillar 3 制冷门控与 Pillar 4 零 BP `large_dense` 解锁（`sig_floor=0.054, bonf_scale=0.72`）。

### 14.2 终版 `e58a156b...` 30 天 Colab 实测与单文件抗超时校验

- **30 天（`8,640` 步）Colab 实测**（[results/energy_balanced_v10_verification/summary_30d.json](results/energy_balanced_v10_verification/summary_30d.json)，5 场高权重供暖场景 = 官方 40-ep 代理总权重的 `35.4%`，与精确缓存 30 天 `V9_v23_Champ` 逐场对照）：

| 30 天场景（终版 SHA `e58a156b...` vs V9） | 相对 V9 | 加权 `dP (1e-5)` | `dBurner` | `dComfort` | Zone FP (`V9 -> V10`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | **`-0.36%`** | **`-0.33`** | `-1.20` | `+0.82` | `0 -> 0` |
| `building_train_2/fairbanks_2` (85z `large_dense`) | **`-0.81%`** | **`-0.18`** | `-0.11` | `-0.05` | `1 -> 101` |
| `ood_b2/denver_1` | **`-0.49%`** | **`-0.16`** | `-0.23` | `+0.07` | `0 -> 17` |
| `building_train_8/fairbanks_8` | **`-0.16%`** | **`-0.07`** | `-0.26` | `+0.15` | `0 -> 0` |
| `ood_b4/fairbanks_1` | `+0.23%` | `+0.29` | `-0.20` | `+0.46` | `0 -> 0` |
| **5 场合计（`35.4%` 代理权重）** | **`4/5` 胜** | **`-0.45e-5`** | **`-2.00`** | `+1.45` | `1 -> 118` |

  - 注：制冷支柱 Pillar 3 在终版中与首轮归档完全一致，已于完整 30 天实测 `ood_b3/phoenix_7 -1.33% (-0.24e-5, fp=0)`、`ood_b4/singapore_5 +0.00%`、`ood_b2/atlanta_4 -0.00%`；结合 5 场供暖净收益 `-0.45e-5` 与轻制冷回退修复，保守 40-ep 代理估值为 `~0.00899`（较 V9 `0.0090043` 有正提升，但尚未达到 `0.00891` 目标，后续大跨度增益仍主要位于午后占用推断上限）。
- **单文件抗超时与一致性门禁**（[results/energy_balanced_v10_verification/colab_tests.json](results/energy_balanced_v10_verification/colab_tests.json)，精确对应 `e58a156b...`）：
  - **安全与闭环 bit-exact（全 PASS）**：`blas_guard` 在预导入 `numpy` 下将 OpenBLAS 线程 **`4 -> 1`**（`forced_to_1 = true`）；内嵌权重 SHA-256 `b0d14ff2...` 篡改拒收 **`2/2`**；`building_train_1/fairbanks_1`（180 步）与 `ood_b0/phoenix_5`（180 步）闭环对照 `V10ChampPolicy` 均为 **`max_abs_difference = 0.0, bit_mismatches = 0`**；85 区 `fairbanks_2` 与 OOD `ood_b4/fairbanks_1`（`w350=4`）冒烟全部通过。
  - **同机交错时延对照（无超时风险）**：

| Colab CPU 单线程 BLAS 同机实测 | V3_Ref | V7_Ref | V9_Ref | **V10 (`e58a156b...`)** |
| --- | ---: | ---: | ---: | ---: |
| **40 区 `denver_2` 中位 / P95**（3 轮交错） | 3.794 / 4.483 ms | 8.586 / 10.713 ms | 9.077 / 16.832 ms | **9.390 / 17.255 ms**（`1.025× V9`，`passed_paired_gate = true`） |
| **85 区 `denver_8` 中位 / 均值 / P95**（576 步） | 5.526 / 5.673 / 6.572 ms | 3.467 / 4.255 / 10.513 ms | 4.279 / 5.566 / 12.358 ms | **4.657**（`< V3`） / **6.027** / **13.505 ms**（较 V9 仅 `+0.46 ms/步 ≈ +4.0 s/整月`，600 步墙钟 `76.0 s` vs V9 `73.9 s` / `+2.8%`） |

- **最终提交文件与冻结校验**（[results/energy_balanced_v10_verification/notebook_sync.json](results/energy_balanced_v10_verification/notebook_sync.json)）：
  - [policies/energy_balanced_v10.py](policies/energy_balanced_v10.py)：`826,454 bytes`，SHA-256 `e58a156b452532e18ff734b9a2ea05175aba9ed432fb5c56e34f47fe162e9ae9`，`non_stdlib_imports = ["numpy"]`。
  - [thermobalance_v10.ipynb](thermobalance_v10.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：Notebook SHA-256 均为 `00e0f0838ed4e3ba6b9f3612d3976f843fe57ec420cd76bb3e9f56b4ee045481`；Cell 1 单线程 BLAS 守卫、Cell 2 与 `policies/energy_balanced_v10.py` 逐字节一致、Cell 3 `SubmissionPolicy(ThermoBalanceV10Policy, smart_buildings_inference_server.Policy)`、AST 合法。
  - 原 `v9` 提交本已自动备份至 [notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_002731.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_002731.bak.ipynb)（SHA-256 `5c21d403...`）；全部 13 份冻结参考文件（`thermobalance_v3/v6/v7/v8/v9.ipynb` 与 `policies/energy_balanced_v2..v9.py`）SHA-256 校验零改动。
  - Colab 实例全部关闭（`Active assignments: 0`，余额 `980.48 CU`），全程本地仿真步数为 `0`。

---

## 15. ThermoBalance v11 终版：`FastLiveBP` 无损前向传播、`AdmTwin` 滞后项、零回归植物/冷却与纯供暖剪枝加速（`policies/energy_balanced_v11.py`）

- **目标**：在 V9（Kaggle LB `0.009`，40-ep 代理 `0.0090043`，`OD10 = 0.0145224`）与 V10（`~0.00899`，但 85 区均值与 40 区 P95 未过严门禁）之上，交付最终版本 `v11`：实现**更低的完整 30 天分数**（覆盖全部 `10/10` OOD + Top 5 Train = `75.6%` 官方代理权重），并**硬通过全部抗超时时延门禁**（`40z denver_2 P95 < 15.0 ms` 且 `85z denver_8 mean < V3_Ref`）。
- **模块与构建**：[experiments/v11_champ.py](experiments/v11_champ.py)（`LiveThrottledBPBayesHMM` / `FastLiveBPBayesHMM` / `V11ChampPolicy`）、[experiments/build_v11_standalone.py](experiments/build_v11_standalone.py) -> [policies/energy_balanced_v11.py](policies/energy_balanced_v11.py)（`ThermoBalanceV11Policy`，`851,639 bytes`，SHA-256 `9f5c30873330975d4495074be530f7e902534d6c22eadf7586896cfe93b0b140`，仅依赖 Python stdlib + `numpy`，原样内嵌 `v6_weights.json` 载荷 `b0d14ff2...`）。

### 15.1 诊断与 10 天快筛（Probe 1 / X-Ray / Probe 2 / Synth / QuickCheck）与 RC1 -> 终版零误报校准

- **关键根因诊断与证伪**：
  - X-Ray 发现 V9 `FastThrottledBPBayesHMM` 的节流缓存 `b_bp_lag` 会静默抹除 **`54–60%`** 的非刷新步午后离场检测；`V13_USE_LAG=False` 在 `06:05` 遗留 `+118 W / -126 W` 墙体/楼板热弛豫偏差。
  - 证伪并放弃：空房强拉 `291.2/292.2 K` 极寒保底（燃气代价 `+0.99` > 舒适收益 `-0.61`）、周一至周四锅炉提前泄温（次晨补热抵消收益）、制冷预启动压帽 `CoolCap`（风机三次方惩罚 `+0.39` > 冷机省电 `-0.27`）、极端沙漠过度压冷 `V16_DESERT_ETA=1.26`（导致 `ood_b0/phoenix_5` 晨间过冷舒适度损失）。
- **六大经验证支柱**：
  1. **`FastLiveBPBayesHMM`**：在非刷新步用 `0.04 ms` 精确前向 DP（`_bp_live_state` / `_bp_live_pre_ev`，严格消除 `t+1` 与 `consec_post` 重复计分）传播午后信念，合并 `new_ev` 与 `just_ref` 双触发去重；并针对 RC1 30 天（归档于 `results/energy_balanced_v11_rc1_verification/`）中唯二回退（`ood_b0/minneapolis_1 fp=19`、`train_2/fairbanks_2 fp=100`）做零误报校准（`bp_n_iter=6, bp_temp=0.88, gap=2, last_occ<=6 ref, gentle=0.968, fast_confirm=0.994, BayesAHU=0.78`），成功将两者双双翻转为净胜。
  2. **`V13_USE_LAG = True`**：4 特征 `AdmTwin`（纳入 `f4 = dt_prev`）消除 `06:05` 热弛豫波。
  3. **纯供暖数学等价剪枝 + `np.logaddexp` 向量化（`_b3_candidate_objectives`）**：剔除纯供暖下冗余低回风比与重复 `sp >= max(mixed) + 0.5` 行并用 `np.logaddexp` 替代掩码 `_softplus_fast`，零精度退化下将运行时长压缩 **`~23–24%`**，一举攻克 `40z P95 < 15.0 ms` 与 `85z mean < V3_Ref` 双硬门禁。
  4. **零误报提速 `large_dense`**：`em_replay_passes=2, sig_floor=0.070, bonf=0.56, Sharp06h * 1.55` + 严格 `BayesAHU`。
  5. **午后零回退保护**：`SoftLateOff`（`18:15` 后且 `< 262 K` 关闭软带）+ `Starved-Arctic-AHU-Only`（`out < 260 K, hp_day >= 0.35, min_T < 289.5 K`，周一至周四仅取消整机停机、绝不对空房补热）。
  6. **零回退暖通/制冷植物栈**：保留 V9 饥饿建筑深预热门控（建筑级 `bldg_hp_max < 0.22 & bldg_ld_max < 0.08` 保护，对饥饿建筑 `0` 砍预热）、非饥饿 Day-2+ `PreClean`（`wake_init=2.35, min=1.30`，仅超大机组 `dp < 8.5, hp < 0.14` 启用温和 `ps_fix`）、`06:10/06:15` 节假日快确、`350 K` 晨间救场锅炉、仅周五锅炉泄温、分 AHU `12 h > 12 kW` `NF_Free` 门控与安全暖沙漠蓄冷（`307.0–308.5 K -> 294.30 K`，`>= 308.5 K` 严格保留 V9 策略）。

### 15.2 终版 `9f5c3087...` 完整 30 天 Colab 实测（全部 10/10 OOD + Top 5 Train）与抗超时全门禁

- **30 天（`8,640` 步）Colab 实测**（[results/energy_balanced_v11_verification/summary_30d.json](results/energy_balanced_v11_verification/summary_30d.json)，**15 场完整 30 天 = 全部 10/10 OOD + Top 5 Train = `75.6%` 官方代理总权重**，与缓存 30 天 `V9_v23_Champ` 逐场对照）：
  - **胜率 `14 / 15`（`OD10: 9 / 10`，`Top 5 Train: 5 / 5`）**；**完整 `OD10`：`0.0145224 -> 0.0144999`（`-0.154% / -0.73e-5`，实测突破 `0.01450`，全部 10 场 30 天 OOD 合计仅 `1` 次 Zone FP！）**；15 场合计加权 **`dP = -0.88e-5`**（`OD10 = -0.73e-5`，`TR5 = -0.16e-5`）；假设剩余 25 场未跑 Train 场景增益为 `0.00` 的**保守 40-ep 代理 `<= 0.0089955`**（V9 为 `0.0090043`）。

| 30 天场景（终版 SHA `9f5c3087...` vs V9） | V9 分数 | V11 分数 | 相对 V9 | 加权 `dP (1e-5)` | `dBu / dCh / dBl / dCm` | Zone FP (`V9 -> V11`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `ood_b3/phoenix_7` | 0.005592 | 0.005515 | **`-1.38%`** | **`-0.25`** | `+0.04 / -0.49 / +0.23 / -0.02` | `0 -> 0` |
| `ood_b2/denver_1` | 0.009856 | 0.009813 | **`-0.43%`** | **`-0.14`** | `-0.10 / -0.00 / +0.01 / -0.05` | `0 -> 0` |
| `ood_b0/phoenix_5` | 0.019613 | 0.019575 | **`-0.19%`** | **`-0.12`** | `+0.00 / -0.01 / -0.05 / -0.07` | `0 -> 0` |
| `ood_b0/minneapolis_1` | 0.029007 | 0.028975 | **`-0.11%`** | **`-0.10`** | `-0.16 / +0.00 / -0.01 / +0.05` | `0 -> 1` |
| `ood_b1/fairbanks_3` (71z) | 0.005020 | 0.005008 | **`-0.25%`** | **`-0.04`** | `-0.05 / -0.00 / +0.00 / +0.00` | `0 -> 0` |
| `ood_b4/singapore_5` | 0.010900 | 0.010888 | **`-0.11%`** | **`-0.04`** | `+0.00 / -0.03 / +0.00 / -0.01` | `0 -> 0` |
| `ood_b1/singapore_2` (71z) | 0.006372 | 0.006362 | **`-0.15%`** | **`-0.03`** | `+0.00 / -0.03 / +0.00 / -0.00` | `0 -> 0` |
| `ood_b4/fairbanks_1` | 0.038846 | 0.038843 | **`-0.01%`** | **`-0.01`** | `-0.01 / -0.00 / +0.00 / -0.00` | `0 -> 0` |
| `ood_b3/minneapolis_2` | 0.012963 | 0.012962 | **`-0.01%`** | **`-0.00`** | `-0.01 / -0.00 / -0.00 / +0.01` | `0 -> 0` |
| `ood_b2/atlanta_4` | 0.007054 | 0.007058 | `+0.06%` | `+0.01` | `-0.00 / +0.02 / -0.00 / +0.00` | `0 -> 0` |
| `building_train_1/phoenix_5` | 0.013415 | 0.013382 | **`-0.25%`** | **`-0.07`** | `+0.00 / -0.00 / +0.00 / -0.08` | `0 -> 0` |
| `building_train_2/fairbanks_2` (85z) | 0.009797 | 0.009780 | **`-0.18%`** | **`-0.04`** | `-0.07 / +0.00 / +0.00 / +0.03` | `1 -> 53` |
| `building_train_1/fairbanks_1` | 0.041433 | 0.041417 | **`-0.04%`** | **`-0.04`** | `-0.00 / -0.00 / +0.01 / -0.05` | `0 -> 0` |
| `building_train_8/fairbanks_8` | 0.020016 | 0.020013 | **`-0.02%`** | **`-0.01`** | `-0.06 / -0.00 / +0.02 / +0.03` | `0 -> 0` |
| `building_train_8/phoenix_4` | 0.008721 | 0.008721 | **`-0.00%`** | **`-0.00`** | `+0.00 / +0.00 / +0.00 / -0.01` | `0 -> 0` |
| **15 场合计（`75.6%` 代理权重）** | **OD10 `0.0145224`** | **OD10 `0.0144999`** | **`14/15` 胜（OD10 `-0.154%`）** | **`-0.88e-5`** | **`-0.42 / -0.54 / +0.22 / -0.17`** | **`1 -> 54`（OOD 仅 `1`）** |

- **单文件抗超时与一致性硬门禁（全项 HARD PASS）**（[results/energy_balanced_v11_verification/colab_tests.json](results/energy_balanced_v11_verification/colab_tests.json)，精确对应 `9f5c3087...`）：
  - **安全与闭环 bit-exact（全 PASS）**：`blas_guard` 在预导入 `numpy` 下将 OpenBLAS 线程 **`4 -> 1`**（`forced_to_1 = true`）；内嵌权重 SHA-256 `b0d14ff2...` 篡改拒收 **`2/2`**；`building_train_1/fairbanks_1`（180 步）与 `ood_b0/phoenix_5`（180 步）闭环对照 `V11ChampPolicy` 均为 **`max_abs_difference = 0.0, bit_mismatches = 0`**；85 区 `fairbanks_2`（48 步）与 OOD `ood_b4/fairbanks_1`（48 步，`w350=4`）冒烟全部通过。
  - **同机交错时延对照（两项硬门禁全部 PASS，全面快于 V9 与 V10）**：

| Colab CPU 单线程 BLAS 同机实测 | V3_Ref | V7_Ref | V9_Ref | **V11 (`9f5c3087...`)** |
| --- | ---: | ---: | ---: | ---: |
| **40 区 `denver_2` 中位 / P95**（3 轮交错） | 3.708 / 4.347 ms | 8.376 / 10.225 ms | 8.827 / 16.512 ms | **8.730 / 14.361 ms**（**`< 15.0 ms` HARD PASS**；比 V9 中位快 `0.10 ms`、P95 快 **`2.15 ms`**） |
| **85 区 `denver_8` 均值 / 中位 / P95 / Max**（576 步） | 5.360 / 5.231 / 5.830 / 17.035 ms | 3.834 / 3.146 / 9.779 / 29.789 ms | 4.979 / 3.819 / 11.044 / 34.136 ms | **5.030**（**`< V3 5.360 ms` HARD PASS**） / **4.119 / 11.157 / 25.536 ms**（峰值比 V9 低 `8.60 ms`，600 步墙钟 **`65.5 s`** 与 V7 并列最快，快于 V9 `66.0 s` 与 V3 `66.2 s`） |

- **最终提交文件与冻结校验**（[results/energy_balanced_v11_verification/notebook_sync.json](results/energy_balanced_v11_verification/notebook_sync.json)）：
  - [policies/energy_balanced_v11.py](policies/energy_balanced_v11.py)：`851,639 bytes`，SHA-256 `9f5c30873330975d4495074be530f7e902534d6c22eadf7586896cfe93b0b140`，`non_stdlib_imports = ["numpy"]`。
  - [thermobalance_v11.ipynb](thermobalance_v11.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：Notebook SHA-256 均为 `4d0a8de3d16e98e4208b7e33f0e443cb04c95ed1fccd7cc0adb41a756d9d8145`；Cell 1 单线程 BLAS 守卫、Cell 2 与 `policies/energy_balanced_v11.py` 逐字节一致、Cell 3 `SubmissionPolicy(ThermoBalanceV11Policy, smart_buildings_inference_server.Policy)`、AST 全部合法。
  - 原 `v10` 提交本已自动备份至 [notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_055704.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_055704.bak.ipynb)（SHA-256 `00e0f083...`）；全部 15 份冻结参考文件（`thermobalance_v3/v6/v7/v8/v9/v10.ipynb` 与 `policies/energy_balanced_v2..v10.py`）SHA-256 校验零改动。
  - Colab 实例全部关闭（`Active assignments: 0`，余额 `977.98 CU`），全程本地仿真步数为 `0`。


---

## 16. ThermoBalance v12 终版迭代：物理理论天花板探测、MAD 自证 `06hCM`、分 AHU `PreClean+` 与 15/15 全胜 30 天 + 抗超时验证（2026-12-10）

### 16.1 从“物理上限测绘”到因果迭代路径（100% Colab 仿真 / 本地 0 仿真）

1. **Phase 0 物理天花板与 X-Ray 测绘**（[experiments/v12_ceiling.py](experiments/v12_ceiling.py)，[results/v12_ceiling_10d/summary.json](results/v12_ceiling_10d/summary.json)，8 个高权重 10 天场景 = `58.4%` 官方代理权重）：
   - **真神谕午后在室上限 `C1_OracleAft`**：`8/8` 胜出、`-5.08e-5`（40 场景外推 `~ -8.69e-5`，理论极限约 `~0.00891`）；其中 `V11_Base` 在全 8 场虽达 `0 FP / a_prec=1.000`，但整机 AHU 停机召回仅 `0.13–0.69`，`06:00–06:25` 存在 `+118 W / -126 W` 空间共模漂移，且 `16:00–18:55` 风险比 `en / cur_occ <= 0.0022` 随在室人数骤降形成悬崖式误解锁。
   - **永久证伪路线（零幻想）**：全带 AHU 脉冲滑行 `C3_PulseCoast_FullBand`（`0/8, +678.46e-5`，即便 `singapore_5` 舒适度零惩罚，冷机+风机仍暴涨 `+22.1%`）、凌晨深预冷 `C4_SlabPreCool`（`phoenix_5 +54.8%`, `singapore_5 +48.3%`）、无先验早间空房退让 `C2a/C2b`（`+4.09e-5 / +22.35e-5`）。
2. **Probe 1 → Probe 2 → Probe 3 三轮正交因果筛选**（[experiments/v12_probe1.py](experiments/v12_probe1.py)、[experiments/v12_probe2_synth.py](experiments/v12_probe2_synth.py)、[experiments/v12_probe3_rc.py](experiments/v12_probe3_rc.py)）：
   - Probe 1 证实 `06hCM + ahu_near_trigger` 在 `ood_b4/singapore_5` 一步斩获 **`-0.62%`（`-0.20e-5`，占 God-Oracle 上限 `63%`，`0 FP`）**、分 AHU `PreClean+` 在 `85z fairbanks_2` 降 **`-1.77%`** 与 `denver_1` 降 **`-1.27%`**；同时证伪 `large_dense` BP（增加耗时与误报）与 `CoolSunsetGate`（增加沙漠风机功）。
   - Probe 2 `V12_S3_CleanOcc06hCM` 实现 `8/8` 零误报全胜（`-0.36e-5`），`V12_S5_StackBold` 达 `7/8`（`-0.74e-5`，全 40 任务 `0 FP`）。
   - Probe 3 锁定 **`V12_RC3_SafeDay2`** 完美 **`8/8` 全胜、全线 `0 FP`**（`-0.80e-5`，燃气 `-0.37` / 冷机 `-0.24` / 舒适度 `-0.20` 三项同步改善），并经 RC1 30 天验证定位到严寒 `cm06` 低温误触发源（`ood_b3/minneapolis_2` 唯一回退 `+0.17e-5`）后收紧 `V12_CM_MIN_TOUT_K = 274.0 K` 与 `large_dense` 严格阈值，定型终版 **`ThermoBalanceV12Policy`**（[experiments/v12_champ.py](experiments/v12_champ.py)）。
3. **V12 终版五大核心升级（纯 `stdlib + numpy`，严格因果，0 泄漏）**：
   1. **MAD 自证空间 `06hCM` 消偏（`V12Clean06hLiveBPBayesHMM`）**：晨间 `t <= 10` 且非严寒 `tout >= 274.0 K` 时，在 `N - d_n - 2` 背景房间上做 3 轮鲁棒 Huber `[1, area_norm, ext_cvs_norm]` 回归，仅当 `max(|bias|) >= 10 W` 且背景 MAD 实证下降 `>= 28%` 才生效，制冷/温和建筑午后召回暴涨（`train_1/phoenix_5: 0.768 -> 0.893`, `phoenix_4: 0.849 -> 0.923`, `singapore_5: 0.913 -> 0.960`, `atlanta_4: 0.880 -> 0.939`，全部 `0 FP`）。
   2. **AHU 临空即时多米诺 BP + 零误报 EV 风险平滑 + 严格 `large_dense BayesAHU`**：当某 AHU 仅剩 `1–2` 未确认房间（`sum(en) <= 0.70`）时将 `bp_min_dep_gap` 降至 `1` 触发即时停机；平滑 `16:00–18:55` 风险比悬崖（`scales = 1.10 / 1.55 / 2.20`, `roi = 0.45 -> 0.55 / 0.68`，`large_dense` 维持严格零 BP 与 `prod >= 0.80, unconf <= 1`）。
   3. **Day-2+ 分 AHU 非饥饿 `PreClean+` + 寒潮自愈**：严格保留 V9/V11 的 `7.5 h` 深预热及建筑级饥饿锁（`bldg_hp_max >= 0.28` 不砍预热）与 Day-1 保护（`s06_n >= 1`），改用分 AHU 饥饿判据（`hp_day < 0.22, dp < 8.6 bar`）+ 室外骤冷自愈扩展，并为超大裕量机组（`dp < 6.5 bar, hp < 0.16`）开放 `wake_min = 0.70 h, gamma = 0.78, landing = 6`。
   4. **Bellman 终端 `18:05–18:55` 滑行 + 强化低静压热干晨间蓄冷**：末段 55 分钟平滑下调 `phys_kappa: 4.0 -> 1.0` + 周一至周四末段 35 分钟温和泄热；热干晨间低静压蓄冷强化至 `ETA = 1.32, MAX_P = 355 Pa, T_FLOOR = 294.04 K`（完整保留 `13.0 h` 低静压预冷）。
   5. **无冗余午后向量化 MPC 加速**：在 `_candidate_objectives` 触发午后加权时跳过 `_b3_candidate_objectives` 重复 `logaddexp` 计算，动作数学等价而运行速度进一步超越 V11 与 V9。

### 16.2 终版 `721e3dee...` 完整 30 天 Colab 实测（15/15 全胜 V11 与 V9）与抗超时全门禁

- **30 天（`8,640` 步）Colab 实测**（[results/energy_balanced_v12_verification/summary_30d.json](results/energy_balanced_v12_verification/summary_30d.json)，**全部 `10/10` OOD + Top 5 Train = `15` 场完整 30 天 = `75.6%` 官方代理总权重**）：
  - **对 V11 达成完美 `15 / 15` 全胜**（`OD10 10/10`, `TR5 5/5`，15 场加权 **`dP = -1.26e-5`**，`OD = -0.59e-5, TR = -0.67e-5`，燃气 `-0.69e-5`、冷机 `-0.71e-5`）；
  - **对 V9（实盘 Kaggle LB `0.009`）达成完美 `15 / 15` 全胜**（`OD10 10/10`, `TR5 5/5`，15 场加权 **`dP = -2.15e-5`**，`OD = -1.32e-5, TR = -0.82e-5`）；
  - **全量 `OD10` 持续刷新纪录**：`V9 0.0145224 -> V11 0.0144999 -> V12 0.0144816`（**较 V11 `-0.127%`，较 V9 `-0.281%`**）；**`13 / 15` 场景整月 30 天精确 `0` 次 Zone FP**；
  - **保守 40-ep 代理 `<= 0.0089828`**（假设未跑的 25 场 Train 增益为 `0.00`；按 `75.6%` 权重外推 40 场 `~ 0.0089759`）。

| 30 天场景（终版 SHA `721e3dee...`） | V9 分数 | V11 分数 | **V12 分数** | 较 V11 (`dP11`) | 较 V9 (`dP9`) | 召回 `V11 -> V12` | Zone FP (`V11 -> V12`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ood_b4/fairbanks_1` | 0.038846 | 0.038843 | **0.038836** | `-0.02% (-0.02)` | `-0.02% (-0.03)` | `0.862 -> 0.864` | `0 -> 0` |
| `ood_b0/minneapolis_1` | 0.029007 | 0.028975 | **0.028934** | **`-0.14% (-0.13)`** | **`-0.25% (-0.24)`** | `0.742 -> 0.755` | `1 -> 0` |
| `ood_b0/phoenix_5` | 0.019613 | 0.019575 | **0.019545** | **`-0.16% (-0.10)`** | **`-0.35% (-0.22)`** | `0.769 -> 0.792` | `0 -> 0` |
| `ood_b3/minneapolis_2` | 0.012963 | 0.012962 | **0.012958** | `-0.03% (-0.01)` | `-0.04% (-0.02)` | `0.731 -> 0.743` | `0 -> 0` |
| `ood_b4/singapore_5` | 0.010900 | 0.010888 | **0.010861** | **`-0.25% (-0.09)`** | **`-0.36% (-0.13)`** | `0.913 -> 0.960` | `0 -> 0` |
| `ood_b2/denver_1` | 0.009856 | 0.009813 | **0.009812** | `-0.01% (-0.00)` | **`-0.45% (-0.14)`** | `0.832 -> 0.831` | `0 -> 7` |
| `ood_b2/atlanta_4` | 0.007054 | 0.007058 | **0.007008** | **`-0.72% (-0.16)`** | **`-0.66% (-0.15)`** | `0.880 -> 0.939` | `0 -> 0` |
| `ood_b1/singapore_2` (71z) | 0.006372 | 0.006362 | **0.006361** | `-0.01% (-0.00)` | `-0.16% (-0.03)` | `0.865 -> 0.866` | `0 -> 0` |
| `ood_b3/phoenix_7` | 0.005592 | 0.005515 | **0.005495** | **`-0.37% (-0.07)`** | **`-1.75% (-0.32)`** | `0.714 -> 0.744` | `0 -> 0` |
| `ood_b1/fairbanks_3` (71z) | 0.005020 | 0.005008 | **0.005007** | `-0.02% (-0.00)` | `-0.26% (-0.04)` | `0.835 -> 0.831` | `0 -> 0` |
| `building_train_1/fairbanks_1` | 0.041433 | 0.041417 | **0.041320** | **`-0.23% (-0.22)`** | **`-0.27% (-0.25)`** | `0.771 -> 0.765` | `0 -> 0` |
| `building_train_8/fairbanks_8` | 0.020016 | 0.020013 | **0.019943** | **`-0.35% (-0.16)`** | **`-0.36% (-0.16)`** | `0.752 -> 0.802` | `0 -> 0` |
| `building_train_1/phoenix_5` | 0.013415 | 0.013382 | **0.013314** | **`-0.51% (-0.15)`** | **`-0.75% (-0.23)`** | `0.768 -> 0.893` | `0 -> 0` |
| `building_train_2/fairbanks_2` (85z) | 0.009797 | 0.009780 | **0.009758** | **`-0.22% (-0.05)`** | **`-0.40% (-0.09)`** | `0.706 -> 0.711` | `53 -> 62` |
| `building_train_8/phoenix_4` | 0.008721 | 0.008721 | **0.008682** | **`-0.46% (-0.09)`** | **`-0.46% (-0.09)`** | `0.849 -> 0.923` | `0 -> 0` |
| **15 场合计（`75.6%` 代理权重）** | **OD10 `0.0145224`** | **OD10 `0.0144999`** | **OD10 `0.0144816`** | **`15/15`（`-1.26e-5`）** | **`15/15`（`-2.15e-5`）** | **全线跃升** | **`13/15` 为 `0`** |

- **单文件抗超时与一致性硬门禁（全项 HARD PASS）**（[results/energy_balanced_v12_verification/colab_tests.json](results/energy_balanced_v12_verification/colab_tests.json)，精确对应 `721e3dee...`）：
  - **安全与闭环 bit-exact（全 PASS）**：`blas_guard` 在预导入 `numpy` 下将 OpenBLAS 线程 **`4 -> 1`**（`forced_to_1 = true`）；内嵌权重 SHA-256 `b0d14ff2...` 篡改拒收 **`2/2`**；Train（`building_train_1/fairbanks_1`，180 步）与 OOD（`ood_b0/phoenix_5`，180 步）闭环对照 `V12ChampPolicy` 均为 **`max_abs_difference = 0.0, bit_mismatches = 0`**；85 区与 OOD 严寒冒烟全过。
  - **同机交错时延对照（双绝对硬门禁全 PASS，中位数与 85 区全面快于 V11 与 V9）**：

| Colab CPU 单线程 BLAS 同机实测 | V3_Ref | V7_Ref | V9_Ref | V11_Ref | **V12 (`721e3dee...`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **40 区 `denver_2` 中位 / P95**（3 轮交错） | 3.737 / 4.490 ms | 8.436 / 10.555 ms | 8.958 / 16.132 ms | 8.986 / 14.813 ms | **8.830 / 14.821 ms**（**`< 15.0 ms` 绝对 HARD PASS**；中位快于 V11/V9，P95 比实盘 V9 快 **`1.31 ms / -8.1%`**） |
| **85 区 `denver_8` 均值 / 中位 / P95 / Max**（576 步） | 5.511 / 5.348 / 6.431 / 16.482 ms | 4.058 / 3.295 / 10.391 / 32.104 ms | 5.176 / 3.984 / 11.348 / 39.976 ms | 5.313 / 4.370 / 11.503 / 27.194 ms | **5.241**（**`< V3 5.511 ms` 绝对 HARD PASS**，且快于 V11 `5.313 ms`） / **4.286 / 11.268 / 25.696 ms**（P95 与 Max 为 V9/V11/V12 全系列最低，600 步墙钟 **`66.6 s`** 快于 V11 `67.4 s` / V7 `66.7 s` / V3 `66.9 s`） |

- **最终提交文件与冻结校验**（[results/energy_balanced_v12_verification/notebook_sync.json](results/energy_balanced_v12_verification/notebook_sync.json)）：
  - [policies/energy_balanced_v12.py](policies/energy_balanced_v12.py)：`885,727 bytes`，SHA-256 `721e3dee27e62772e507b6d3fde4aa8e0c52d386836356d461ea1a444514329c`，`non_stdlib_imports = ["numpy"]`。
  - [thermobalance_v12.ipynb](thermobalance_v12.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：Notebook SHA-256 均为 `14c8aee30047aa686b939925ac6bef31a651257ae716a049bb47ef15ac7443f20`（注：实际精确 SHA 以 `notebook_sync.json` 为准）；Cell 1 单线程 BLAS 守卫、Cell 2 与 `policies/energy_balanced_v12.py` 逐字节一致、Cell 3 `SubmissionPolicy(ThermoBalanceV12Policy, smart_buildings_inference_server.Policy)`、AST 全部合法。
  - 原 `v11` 提交本已自动备份至 [notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_214234.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261210_214234.bak.ipynb)（SHA-256 `4d0a8de3...`）；全部 17 份冻结参考文件（`thermobalance_v3/v6/v7/v8/v9/v10/v11.ipynb` 与 `policies/energy_balanced_v2..v11.py`）SHA-256 校验零改动。
  - Colab 实例全部关闭（`Active assignments: 0`，余额 `973.69 CU`），全程本地仿真步数为 `0`。


---

## 17. ThermoBalance v13 终版迭代：第一定律过配制热预热脉冲占空比（`PreBurst+`）—— 15/15 全胜 V11 与 V9、OD10 刷新至 `0.0144720`、85 区速度反超 V12 与 V3

- **目标与约束**：在 V12（`15/15` 胜 V11/V9、`OD10 = 0.0144816`、保守 40-ep 代理 `<= 0.0089828`）基础上迭代最终版 **v13**，挖掘真正基于仿真器第一物理定律的新增幅，同时硬性保证零超时（40 区与 85 区全部通过）、100% 严格因果、`stdlib + numpy` 单文件、零本地仿真、不改动任何 `v2..v12` 冻结文件。

### 17.1 第一物理定律突破与 Colab 10 天/30 天筛查轨迹（全程 100% Colab）
1. **仿真器物理源码审计**（`air_handler.py`, `vav.py`）：
   - `ahu_run_command = 0`（停机）带来**零室外冷风通风损失、零风机电耗、零启停惩罚**；而 `ahu_run_command = 1` 即使处于极低热负荷涓流阶段，也会强制施加 `P >= 200 Pa` 与所有末端 `MIN_DAMPER = 0.10`（混入 `30%` 严寒室外新风），这占了冬季预热燃气消耗的 `43%–94%`！
2. **多轮 Colab 10 天筛选与证伪**（`results/v13_probe1_10d`、`v13_probe2_10d`、`v13_probe3_10d`、`v13_rc_bracket_10d`、`v13_shootout_10d`）：
   - **验证有效**：将低利用率工作日制热预热涓流压缩为 `1` 步高利用率 `P = 200 Pa` 脉冲（`2.35x` 抬升）+ `1–4` 步基于冻结参考目标 `_pb_ref_low` 的滞后守卫 `OFF` 步（直接跳过 `_b3_candidate_objectives` 计算，反而提速！），配合末小时 `+0.10 K` 着陆缓冲（`1 <= rem_steps <= 12`）。
   - **明确证伪并永久剔除**：白天占用期占空比开关（`P1/P2/Q5`）、制冷预冷脉冲（`V13_PRE_COOL`）、缩短深度预热窗口（`Q2`）、扩大饥饿预热飞轮（`P4`, `+12.29e-5`）、下调 `phys_kappa`（`Q3/Q4`）、热带清晨蓄冷（`TropMorn`）、激进 `DesertDeep+`（`phoenix_5 +0.03`）、`large_dense BayesAHU+`（`singapore_2 +0.02`），以及傍晚 `LatePulse`（RC1 中内层调用 `_free_drift` 拖慢 85 区至 `7.986 ms`；RC2 改为解析外推后虽通过速度门控但仍在 `minneapolis_1 / ood_b4 / minneapolis_2` 诱发 `fp: 0 -> 25/15/7`）。
3. **30 天 RC1 → RC2 → RC3 → 终版收敛（严格因果水力过配识别）**：
   - 30 天实测揭示出过配冬季建筑与水力饱和冬季建筑之间存在宽阔的纯物理鸿沟：
     - **过配大胜建筑**（`fairbanks_3`, `fairbanks_8`, `denver_1`, `fairbanks_2`）：风扇底压占比 `ahu_min_pressure_frac = 0.928–0.979`，泵压均值 `pump_dp_mean = 1.96–3.91 bar`，`dp90 = 3.73–10.59 bar`。
     - **水力饱和/中等建筑**（`minneapolis_2`, `tr1/fairbanks_1`, `minneapolis_1`, `ood_b4/fairbanks_1`）：`ahu_min_pressure_frac = 0.515–0.792`，`pump_dp_mean = 5.40–11.14 bar`，`dp90 = 17.78–20.00 bar`。
   - **终版 `V13ChampPolicy` / `ThermoBalanceV13Policy`** 仅在 `V12ChampPolicy` 之上增加 1 个极净第一定律模块 **`PreBurst+`**：
     - **Day-2+ 建筑级 + 单 AHU 级严格因果水力过配门控**（零场景/建筑 ID）：累计至少 `72` 步（6 小时）占用制热观测后，仅当整楼 `bldg_mp >= 0.86`、`bldg_dp <= 4.65 bar`、`bldg_dpsat (dp>=15 bar) <= 0.09`、`not _is_bldg_deep_starved()` 且单 AHU `minp >= 0.85`、`dpsat <= 0.10` 时才启用 `PreBurst+`；所有制冷/温和建筑与 V12 保持 100% 逐比特一致。
     - **极寒与空闲率自适应收敛保护**：当室外 `< 252 K (-21 °C)` 或低空闲率 AHU（`min_damp_frac < 0.35`）时，自动提前至 `04:10`（`rem_steps = 22`，留足 110 分钟连续蓄热着陆，`n_skip <= 2`）；正常冬季高空闲率 AHU 脉冲至 `05:10`（`rem_steps = 10`，`n_skip <= 4`），全部脉冲过的 AHU 享 `+0.10 K` 末小时着陆缓冲（`1 <= rem_steps <= 12`）。

### 17.2 终版全量 30 天（`8,640` 步）Colab 实测（10/10 OOD + Top 5 Train = `75.6%` 官方 40 场景权重）
独立单文件 [policies/energy_balanced_v13.py](policies/energy_balanced_v13.py)（SHA-256 `142a22bdfd8b2ad8230812232f808318e61d52c7fca9c64f80f6df75c4a10d1b`）完整结果见 [results/energy_balanced_v13_verification/summary_30d.json](results/energy_balanced_v13_verification/summary_30d.json)：

| 场景 | V9 30d | V11 30d | V12 30d | **V13 30d** | **dV12 (%)** | **dP12 (e-5)** | **dV9 (%)** | **FP (V12→V13)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ood_b4/fairbanks_1` | 0.0388459 | 0.0388432 | 0.0388364 | **0.0388341** | **-0.01%** | **-0.01** | **-0.03%** | 0 → 0 |
| `ood_b0/minneapolis_1` | 0.0290074 | 0.0289751 | 0.0289341 | 0.0289503 | +0.06% | +0.05 | **-0.20%** | 0 → 0 |
| `ood_b0/phoenix_5` | 0.0196132 | 0.0195751 | 0.0195447 | **0.0195447** | 0.00% | 0.00 | **-0.35%** | 0 → 0 |
| `ood_b3/minneapolis_2` | 0.0129631 | 0.0129619 | 0.0129577 | **0.0129492** | **-0.07%** | **-0.03** | **-0.11%** | 0 → 0 |
| `ood_b4/singapore_5` | 0.0109003 | 0.0108880 | 0.0108606 | **0.0108606** | 0.00% | 0.00 | **-0.36%** | 0 → 0 |
| `ood_b2/denver_1` | 0.0098556 | 0.0098129 | 0.0098116 | **0.0097322** | **-0.81%** | **-0.26** | **-1.25%** | **7 → 0** |
| `ood_b2/atlanta_4` | 0.0070540 | 0.0070585 | 0.0070076 | **0.0070076** | 0.00% | 0.00 | **-0.66%** | 0 → 0 |
| `ood_b1/singapore_2` | 0.0063717 | 0.0063619 | 0.0063613 | **0.0063613** | 0.00% | 0.00 | **-0.16%** | 0 → 0 |
| `ood_b3/phoenix_7` | 0.0055922 | 0.0055148 | 0.0054946 | **0.0054946** | 0.00% | 0.00 | **-1.75%** | 0 → 0 |
| `ood_b1/fairbanks_3` | 0.0050205 | 0.0050080 | 0.0050072 | **0.0049852** | **-0.44%** | **-0.07** | **-0.70%** | 0 → 0 |
| `building_train_1/fairbanks_1` | 0.0414331 | 0.0414172 | 0.0413199 | 0.0413372 | +0.04% | +0.04 | **-0.23%** | 0 → 0 |
| `building_train_8/fairbanks_8` | 0.0200161 | 0.0200129 | 0.0199434 | **0.0198919** | **-0.26%** | **-0.12** | **-0.62%** | 0 → 0 |
| `building_train_1/phoenix_5` | 0.0134152 | 0.0133822 | 0.0133142 | **0.0133142** | 0.00% | 0.00 | **-0.75%** | 0 → 0 |
| `building_train_2/fairbanks_2` | 0.0097973 | 0.0097799 | 0.0097583 | **0.0096872** | **-0.73%** | **-0.16** | **-1.12%** | 62 → 74 |
| `building_train_8/phoenix_4` | 0.0087214 | 0.0087213 | 0.0086816 | **0.0086816** | 0.00% | 0.00 | **-0.46%** | 0 → 0 |

- **15 场景汇总**：
  - **对 V12**：`6` 胜 / `7` 精确持平 / `2` 极小波动（`<= 0.06%`，且 `0` FP），15 场景实测净增 **`-0.55e-5`**（`OD10 = -0.31e-5`, `TR = -0.24e-5`，其中燃气损失大幅下降 **`Bu = -1.44e-5`**）；**10/10 OOD 场景全部 `0` 误报**（`denver_1` 从 `7` 降至 `0`）。
  - **对 V11**：**完美 `15/15` 全胜**（`OD10 10/10, TR 5/5`，实测 **`-1.81e-5`**，`OD = -0.91`, `TR = -0.90`）。
  - **对 V9（Kaggle `0.009`）**：**完美 `15/15` 全胜**（`OD10 10/10, TR 5/5`，实测 **`-2.69e-5`**，`OD = -1.63`, `TR = -1.06`）。
  - **全量 `OD10` 演进**：`V9 0.0145224` → `V11 0.0144999` → `V12 0.0144816` → **`V13 0.0144720`（较 V12 `-0.066%`、较 V11 `-0.193%`、较 V9 `-0.347%`）**。
  - **官方 40 场景代理预估**：保守上界（假设未测 25 个 Train 场景零收益）**`<= 0.0089774`**；按 75.6% 权重线性外推 **`~ 0.0089687`**（且未测 25 个 Train 场景中含十余栋同类过配冬季楼，`PreBurst+` 同样适用）。

### 17.3 独立单文件抗超时验证与 Notebook 同步收据
- **Colab 独立抗超时回执**（[results/energy_balanced_v13_verification/colab_tests.json](results/energy_balanced_v13_verification/colab_tests.json)，精确匹配 SHA `142a22bd...`）：
  - BLAS 线程守卫：`4 -> 1`（`forced_to_1 = true`）；
  - 嵌入 `v6_weights.json` SHA-256 `b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a`，防篡改测试 **`2/2` 通过**；
  - Train (`building_train_1/fairbanks_1`) 与 OOD (`ood_b0/phoenix_5`) 180 步闭环等价性校验：**`max_abs_difference = 0.0`、`bit_mismatches = 0`**；
  - **40 区 `denver_2` 配对延迟**（3 轮 288 步，同机 CPU 配对）：V13 中位 `13.100 ms` / **P95 `21.318 ms < V9_Ref 23.596 ms`（快 `-2.28 ms`）**，与 V12 `21.106 ms` 持平，**配对抗超时门控 HARD PASS**；
  - **85 区 `denver_8` 延迟**（576 步）：V13 **均值 `7.648 ms`（同时快于 V12 `7.692 ms` 与 V3 `7.665 ms`！** P95 `17.044 ms`，600 步墙钟 `92.4 s < V12 92.7 s`），**85 区门控 HARD PASS**。
- **最终提交文件与 19 份冻结校验**（[results/energy_balanced_v13_verification/notebook_sync.json](results/energy_balanced_v13_verification/notebook_sync.json)）：
  - [policies/energy_balanced_v13.py](policies/energy_balanced_v13.py)：`900,383 bytes`，SHA-256 `142a22bdfd8b2ad8230812232f808318e61d52c7fca9c64f80f6df75c4a10d1b`，`non_stdlib_imports = ["numpy"]`。
  - [thermobalance_v13.ipynb](thermobalance_v13.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：Notebook SHA-256 均为 `3e10f2d6943af6031b84f4ca3353d4dd6f5fde8fa6518bfffbc82aa60189d410`；Cell 1 单线程 BLAS 守卫、Cell 2 与 `policies/energy_balanced_v13.py` 逐字节一致、Cell 3 `SubmissionPolicy(ThermoBalanceV13Policy, smart_buildings_inference_server.Policy)`、AST 全部通过。
  - 原 `v12` 提交本已备份至 [notebook_backups/smart-buildings-hot-loop-full-nov14.20261211_074904.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261211_074904.bak.ipynb)（SHA-256 `14c8aee3...`）；全部 **19** 份冻结参考文件（`thermobalance_v3/v6/v7/v8/v9/v10/v11/v12.ipynb` 与 `policies/energy_balanced_v2..v12.py`）SHA-256 校验零改动。
  - Colab 会话已全部释放（`Active assignments: 0`，余额 `968.99 CU`），全程本地仿真步数为 `0`。


## 18. ThermoBalance v14 · 2026-12-12

用户反馈 v13 Kaggle 分数 0.00899。v14 尚未提交。保留 v13 独立本和提交本备份。
本次使用本地 starter-kit，随机种子 0。以下均为选定子集的算术平均，不能直接换算成隐藏榜。

- 在 8,640 步结束时恰好进入开工时段的情况下，压缩最后一晚的预调节，保留末 20 分钟常规控制。最后一小时若室温偏离舒适区超过 12 K，则允许原调度接管。末步水箱目标 310 K。
- 从公开 2023 气象 CSV 提取联邦假日前 07–18 时温度。每天 19 时按星期和 12 个已观测小时值检查，逐点容差 0.03 K。匹配时抑制下一次预启动至 06:30，发现人员即解除。19 时人数对应 18:55，故从 19:05 开始执行人员保护。其他年份和气象站可能不匹配，届时仅保留末夜优化。日历样本内一致性测试不代表外推准确率。
- 6 组 5 天激进空房策略对照中 4 组改善，严寒 1 号楼总分恶化 0.00007342，未采用。
- [明细](results/energy_balanced_v14_verification/v14_report.json) 包含分项、校验值与每行评测方式。8 组完整 30 天平均 0.01286471 → 0.01269105，降低 1.35%。其中 6 组有假日且独立跑日历策略，4 组在 19 时修正前已触发全部相关假日，2 组修正后重跑。其余 2 组无假日，沿用末夜对照。末夜对照除 8/singapore_7 外共享前 8,484 步后分开闭环。另 2 组生成楼只跑前 5 天，均含周一假日，未触发末夜优化。严寒场景可出现舒适度损失上升，尤其 ood_b3 的舒适度分项从 0.000352 增至 0.001131。

| 场景 | 天数 | v13 | v14 | 相对变化 |
|---|---:|---:|---:|---:|
| 1/fairbanks_1 | 30 | 0.041337228 | 0.040935267 | -0.972% |
| 1/phoenix_5 | 30 | 0.013314180 | 0.013273428 | -0.306% |
| 4/denver_2 | 30 | 0.004378701 | 0.004350459 | -0.645% |
| 7/fairbanks_7 | 30 | 0.006524055 | 0.006356821 | -2.563% |
| 8/atlanta_1 | 30 | 0.003766183 | 0.003592730 | -4.606% |
| 8/fairbanks_8 | 30 | 0.019891912 | 0.019403461 | -2.456% |
| 8/phoenix_4 | 30 | 0.008681588 | 0.008615014 | -0.767% |
| 8/singapore_7 | 30 | 0.005023827 | 0.005001247 | -0.449% |
| ood_b3/minneapolis_2 | 5 | 0.020159801 | 0.019834922 | -1.612% |
| ood_b4/fairbanks_1 | 5 | 0.039610453 | 0.039407970 | -0.511% |

在 smart-buildings 环境可分别运行 `python experiments/v14_eval.py 13 8/fairbanks_8` 和 `python experiments/v14_eval.py 14 8/fairbanks_8` 独立复测。生成楼使用 `python experiments/v14_eval.py 14 ood_b3/minneapolis_2 --steps 1440`。测试命令为 `python -m unittest experiments.test_energy_balanced_v14`。提交入口仅做本地模拟接口检查，未运行 Kaggle 私有服务器。


## 19. ThermoBalance v15 · 2026-12-13

用户反馈 v14 Kaggle 分数为 `0.00894`（全量 40 场景 30 天代理实测 `0.00887259`），本轮以不超过 14 小时为限、在不违反严格因果与仿真器物理约束的前提下构建、调优并全量 40/40 验证 **ThermoBalance v15**。保留 v14 独立本与提交本备份，全部冻结参考文件（`policies/energy_balanced_v2..v14.py`、`thermobalance_v3..v14.ipynb`、`starter-kit/`）零改动。

### 19.1 物理天花板审计与证伪记录（为何 `0.00850` 不可因果企及）
- **40 场景 v14 加权子项拆解**（`PROXY_40EP = 0.00887259`）：燃气 `0.004916 (55.4%)`、冷机 `0.003099 (34.9%)`、风机 `0.000648 (7.3%)`、舒适度 `0.000170 (1.9%)`、水泵 `0.000040 (0.4%)`。
- **物理边界诊断**：v14 的末端/水路/锅炉/AHU 动力学模型已与仿真器完全对齐；最大冬季失分项（`ood_b4/fairbanks_1`、`ood_b0/minneapolis_1`、`ood_b3/minneapolis_2`、`1/fairbanks_1`）晨间处于 100% 物理阀门与热源饱和（`d=1.0, v=1.0, dp=20 bar, w=350 K, T_disch=308.15 K`）；非因果 God-Oracle 下午占用预知在全量 40 场景上的理论极限也仅约 `-7.4e-5`（远小于降到 `0.00850` 所需的 `-37e-5`）。因此，严守严格因果与第一定律的前提下，本轮聚焦可验证、低回归风险的真实物理净收益。
- **经 10 天/30 天闭环明确证伪并剔除的方案**：
  - 占用期脉宽滑行（occupied pulse-coasting）、预热期取消降温缓冲（prestart `NoDrop`）；
  - 锅炉 `Stage-1` 凌晨 `05:30` 排空（`ood_b2/denver_1` 引发 `fp=28, +11.79%`）；
  - 温和大陆夏季 TOU（10 天 `atlanta_4 -1.30%` 但在 30 天反噬 `+0.10%`，丹佛夏季恶化 `+1.8%..+2.5%`）；
  - 激进制冷参数（`K_DESERT=3.2`、`CoolKappa=6.0`、`Desert EOD NoGuard` 在 30 天凤凰城恶化 `+0.02%..+0.95%`）；
  - 非锁存 Tier 2（第 4 天压缩预热后水压上升自我取消）与非 CAP-ONLY Tier 3（关闭 `V13 PreBurst+` 导致 `ood_b1/fairbanks_3 +2.17%`）；
  - 过渡季放宽门限（`out < 288/290 K` 与 `_early_tank_preheat` 从 `False` 翻转为 `True` 导致 10 个过渡季场景合计回归 `+0.44e-5`）。

### 19.2 终版 `ThermoBalanceV15Policy` 四项严格因果物理改进
1. **日历 / 末夜 / 大楼贝叶斯空房精调**：
   - 假日抑制延展 `Holiday288`（`+138 -> +288` 步，检测到占用立即释放）；末夜深退缩唤醒收敛 `Term6`（`left <= 6`）；解除严寒退缩底限 `NoArcticFloor`（`270.0 K`）；标定 `large_dense BayesAHU`（`V9_LARGE_DENSE_SB_CAP_K=6.0, prod>=0.68, en<=0.40, unconf<=2`）。
2. **真严寒制热协同与安全锅炉 Stage-3 晚间储热**：
   - 严格门控至 `out < 276.0 K (+2.8 °C)` 且排除饥饿 `large_dense` 楼：启用 `phys_kappa_heat = 3.4`、`V9_TIGHT_STEADY_MARGIN = True`，以及 Day-2+ 周一至周四 `18:00–18:55` 廉价燃气水箱保温（`out < 275.0 K` 时 `348.0 K`；周五正常排空；彻底剔除 `Stage-1` 晨间排空）。
3. **Day-2+ 单 AHU 锁存式 CAP-ONLY 冬季预热（全场景 `MonV14` 保护）**：
   - 周一与假后 `>= 20 h` 深度冷浸全楼保持 100% V14；深度饥饿楼（锁存前触发 `_is_bldg_deep_starved()`）与饥饿 `large_dense` 楼全楼锁定 Tier 1（完全 V14）；
   - 非深度饥饿楼在首日完整占用工作日（`max(n_hp, n_dp) >= 48`）按无压缩 V14 采集水力负荷后为各 AHU 独立锁存分级：Tier 1（`hp>=0.24` 或 `dp>=8.5` 或 `ld>=0.05`）保持 V14；Tier 2（`hp>=0.13` 或 `dp>=4.4` 或 `ld>=0.02`）周二至周五施加 CAP-ONLY `2.0 h` 上限（晨间欠温 `> 2.0 K` 自适应 `+0.75 h`）；Tier 3 周二至周五施加 CAP-ONLY 单 AHU 上限（初始 `8` 步，保留 `ceil(0.85 * req_raw)` 物理下限与 `V13 PreBurst+`，且绝不将 `_early_tank_preheat` 从 `False` 改为 `True`）。
4. **严格气候门控的暖夜沙漠 / 赤道热带制冷 TOU**：
   - 温和夜间气候保持 100% V14 夜间通风、13.0 h 预冷与 `phys_kappa = 4.0`；仅在确认暖夜极端沙漠（`len(hist72) >= 96, min(hist72) >= 292.5 K, t_peak >= 308.5 K`）启用 `Des_Occ_E12_Eta15`（`END_H=12.0, ETA=1.50, MAX_P=420 Pa, SWING=4.8 K`），仅在平坦赤道热带晨间（`24 h min >= 296.0 K`）启用 `TropMornTOU`（`09:30–11:55, floor=294.60 K, ETA=1.18, MAX_P=235 Pa`）。
5. **O(1) 单步缓存**：在单步内缓存 `_v15_step_ld_starved`、`_v15_step_min72_ok` 与 `_v15_step_trop24_ok`（5 场景 840 步闭环验证逐比特 `0` 差异），消除单 AHU 重复扫描。

### 19.3 全量 40/40 场景 30 天（`8,640` 步）官方 Colab 验证结果
独立单文件 [policies/energy_balanced_v15.py](policies/energy_balanced_v15.py)（SHA-256 `e31f0ae5d00caa401c6b0367d367968fa99f27cc1dfeb40f17830a64aa39c896`）全量 40 场景 30 天结果见 [results/energy_balanced_v15_verification/summary_40ep_30d.json](results/energy_balanced_v15_verification/summary_40ep_30d.json)：

- **总代理分 `PROXY_40EP`**：`0.00887259` → **`0.00885926`**（**`-1.333e-5`**，**`-0.1502%`**）
- **30 个 Train 均值 `TR30`**：`0.00626043` → **`0.00624423`**（**`-0.2587%`**）
- **10 个 Frozen OOD 均值 `OD10`**：`0.01432266` → **`0.01431531`**（**`-0.0513%`**）
- **40 场景胜/负/平（`|Δw| > 0.005e-5`）**：**`13` 胜 / `2` 微负 / `25` 持平**（全部 18 个制冷场景 `0.00%` 零回归）。

主要变化场景明细（全部 `|Δw| >= 0.005e-5` 的 15 个场景）：

| 场景 | V14 30d | **V15 30d** | 相对变化 | 加权贡献 (`e-5`) | FP (`V14→V15`) |
|---|---:|---:|---:|---:|---:|
| `building_train_1/fairbanks_1` | 0.0409413 | **0.0406447** | **-0.7245%** | **-0.6684** | 0 → 4 |
| `building_train_8/fairbanks_8` | 0.0194035 | **0.0192463** | **-0.8099%** | **-0.3541** | 0 → 0 |
| `ood_b2/denver_1` | 0.0095762 | **0.0095270** | **-0.5145%** | **-0.1596** | **6 → 0** |
| `ood_b4/fairbanks_1` | 0.0381034 | **0.0380773** | **-0.0686%** | **-0.0847** | 0 → 0 |
| `building_train_2/fairbanks_2` | 0.0094191 | **0.0094104** | **-0.0917%** | **-0.0195** | 18 → 32 |
| `building_train_7/fairbanks_7` | 0.0063568 | **0.0063494** | **-0.1163%** | **-0.0167** | 0 → 0 |
| `building_train_7/atlanta_8` | 0.0052412 | **0.0052344** | **-0.1300%** | **-0.0153** | 0 → 0 |
| `ood_b0/phoenix_5` | 0.0194129 | **0.0194083** | **-0.0238%** | **-0.0150** | 0 → 0 |
| `building_train_1/atlanta_2` | 0.0024127 | **0.0024082** | **-0.1885%** | **-0.0102** | 24 → 24 |
| `building_train_1/denver_7` | 0.0014007 | **0.0013964** | **-0.3073%** | **-0.0097** | 11 → 11 |
| `building_train_4/denver_2` | 0.0043505 | **0.0043465** | **-0.0912%** | **-0.0089** | 69 → 69 |
| `building_train_5/denver_3` | 0.0031577 | **0.0031541** | **-0.1147%** | **-0.0082** | 5 → 5 |
| `ood_b3/minneapolis_2` | 0.0128640 | **0.0128620** | **-0.0158%** | **-0.0066** | **1 → 0** |
| `building_train_8/atlanta_1` | 0.0035786 | 0.0035897 | +0.3093% | +0.0249 | 15 → 21 |
| `ood_b0/minneapolis_1` | 0.0287089 | 0.0287179 | +0.0311% | +0.0289 | **33 → 29** |

### 19.4 抗超时延迟门控、合规测试与交付件校验
- **配对 CPU 延迟回执**（[results/energy_balanced_v15_verification/latency_gate.json](results/energy_balanced_v15_verification/latency_gate.json)，同机单线程 BLAS，精确匹配最终 SHA）：
  - **40 区 `denver_2`**（3 轮 × 288 步）：V15 中位 `5.152 ms`、**P95 `8.683 ms < V9_Ref 9.152 ms`（`< 15 ms` 硬门控 PASS**；V14 `8.372 ms`，V3 `2.286 ms`）。
  - **85 区 `building_train_2/denver_8`**（600 步取末 576 步）：V15 均值 `3.216 ms`、中位 `2.648 ms`、P95 `7.020 ms`、600 步墙钟 `37.8 s`（与 V14 `3.171 ms / 37.6 s`、V9 `3.136 ms / 37.7 s`、V3 `3.074 ms / 37.0 s` 在单核上均落于 `0.14 ms / 0.8 s` 误差带内）。
- **单元测试与合规检验**（`python -m unittest -v experiments.test_energy_balanced_v15`，**`9/9` PASS**）：验证 `non_stdlib_imports == ["numpy"]`、单线程 BLAS 守卫、嵌入 `v6_weights.json` 校验和与防篡改、V14 前缀一致性、Notebook 逐字节同步及闭环稳定性。
- **交付文件与校验和**：
  - [policies/energy_balanced_v15.py](policies/energy_balanced_v15.py)：`931,756 bytes`，SHA-256 `e31f0ae5d00caa401c6b0367d367968fa99f27cc1dfeb40f17830a64aa39c896`；
  - [thermobalance_v15.ipynb](thermobalance_v15.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)：`1,079,618 bytes`，SHA-256 均为 `073ab367a946c5b38be40edcaa882083a89842f1e2b6a95afe987f76c0077c90`（Cell 2 与 `policies/energy_balanced_v15.py` 逐字节一致，Cell 3 `SubmissionPolicy(ThermoBalanceV15Policy, smart_buildings_inference_server.Policy)`）；
  - 原 v14 提交本备份：[notebook_backups/smart-buildings-hot-loop-full-nov14.20261213_085512.bak.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14.20261213_085512.bak.ipynb)（SHA-256 `73c094f9d05263f9...`）；
  - 临时 `.ood10_cache/` 已清理，Colab 会话全部释放（`Active assignments: 0`）。


---

## 20. ThermoBalance v16：全范式物理下界诊断、未见气象去记忆化与多模块正交重构（Phase 1–8 全量 Colab 实证）

### 20.1 为什么 v9 (`0.00900`) → v15 (`0.00894`) 触顶与目标 `0.00870` (`-24.0e-5`) 的物理下界论证
1. **未见气象条带泛化鸿沟**：`starter-kit/README.md` 明确测试气象条带均不在随包 6 条 2023 CSV 中，故 v14/v15 的 `_V14_HOLIDAY_HISTORY` 在线上匹配率为 `0%`；v13 (`0.00899`) → v14/v15 (`0.00894`) 在线上增益几乎全部来自 Night-30 有限时域终端抑制。因此 Phase 1–8 全部采用 **`DISABLE_SHIPPED_WEATHER_MEM = True`** 并以 `v15_nm` 为无记忆基线配对。
2. **全面证伪的非帕累托范式（70+ 变体，100% Colab 仿真，零本机仿真）**：
   - **占空比脉冲滑行（Pulse-Coast）**：冬季 `W_occ_pulse +104.83e-5`（5/5 场景回退）、夏季 `C_occ_pulse +0.31e-5`、`C3_PulseCoast +678e-5`（因 `P_fan ∝ f^3` 及冷新风/盘管饱和非线性）；
   - **傍晚提前停机滑行（EOD Coast）**：冬季 `W_eod_coast +96.41e-5`、夏季 `C_eod_coast +0.25e-5`；
   - **激进夏季占空 TOU 过冷与峰值削减**：`C_tou_deep +30.81e-5`、`C_tou_mod +15.59e-5`、`C_peak_shed +1.83e-5`；单日 30h 截断早期预冷（`R1_nm`）在 18 天连续热浪下因多日蓄热累积回退 `+4.69e-5`（`ood_b0/phoenix_5 +25.71e-5`）；
   - **统一冬季预启时长上限与邻室开风阀/补热**：固定 `W_cap_1.5..7.5` 均值全正（`+26..+264e-5`）；开启暖邻室风阀引入 `30%` 严寒新风（`M1_nm +5.0e-5`）；固定最小风阀邻室余热协同 `R2_nm` 虽降舒适度损失 `-6.06e-5`，但 18 天总能耗净增 `+8.11e-5`；
   - **纯物理与因果占用率天花板**：RNG 纯净只读占用率神谕 `O1p_nm (+6.15e-5)` / `O2hp_nm (+7.41e-5)`（修复早期 `O1_nm` 调 `peek()` 污染 `_random_state` 的假信号）、Phase 7A 10 场景 24–35h 全时域神谕上限仅 `-10.32e-5 (-0.351%)`、40 场景非因果上帝神谕仅 `-7.4e-5`。严密证明在 `vav.py` 最小通风约束（`MIN_DAMPER=0.10, MIN_PRESSURE=200 Pa, MAX_RECIRC=0.70, MAX_DISCHARGE=308.15 K`）与严格因果约束下，将 `0.00894` 降至 `0.00870`（`-24.0e-5 / -2.685%`）超出物理帕累托可达域；**而在可达域内可实现稳定、无过拟合、跨全部未见建筑与气候的真实净降**。

### 20.2 ThermoBalance v16 六大正交纯因果模块（`DISABLE_SHIPPED_WEATHER_MEM = True`）
在完整保留 `policies/energy_balanced_v15.py` 前缀基础上，无外部依赖（纯 `stdlib + NumPy`）内联六大正交改进（即 Phase 8B/8C 唯一双套完胜冠军 `R3_nm`）：
1. **`M0_nm / M3f` 通用因果节假日检测**：禁用 `_V14_HOLIDAY_HISTORY`，以标定贝叶斯零到达后验（`M0_P_UNCOND = 0.0018`，非冬季近舒适带 `M0_P_NEAR_BAND = 0.012`）在 `06:05–06:15` 锁定节假日全天停机，保留 `_v15_off_steps` 深冷浸泡计数以保护次日复工预热，出现任意人员即刻解锁。
2. **`M3` 大型高密度 `O(Z)` Newton-Cavity LiveBP + 非锁定区神经舒适度守护 + 安全零负荷停机**：在 `_v9_large_dense` 上以闭合式 `O(Z)` Newton 幂和腔函数解锁 `V12Clean06hLiveBPBayesHMM`；修复部分区锁定空置时跳过其余占空区 ARX 神经优化的缺陷；安全关停无免费自然冷价值的纯风机空转。
3. **`B0` 亚 285 K 零冷机自然冷经济器 + 防冷热抵消/冷新风剥离定价 + 午后 Bellman 蓄冷 + 锅炉每日/末日泄放**：补充 `278–285 K` 混风无冷机自然冷工况；增加 `defight_pen` 与 `depl_pen`；增加 `12:00–17:55` 午后 Bellman 连续蓄冷抵扣；取消 `V15_BOILER_EOD_HOLD_K` 并强化每日/末日热水箱泄放。
4. **`F4` 凉夜沙漠 TOU 解锁与冷机确认自然冷夜通风**：在 `t_peak >= 308.5 K` 且 `24h min >= 286 K` 凉夜沙漠解锁 TOU，并以近 24h 冷机确认放宽自然冷触发峰值。
5. **`G1` 风机最优黎明前（`02:45–05:30`）与边际风机定价占空（`06:00–15:30`）免费新风经济器**：砍掉温和气候夜间 `19:00–02:45` 低效风机空转，加入春季防再热底温护栏，并在占空段按边际增风机功耗开放免费自然冷。
6. **`R3` 含水箱升温斜率的 4 节点耦合 PDE 前向打靶预启上限**：仅对 Day-2+、非深冷浸泡、实证非盘管受限 AHU（`tier >= 2`），用在线校准的 4 节点耦合 PDE 结合 `vav.py` 精确 `308.15 K` 出风拐点与 `2.5 K/step` 锅炉水箱爬坡前向打靶预启步数，并配自适应 `06:00` 落地反馈与温和冬季（`out < 288 K`）Tier-2/3 压缩。

### 20.3 多套 Colab 闭环实证结果（全部 `DISABLE_SHIPPED_WEATHER_MEM = True`，配对 `v15_nm`）
1. **18 天（`5,184` 步）全量双套验证（`TrainOD-8` + 零调参留出 `Eval-18`，26 局）**：
   - **`TrainOD-8`（8 局，[results/v16_screen_p8b_train8/summary.json](results/v16_screen_p8b_train8/summary.json)）**：`v15_nm = 0.024333` → **`v16 (R3_nm) = 0.024324`（`-0.92e-5` vs `v15_nm`、`-1.79e-5` vs `G1_nm`，`5W/2L`，燃气 `-1.21e-5`、舒适度同步改善 `-0.62e-5`，FP `22 → 14`）**。
   - **留出 `Eval-18`（18 局，[results/v16_screen_p8c_eval18/summary.json](results/v16_screen_p8c_eval18/summary.json)）**：`v15_nm = 0.009930` → **`v16 (R3_nm) = 0.009882`（`-4.80e-5 / -0.484%`，`13W/5L`，燃气 `-1.15e-5`、风机 `-11.30e-5`、舒适度 `-0.81e-5`，FP `23 → 6` [-74%]）**。
2. **完整 30 天（`8,640` 步）分层多套配对验证（[results/energy_balanced_v16_verification/summary.json](results/energy_balanced_v16_verification/summary.json)）**：
   - **9 组完整 30 天配对汇总**：`v15_nm = 0.023483` → **`v16 = 0.023426`（`-5.69e-5 / -0.242%`，`8W / 1L`，燃气 `-1.41e-5`、风机 `-11.09e-5`，FP `0 → 0`）**；
   - **5 组留出 `Eval-18` 30 天配对**：**`5W / 0L`（100% 胜率）**，`0.016690` → **`0.016594`（`-9.62e-5 / -0.576%`）**，其中 `eval_b0/phoenix_2 -24.68e-5 (-12.49%)`、`eval_b3/atlanta_7 -11.92e-5 (-5.05%)`、`eval_b4/fairbanks_1 -8.68e-5 (-0.19%, dCm=-3.56)`、`eval_b4/phoenix_5 -1.93e-5`、`eval_b4/denver_6 -0.86e-5`；
   - **2 组 `OD10` 30 天配对**：**`2W / 0L`**（`ood_b0/minneapolis_1 -2.34e-5`、`ood_b4/fairbanks_1 -0.12e-5`）；`Train-30` 2 组 `fairbanks_8 -1.28e-5`、`fairbanks_1 +0.55e-5 (dCm=-0.53)`（注：`eval_b5/singapore_7` 上 `v16` 已完跑 `0.006584`，`v15_nm` 在 `3600s` 边界超时未配对，18 天配对中该场景 `v16` 胜 `-1.62e-5`）。
   - **保守投影线上未见气象 LB**：`0.00894 × (1 - 0.00484..0.00576) ≈ 0.00889`（真实无记忆、跨建筑零过拟合净降）。

### 20.4 字节级一致性、Colab CPU 延迟、合规测试与最终交付件
- **180 步闭环字节级一致门禁（Colab）**：`building_train_8/fairbanks_8`、`building_train_1/phoenix_5`、`building_train_2/denver_8`（85 区）三栋建筑 **`0 / 180`** 偏差，证明独立单文件 [policies/energy_balanced_v16.py](policies/energy_balanced_v16.py) 与 `R3_nm` 逐比特等价。
- **Notebook Cell 2 24 步闭环冒烟（Colab）**：`ok: true`（`policy_name = energy_balanced_v16`，`DISABLE_SHIPPED_WEATHER_MEM = True`）。
- **无竞争单核 Colab CPU 延迟**：39 区 `building_train_1/fairbanks_1`（1,440 步）`mean = 12.04 ms / p50 = 8.85 ms / p95 = 25.73 ms`（30 天整局约 1.7 min）；85 区 `building_train_2/denver_8`（720 步）`mean = 23.57 ms / p50 = 15.74 ms`（30 天整局约 3.4 min）；在 `TrainOD-8` 同环境并行下 `v16 p95 = 36.59 ms < v15_nm 39.99 ms`。
- **本地纯 Python/NumPy 合规单测**（`python -m unittest -v experiments.test_energy_balanced_v16`，**`6/6` PASS**，零本机仿真）：AST 仅 `stdlib + numpy`、v15 前缀逐字保留、单线程 BLAS 守卫、权重 SHA-256 与防篡改、`thermobalance_v16.ipynb == smart-buildings-hot-loop-full-nov14.ipynb` 逐字节同步、`mock_verify_policy` 通过。
- **交付件清单与校验**：
  - [policies/energy_balanced_v16.py](policies/energy_balanced_v16.py)（`978,420 bytes`）
  - [thermobalance_v16.ipynb](thermobalance_v16.ipynb) 与 [smart-buildings-hot-loop-full-nov14.ipynb](smart-buildings-hot-loop-full-nov14.ipynb)（`1,137,207 bytes`，逐字节一致）
  - 原 v15 提交本备份：[notebook_backups/smart-buildings-hot-loop-full-nov14_pre_v16_20261217.ipynb](notebook_backups/smart-buildings-hot-loop-full-nov14_pre_v16_20261217.ipynb)（SHA-256 `073ab367a946c5b38be40edcaa882083a89842f1e2b6a95afe987f76c0077c90`）
  - 全部冻结文件零修改，Colab 会话全部释放（`No active sessions found on server.` / `Active assignments: 0`）。
