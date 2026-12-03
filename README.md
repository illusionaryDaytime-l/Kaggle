# Smart Buildings 竞赛本地开发与 Colab 云端评测工作流

本项目用于 **NeurIPS 2026 Smart Buildings Foundation Model Competition**（Kaggle 竞赛）的策略研发、Google Colab 多核并行评测、本地打分分析与最终 Notebook 自动回填提交。

---

## 1. 竞赛背景与评估指标

### 任务简介
开发一个**通用暖通空调（HVAC）控制策略**，在不同结构布局的商业建筑与不同气候条件下，实时决策：
- **离散动作（`discrete_action`，形状 `K+1`，取值 `{0, 1}`）**：各空气处理机组（AHU）和热水循环泵的启停。
- **连续动作（`continuous_action`，形状 `3K+2+2V`，归一化到 `[-1, 1]`）**：
  - 每台 AHU：送风温度、静压、回风比例
  - 热水系统：供水温度、水泵压差
  - 每个 VAV 末端风箱（区域）：风阀开度、再热阀开度

> 建筑的 AHU 数量 `K` 和区域数量 `V` 因建筑而异，策略必须通过初始化时传入的 `building_meta_data` 动态读取动作与观测索引，不能硬编码维度。

### 排行榜评估指标
- 官方训练集包含 **6 栋建筑 × 5 种气候 = 30 个场景**，每个场景为 **30 天 = 8,640 步**（每步 5 分钟）。
- 每步奖励由 **人员舒适度（0.6）**、**能耗成本（0.2）** 和 **碳排放（0.2）** 惩罚加权构成，恒为非正数。
- 排行榜核心分数为 30 个场景平均每步奖励绝对值的均值（**越低越好**，理想值 `0`）：
  $$\text{score} = \frac{1}{30}\sum_{i=1}^{30} \left|\frac{\text{total\_reward}_i}{8640}\right|$$

---

## 2. 目录结构

```text
/Users/l/Downloads/Kaggle/
├── README.md                                # 本说明文档
├── smart-buildings-hot-loop-full-nov14.ipynb # Kaggle 最终提交 Notebook（4 个 Cell）
├── starter-kit/                             # 官方仿真器、30 个训练场景与本地打分脚本
│   ├── smart_buildings/                     # 仿真环境、官方 baseline 与 evaluate.py
│   ├── score_leaderboard.py                 # 本地排行榜打分工具
│   ├── baseline_returns.json                # 4 个官方参考 baseline 的 8640 步基准回报
│   └── pyproject.toml                       # Kaggle 镜像对齐的依赖清单
├── policies/                                # 本地迭代维护的独立策略代码（单文件自包含）
│   └── hot_loop_base.py                     # 从提交 Notebook Cell 2 提取的基线策略
├── colab_tools/                             # 本地 <-> Colab 自动化评测与 Notebook 同步工具
│   ├── run_colab_eval.py                    # 一键调度脚本（建会话/同步/并行跑/拉回/打分/停机）
│   ├── remote_eval.py                       # 在 Colab 端多进程并行运行仿真器的执行脚本
│   └── notebook_sync.py                     # Notebook Cell 2/3 提取与校验回填脚本
├── results/                                 # 从 Colab 拉回的各次实验评测结果
│   └── smoke_test/                          # 已跑通的 2 场景冒烟测试结果示例
└── notebook_backups/                        # 覆盖写入提交 Notebook 时自动生成的历史备份
```

---

## 3. 环境与 Colab 算力说明

### 本地虚拟环境
项目使用 conda 环境 `smart-buildings`（Python 3.12），已安装 `smart-buildings-competition` 及官方命令行工具 `google-colab-cli`：

```bash
conda activate smart-buildings
cd /Users/l/Downloads/Kaggle

# 查看 Google AI Ultra 账号下的 Colab 计算单元余额与活跃会话
colab usage
```

> 若登录态失效，重新运行 `colab usage` 即可唤起浏览器完成 OAuth 授权（需使用开通 Google AI Ultra 会员的 Google 账号，且终端可访问 Google）。

### 硬件选型建议（省算力）
- **规则 / 解析控制 / 物理优化 / 超参调优（默认推荐）**：`smart_buildings` 仿真器基于 NumPy + Numba（纯 CPU），GPU 对仿真本身没有加速。脚本默认申请 **Colab 高内存多核 CPU（`--high-mem`，实测 8 核）**，开启多进程并行跑 30 个场景速度更快，且计算单元消耗极低。
- **PyTorch 神经网络 / RL 训练**：如后续需要 GPU 训练，只需在命令中添加 `--gpu L4` 或 `--gpu A100`。

---

## 4. 标准开发与提交闭环

推荐遵循 **「本地改 `.py` → Colab 并行测 → 本地打分分析 → 一键回填 `.ipynb`」** 的工作流，避免直接在 Notebook 里手工粘贴改代码。

### 第 1 步：在本地修改策略代码
1. 从基线复制一份新实验文件：
   ```bash
   cp policies/hot_loop_base.py policies/my_v1.py
   ```
2. 在 `policies/my_v1.py` 中编辑或新增策略类，保持**单文件自包含**并实现标准接口：
   ```python
   class MyPolicy:
       name = "my_v1"  # 可选，作为结果目录与打分报告中的策略名

       def __init__(self, building_meta_data, action_spec):
           ...

       def get_action(self, obs) -> dict:
           return {
               "continuous_action": ...,  # np.float32, shape (3K+2+2V,)
               "discrete_action": ...,    # np.int32,   shape (K+1,)
           }
   ```

**物理机制避坑提示（来自官方 `transfer_policy.py` 文档）**：
- `continuous_action` 是交错排列的，务必从 `building_meta_data["temp_indices"]`、`["pressure_indices"]`、`["recirculation_indices"]`、`["water_indices"]`、`["zone_action_indices"]` 读取索引。
- 归一化值 `0.0` 代表量程中点（例如半开风阀），**不是关闭**。
- AHU 只能制冷，所有供暖均来自热水回路与 VAV 再热盘管；当室外温度低于约 `-6.8°C` 时送风温度设定值会失效。
- 仿真器强制最小通风下限（回风上限 70%，VAV 最小风阀 10%）。

### 第 2 步：在 Colab 上并行跑测试并拉回本地

#### A. 快速冒烟测试（1～2 个场景，1 天 = 288 步，约 40 秒）
用于快速验证改法是否报错、诊断指标是否正常：
```bash
python colab_tools/run_colab_eval.py \
  --policy-file policies/my_v1.py \
  --policy-class SaturatedHotLoopPolicy \
  --buildings building_train_1 \
  --weathers fairbanks_1 phoenix_5 \
  --steps 288 \
  --exp v1_smoke
```

#### B. 全量 30 场景正式评测（默认 8,640 步，跑完自动本地打分）
```bash
python colab_tools/run_colab_eval.py \
  --policy-file policies/my_v1.py \
  --policy-class SaturatedHotLoopPolicy \
  --exp v1_full
```
- 脚本会自动复用名为 `sb` 的云端会话：首次运行自动打包上传 `starter-kit` 并装好依赖；后续迭代**只上传你改过的策略 `.py` 文件**（1 秒同步），立即开始 8 核并行评测。
- 跑完后自动将结果拉回 `results/v1_full/`，并自动调用 `starter-kit/score_leaderboard.py` 输出总分、与 4 个官方 baseline 的对比、分气候诊断以及最差 5 个场景。

#### C. 释放 Colab 会话（重要：防止空闲扣算力）
连续迭代时可保留会话；当天测完后务必释放（或在评测命令末尾直接加 `--stop`）：
```bash
python colab_tools/run_colab_eval.py --stop-only
```

### 第 3 步：本地查看与复盘结果
每次实验结果保存在 `results/<exp>/` 下：
- `results/<exp>/meta.json`：本次实验总耗时、CPU 核数、策略名及各场景汇总分数。
- `results/<exp>/<building>/<weather>/<policy_name>/summary.json`：单场景详细指标（舒适度惩罚、能耗、碳排放、每步耗时，以及策略自定义的 `experiment_diagnostics` 诊断字段）。
- 如需保存完整逐时 CSV（`timeseries.csv`、`reward_components.csv`、`ahu_log.csv`）及 Matplotlib 图表用于细粒度排查，在评测命令中加上 `--full-artifacts`。
- 随时可在本地重新调用官方脚本打分：
  ```bash
  python starter-kit/score_leaderboard.py results/v1_full --policy hot_loop_full_nov14 --expect 30
  ```

### 第 4 步：将最终方案回填到提交 Notebook
当某个版本的全量 30 场景分数达标后，使用 `notebook_sync.py` 将其写入 `smart-buildings-hot-loop-full-nov14.ipynb`：

```bash
# 先干跑校验语法、类名和第三方依赖（不修改 Notebook）
python colab_tools/notebook_sync.py inject \
  --policy-file policies/my_v1.py \
  --policy-class SaturatedHotLoopPolicy \
  --dry-run

# 确认无误后正式写入（会自动备份原 Notebook 到 notebook_backups/）
python colab_tools/notebook_sync.py inject \
  --policy-file policies/my_v1.py \
  --policy-class SaturatedHotLoopPolicy
```

- 该脚本会自动更新 **Cell 2**（策略源码）和 **Cell 3**（`class SubmissionPolicy(<你的类名>, smart_buildings_inference_server.Policy)`），清空旧输出并校验非标准依赖。
- 若希望另存为新的提交文件而非覆盖原文件，可追加 `--output submit_v1.ipynb`。
- 将生成的 `.ipynb` 上传至 Kaggle 竞赛页面运行提交即可。

---

## 5. 工具脚本常用参数速查

### `colab_tools/run_colab_eval.py`
| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--policy-file` | 无 | 本地独立策略 `.py` 路径 |
| `--policy-class` | 无 | `--policy-file` 中要评测的策略类名 |
| `--policy` | `transfer` | 未指定 `--policy-file` 时，评测 `starter-kit` 内置策略键名 |
| `--policy-name` | 自动读取 | 覆盖结果目录里的策略名 |
| `--exp` | 时间戳 | 实验名称，决定 `results/<exp>` 目录名 |
| `--buildings` / `--weathers` | 全部 30 场景 | 指定子集建筑或气候名称（空格分隔） |
| `--steps` | `8640` | 每场景步数（`288` = 1 天，`8640` = 30 天正式长度） |
| `--workers` | `0`（自动） | 云端并行进程数，`0` 表示自动使用全部 CPU 核 |
| `--full-artifacts` | 关闭 | 额外保存逐时 CSV 与 PNG 图表（下载体积会变大） |
| `--gpu` | 无（CPU） | 可选 `T4` / `L4` / `A100` / `H100` |
| `--no-high-mem` | 关闭 | 不申请高内存规格 |
| `--rebootstrap` | 关闭 | 强制重新打包上传 `starter-kit` 并重装云端依赖 |
| `--stop` | 关闭 | 本次跑完并下载结果后自动关闭云端会话 |
| `--stop-only` | 关闭 | 仅关闭当前会话并查看剩余计算单元 |
| `--status` | 关闭 | 查看活跃会话与算力余额 |

### `colab_tools/notebook_sync.py`
- **从 Notebook 提取策略到 `.py`**：
  ```bash
  python colab_tools/notebook_sync.py extract --out policies/extracted.py [--force]
  ```
- **把 `.py` 回填进 Notebook**：
  ```bash
  python colab_tools/notebook_sync.py inject \
    --policy-file policies/my_v1.py \
    --policy-class SaturatedHotLoopPolicy \
    [--dry-run] [--output new_submit.ipynb]
  ```

---

## 6. 注意事项与常见问题

1. **禁止跨步数对比分数**：`288` 步（1 天）仅用于冒烟测试，短周期会跳过部分夜间/周末节能时段，其分数不能和 `8640` 步的官方 baseline 或正式结果对比。
2. **修改了 `starter-kit` 内部文件怎么办**：常规运行只同步策略文件以节省时间；如果你改动了 `starter-kit/` 里的仿真代码或新增了生成场景，下次运行时加上 `--rebootstrap` 重新同步整个 `starter-kit`。
3. **Kaggle 提交离线依赖限制**：提交环境无外网访问，策略代码应仅使用 Python 标准库与 `starter-kit/pyproject.toml` 中列出的镜像内置库（如 `numpy`、`scipy`、`pandas`、`numba`、`torch` 等）。`notebook_sync.py inject` 会在发现非常规导入时主动给出警告。
4. **随时检查算力防漏关**：长时间离开或测试结束时，运行 `python colab_tools/run_colab_eval.py --status` 确认 `Active assignments: 0`。
