# 阈值与泄漏协议（PROTOCOL）

> 性质：本项目当前全部实验都是在 **CIC-IDS-2017 子集（周一正常 + 周五 DDoS/PortScan）** 上的**事后探索**。本协议写死“一次运行内哪些数据允许进入哪个步骤”，用于逐条自查与复现；它**不**把探索性结果升级为密封验证。密封验证的协议见 [docs/preregistration.md](docs/preregistration.md)，尚未生效。历史协议见 [docs/protocol.md](docs/protocol.md)、[data/PROTOCOL.md](data/PROTOCOL.md)。

## 1. 数据划分（固定，不可按结果更改）

入口 `data/split.py:prepare(root, out, max_rows=20000, seconds=60, nodes=96)`，只读三份 CSV，无回退。

| 段 | 来源 | 窗数 | 下标（`outputs/cic/split.csv` 的 `index`） | 标签 |
|---|---|---:|---|---|
| 拟合 fit | 周一 | 389 | 0–388 | 全正常 |
| 校准 calibration | 周一 | 98（实际用 94） | 389–486；**去掉前 4 个预热窗 389–392** | 全正常 |
| 测试 test | 周五 | 243（实际用 239） | 487–729；**去掉前 4 个预热窗 487–490** | 198 正常 + 41 攻击（21 DDoS + 20 PortScan） |

- 每段独立构造序列，不拼接周一→周五的转移；预热窗排除的原因是 `full/no_graph/latent_dmd/dmd/lstm_ae` 在段首没有历史窗。
- 60 s 窗长保留原始分钟分辨率；`max_rows=20000` 为每文件按**原行位置**等距抽样（历史 `load_local_csv` 行为，已在 [docs/dataset_card.md](docs/dataset_card.md) 披露其非时间等距的偏差；预注册的新数据管线改为按时间戳稳定排序后等距抽样）。
- 划分身份：`route_a_baselines.py` 每次运行都断言新生成的 `split.csv` 与冻结的 `outputs/cic/split.csv` 逐格相等（`split_identical_to_frozen_v1: true`），不等即中止。

## 2. 预处理与图构建（只用拟合段）

- 标准化：`mean/std` 只在 `X[:389]` 上跨时间与节点估计，分母 `std>1e-8` 否则用 1，之后冻结，用于全部段。
- 图：邻接计数矩阵 `C` 只用拟合段（`i < nfit`）的流构造；`A = log1p(C + Cᵀ) + I`，再 `D^{-1/2} A D^{-1/2}`。测试段流量不进入图、不进入标准化。
- 节点：IP → BLAKE2b(8 字节) 大端整数 mod 96，**固定哈希，不扫描任何段建立词表**。
- 特征：8 维（字节、包数、持续时间、TCP/UDP/ICMP 比例、平均目的端口/65535、加权流数），前三维与流数取 `log1p`，负持续时间截 0。详见 [data/PROTOCOL.md](data/PROTOCOL.md)。

## 3. 训练与早停

- `fit_all(X, adj, nfit, device, seed, epochs=50)` **不接收标签**；每个模型只 `fit(X[:389])`，该段全正常，无正类训练样本，无类别加权、无 focal loss。
- 优化：Adam lr=1e-3、batch=32（按时间顺序、不打乱）、**固定 50 个 epoch**。
- **没有早停**：不使用验证集早停，不按任何段的损失曲线挑选轮数；轮数是预先固定的 50，所有 seed、所有方法同一值。
- 随机性：只来自 `torch.manual_seed(seed)` 的初始化（每种方法训练前重置同一 seed）及 `IsolationForest(random_state=seed)`。`OCSVM`、`DMD`、`latent_dmd` 的 K 拟合是确定性闭式解/无随机性（见 §6 公平性核查）。

## 4. 阈值：只来自良性校准分数

对每个方法、每个 seed 的分数向量 `s`（长度 730）：

1. **GPD@1%（主工作点）**：取 `s[389:487]`（94 个良性校准窗，含预热后的窗；校准段全正常）。令 `u = Q90(s_cal)`；对 `s_cal > u` 的超出量用 PWM 初值 + 三起点 Nelder–Mead 联合 MLE 拟合 GPD（形状裁剪到 `[−0.5, 5]`，实现 `evaluate/study_metrics.py:gpd_fit_excesses`）；按目标 FPR `q = 0.01` 反解 `τ = u + β/ξ·[(q/p_u)^{−ξ} − 1]`，`p_u = mean(s_cal > u)`。报警判据严格 `>`。
2. **P95（对照规则）**：`τ = quantile(s_cal, 0.95)`，`method='linear'`（numpy 默认）。
3. 两条规则用**同一分数**、**同一 94 窗校准段**；规则本身不挑测试段最优。
4. GPD 拟合、阈值反演**只接收良性校准分数**；测试段标签 `y = labels[487:730] > 0` 只在 `detection()` 里计算混淆矩阵时传入。

OCSVM 的分数恒为负，`gpd_fit_excesses` 会滤掉非正数；`route_a_baselines.py:gpd_tau` 在校准分数上加常数 `shift = −min + 1e-9` 使其为正。Q90 超出量对加法平移严格不变，反演后减回 `shift` 还原到原尺度；代码断言 `u − shift == quantile(原始, 0.90)`（容差 `1e-9·max(1,|u|)`）。这是精确仿射改写，不改排序也不改规则，记录在 `baseline_matrix_summary.json` 的 `gpd_shift_note`。

## 5. 逐条自查：测试窗是否参与？

| 步骤 | 测试窗（487–729，含标签）是否参与 | 证据 |
|---|---|---|
| 标准化参数 | **否**，只用 `X[:389]` | `data/split.py:41–43` |
| 图邻接 `C`/`A`/归一化 | **否**，只用 `i < nfit` 的流 | `data/split.py:119–120,44–46` |
| IP→节点映射 | **否**，固定 BLAKE2b 哈希 | `data/split.py:105–106` |
| 模型训练 | **否**，只 `fit(X[:389])`，不接收标签 | `baselines/__init__.py:12–55`、`baselines/neural.py:17–28` |
| 早停/轮数 | **否**，无早停，固定 50 epoch | `baselines/neural.py:20–26` |
| 马氏均值/协方差 | **否**，`fit(y[:389])` | `route_a_baselines.py:route_a_main_score` |
| GPD 形状/尺度/阈值 | **否**，只 `sc[389:487]` | `route_a_baselines.py:gpd_tau`、`evaluate/study_metrics.py:35–105` |
| P95 阈值 | **否**，只 `sc[389:487]` | `route_a_baselines.py:main` |
| 超参（lr、batch、epochs、ν、γ、树数、lags） | **否**，全部先验固定，未在测试段网格搜索 | `baselines/__init__.py:51–55`、`baselines/METHOD.md` |
| seed 列表 | **否**，预注册固定 `[42,123,456,789,1024]`；追加 15 个 seed 是写脚本前定好的连续整数，看到结果后未删改 | `route_a_baselines.py:PREREG_SEEDS/EXTRA_SEEDS` |
| 测试标签 | **仅**在分数、阈值全部冻结后的 `detection()` 中计算指标 | `evaluate/study_metrics.py:23–32` |

**必须同时承认的反面事实**：上述隔离是“一次运行内”的隔离。**主方法（马氏 + log1p + LW + GPD@1%）本身是在已经反复查看过的周五测试段上从 81 个设计中选出来的**（见 [docs/maha_ablation.md](docs/maha_ablation.md)），因此主结果存在选择偏差，不能当作密封证据。与此相关，`route_a_main_score` 的均值和协方差来自拟合段重构能量 `rec`，而 `rec` 由编码器产生；编码器训练本身只用拟合段，所以这一条没有测试泄漏。

## 6. 各方法阈值与调参预算（公平性核查摘要）

- **共同点**：9 个方法（8 基线 + 主方法）用**同一 `X`、同一 `adj`、同一 94 窗校准段、同一 239 窗测试段、同一两条阈值规则、同一指标函数、同一打分方向（高分=异常）**。基线各自用自己校准段的 P95 与其自己的 GPD@1% 定阈，不用内置决策边界。
- **超参全部为库默认/先验固定**：`iforest` n_estimators=100；`ocsvm` RBF、gamma='scale'、ν=0.05；`lstm_ae` hidden=64、序列长 5；`gnn_ae`/`full`/`no_graph` 隐层 32、潜维 16、Koopman 权重 0.5；`dmd` 秩 ≤16；`latent_dmd` 冻结 full 的编解码器后用最小二乘重估 K。**没有为任何方法在测试段做超参搜索**，因此“调参预算相同（都为零）”成立；这也意味着不能声称“基线已调到最优”，见下。
- **`sd = 0` 的解释**：`OCSVM` 是确定性凸优化（无随机初始化、无采样），同一 `X[:389]` 每个 seed 得到同一模型、同一分数、同一阈值，故 5 个 seed 与 20 个 seed 下 F1 的 sd 严格为 0、逐 seed 数值恒等；`DMD` 是闭式截断 SVD 最小二乘，同理确定性；`latent_dmd` 的 K 是闭式最小二乘，但编码器来自 `full`（有随机初始化），所以 `latent_dmd` 随 seed 变化（20 seed F1 sd 0.073）。**sd=0 是确定性算法的性质，不是复制粘贴错误**，逐 seed 行可在 `baseline_matrix.csv` 里核对每个 seed 一行、数值相同。
- **已知的公平性缺口（不回避）**：(a) 基线超参未做各自的验证段调优（例如 OCSVM 的 ν、IsolationForest 的默认 contamination），一个调好的 OCSVM 可能更强，因此“领先幅度”应视为**固定先验配置下的对比**；(b) 方法类别差异：OCSVM/IForest 是单窗（展平 768 维）方法，没有逐节点统计归一化与图结构，这是设计差异而非泄漏；(c) 主方法多了 3 个设计选择（变换、估计器、距离），81 格消融显示这些选择对结果敏感，这也是它被选中后的已知偏差。

## 7. 模型增益 vs 校准增益（拆分口径）

对每个方法，**同一分数**下 `校准增益 = F1(GPD@1%) − F1(P95)`（逐 seed 配对）。若增益 > 0，说明该方法的收益来自尾部校准而非分数本身；若 < 0，说明对它而言 GPD 外推反而把工作点推差。`baseline_matrix_summary.json` 的 `calibration_gain_gpd1_minus_p95` 给出全部 9 个方法的值与 95% bootstrap CI；结论见 [docs/fairness_audit.md](docs/fairness_audit.md)。

## 8. 复现

```powershell
$env:PYTHONPATH='.gpu_env'; $env:PYTHONUTF8='1'
python -X utf8 route_a_baselines.py      # ~10 分钟（RTX 3060），写 baseline_matrix.csv / _stats.csv / _summary.json
python -X utf8 scripts/check_route_a.py  # 独立对账，只读冻结归档
python -X utf8 -m unittest discover -s tests -p 'test_*.py'
```

产物：`results/route_a/baseline_matrix.csv`（20 seed × 9 方法 × 2 规则 = 360 行）、`baseline_matrix_stats.csv`（全 20 seed 与预注册 5 seed 两个口径的 mean/sd/CI）、`baseline_matrix_summary.json`（配对检验、效应量、校准增益、回验）。
