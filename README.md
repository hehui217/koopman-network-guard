# maha-gpd-guard

**一句话**：在 CIC-IDS-2017 上，只用良性流量训练一个图自编码器，把逐节点重构残差经马氏归一化后交给 GPD（广义帕累托）尾部校准定阈值，以目标误报率 1% 工作。这是一个**在研、未发表、单数据集、探索性**的课程设计/硕士研究仓库，不是 SOTA 声明，也不是可部署系统。

- 作者：何辉，成都大学物联网工程，hehui217@outlook.com
- 仓库与论文按主方法命名 `maha-gpd-guard`；原 `koopman-network-guard` 是历史名称，仅用于说明历史冻结结果
- 主结果全部来自**已被反复查看的同一个 CIC-IDS-2017 周五测试段**；密封验证（预注册）**未执行**

---

## 1. 先看这里：3 分钟最小路径

1. **想直接看结论** → 读下面第 2 节「主结果」表和三句边界；更完整的统计、Holm 校正、优势分解见 [同一协议下的基线矩阵](docs/baseline_matrix.md)。
2. **想复核数字、不重训** → 跑只读对账（约 1–2 分钟，不需要原始数据）：

   ```powershell
   $env:PYTHONPATH='.gpu_env'; $env:PYTHONUTF8='1'
   python -X utf8 scripts/check_route_a.py        # 五段归档逐格重算，exit 0 即通过
   python -X utf8 -m unittest discover -s tests -p 'test_*.py'   # 50 例
   ```

3. **想重跑主线**（RTX 3060 Laptop 6GB，约 10 分钟）→ 见第 3 节「最小复现」。原始数据不在仓库里，本机路径 `E:\datasets\CIC-IDS-2017\TrafficLabelling`。

---

## 2. 主结果（路线 A，探索性）

**方法链**：逐节点重构能量 → `log1p` → 拟合段 Ledoit-Wolf 收缩协方差 → 平方马氏距离 → 良性校准段上尾 GPD 拟合（`u=Q90`，形状 ξ∈[−0.5,5]）→ 按目标 FPR=1% 反解阈值 → 严格 `>` 报警。Koopman 演化项是联合训练时的正则，评分只用重构残差。

**协议**：CIC-IDS-2017；Monday 正常拟合/校准，Friday DDoS+PortScan 测试；三文件各按行位置等距抽样 20,000 流，60 s 窗，固定 96 哈希桶；389 拟合窗 / 98 校准窗 / 243 测试窗，后两段各丢前 4 个预热窗后统一评估 **239 测试窗（198 正常、41 攻击）**。标准化与图只由拟合段估计。神经模型在 RTX 3060 Laptop 6GB、torch 2.13.0+cu126 上运行，sklearn/SVD 用 CPU。

### 2.1 同一协议下的 9 方法基线矩阵（主工作点 GPD@1%，20 种子）

种子 = 预注册 5 个 `[42,123,456,789,1024]` + 追加 15 个 `1..15`。每方法用自己 94 个良性校准窗独立定阈。表为均值 ± 样本标准差；**[bootstrap 95% CI] 见归档**。

| 排名 | 方法 | F1 | 实测 FPR | Recall | Precision | ROC-AUC | AP |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **route_a_main**（马氏+GPD） | **0.8304 ± 0.0428** | **0.0126 ± 0.0051** | 0.7549 | 0.9253 | 0.9195 | 0.8539 |
| 2 | OCSVM（最强基线） | 0.5542 ± 0.0000 | 0.0960 | 0.5610 | 0.5476 | 0.8447 | 0.5608 |
| 3 | full（联合分数，V1 完整模型） | 0.5017 ± 0.0776 | 0.1323 | 0.5549 | 0.4602 | 0.8316 | 0.4543 |
| 4 | latent_dmd | 0.4928 ± 0.0730 | 0.1316 | 0.5402 | 0.4553 | 0.8294 | 0.4512 |
| 5 | no_graph | 0.4678 ± 0.1598 | 0.0328 | 0.3732 | 0.6924 | 0.8602 | 0.6309 |
| 6 | gnn_ae（去 K 重构） | 0.4381 ± 0.0675 | 0.1078 | 0.4341 | 0.4543 | 0.8234 | 0.4469 |
| 7 | lstm_ae | 0.4357 ± 0.0446 | 0.0682 | 0.3756 | 0.5554 | 0.8197 | 0.4823 |
| 8 | dmd | 0.3714 ± 0.0000 | 0.0808 | 0.3171 | 0.4483 | 0.7966 | 0.4374 |
| 9 | iforest | 0.1775 ± 0.0612 | 0.0646 | 0.1341 | 0.3138 | 0.6355 | 0.2592 |

- 主方法 F1 比第二名 OCSVM 高 **+0.2762**（配对 t=+28.88，Holm p=2.197e-16），比同特征/同图的 `full` 高 **+0.3287**。8 个基线 Holm 校正后全部显著。逐种子 F1 范围 0.7059–0.8649，中位数 0.8421，所有种子都高于任何基线的均值。
- `ocsvm`、`dmd` 的 `±0.0000` 是确定性算法的性质（20 个种子同一分数），不是复制错误；它们的确定性行不报 p 值。
- **P95 规则（同一分数只换阈值）**：主方法 F1 0.6810 ± 0.0370、FPR 11.89%；OCSVM 0.5743；P95 下所有方法实测 FPR 都在 11.9%–21.3%，远高于名义 5%。

### 2.2 唯一的 GPD 获益者

同一批分数上把阈值从 P95 换成 GPD@1%，逐种子配对：

| 方法 | F1 增益（GPD@1% − P95） |
|---|---:|
| **route_a_main** | **+0.1494**（t=+12.98，Holm p=4.772e-10） |
| 其余 8 个方法 | −0.020 到 −0.123，**全部变差**（7 个随机方法 Holm 校正后显著为负） |

**优势拆解**（恒等式，20 种子均值）：对 OCSVM，总差 +0.2762 = 模型差 +0.1068（同用 P95）+ 校准相对增益 +0.1694；对 `full`，+0.3287 = +0.1349 + +0.1938。对 7 个非 iforest 基线，领先的 **51%–66% 来自校准相对增益**；这是优势拆分，不是因果分解。详见 [baseline_matrix.md](docs/baseline_matrix.md) §4。

### 2.3 三句边界（必须与正结果同时读）

1. **探索性**：单数据集、同一被反复查看的 Friday 测试段；主方法评分设计本身是在这段测试上从 81 个设计中选出的，选择偏差未消除。20 种子显著只说明训练种子间稳定，不是密封确认。
2. **不是普适提升**：GPD 只在马氏主线兑现；两个对照分数（`joint_full`、`scalar_rec`）GPD@1% 均不如自己 P95；平方欧氏距离上 P95 多数胜出（52 个 P95 胜出配对里 51 个来自欧氏）。基线全部固定先验、未调参。
3. **Koopman 未被证明必要**：含 K 含去 K 同配置 F1 0.8513 vs 0.8175，差 +0.0338、配对 t=2.44、p=0.071（n=5），**不显著，也不能说证明无影响**；去 K 的 AUC/AP 反而略高。“K 使分数更接近高斯”的假说被否证（960 个逐节点边际 Shapiro 检验全部拒绝高斯）。预警与定位是历史 V1 的结论，不是路线 A 的成果。

---

## 3. 最小复现

安装依赖（GPU 需与驱动适配的 CUDA PyTorch；CPU 环境不能跑要求 CUDA 的真实实验）：

```powershell
python -m pip install -r requirements.txt
```

**路线 A 主线（9 方法 × 20 种子 × 2 规则，360 行，RTX 3060 约 590 s）**：

```powershell
$env:PYTHONPATH='.gpu_env'; $env:PYTHONUTF8='1'   # 本机用解压的 CUDA wheel；正常装 CUDA torch 无需第一行
python -X utf8 route_a_baselines.py       # 写 results/route_a/baseline_matrix*.csv/json
python -X utf8 scripts/check_route_a.py   # 只读对账，不重训
```

预期产物：`results/route_a/baseline_matrix.csv`（360 行 = 20 种子 × 9 方法 × 2 规则）、`baseline_matrix_stats.csv`（`all20` 与 `prereg5` 两个口径的 mean/sd/bootstrap CI）、`baseline_matrix_summary.json`（配对检验、Holm、校准增益、回验）。预期主方法 GPD@1% F1 ≈ 0.8304。

**历史 V1 冻结主表**（三种子、联合分数 + P95，约 51 页 PDF 里的旧结果）：

```powershell
python study.py --config configs/cic.yaml --root 'E:\datasets\CIC-IDS-2017\TrafficLabelling'
python scripts/check_results.py outputs/cic
python scripts/verify_archive.py     # 不需原始数据，核对 14 个哈希、18 行主表、18 行消融、48 行定位
```

**探索脚本**（RTX 3060，均为既有多轮查看测试段的事后探索，不替代密封验证）：

```powershell
python -X utf8 evt_calibration.py            # 5 种子 EVT/GPD 校准；归档见 results/evt_calibration/
python -X utf8 maha_ablation.py              # 810 行马氏设计消融
python -X utf8 bucket_sensitivity.py         # 32–256 桶重训
```

**合成演示**（独立目录，不进入任何论文结果）：

```powershell
python study.py --config configs/demo.yaml
python scripts/check_results.py outputs/demo
```

Linux/bash 可用 `bash scripts/run_all.sh --root /path/to/TrafficLabelling`。配置各自固定 source、设备、种子、轮数和输出目录。打开运行生成的 `outputs/cic/replay.html` 可拖动时间、播放回放、跳到下一次报警并查看 Top-10 候选；纯静态文件，不联网、不接生产流量。IP 候选与本地实验输出默认不入库。

---

## 4. 方法、协议与代码地图

| 模块 | 作用 |
|---|---|
| `data/split.py` | 严格数据加载、墙钟解析、时序划分、拟合段图与标准化 |
| `baselines/` | 六基线、完整模型与结构消融，统一 fit/score/predict；`METHOD.md` 记固定先验超参 |
| `route_a_baselines.py` | 路线 A 主线与 9 方法同协议矩阵的唯一入口（数据、评分、两条定阈规则、统计、回验） |
| `detect/spectral_warning.py`、`detect/modal_attribution.py` | 历史 V1：因果五窗算子重拟合与谱匹配、非正规模态投影与残差载荷 |
| `evaluate/study_metrics.py` | 检测、事件、提前量、条件/端到端定位；GPD 拟合器 `gpd_fit_excesses` |
| `study.py`、`study_plots.py`、`scripts/replay.py` | 历史 V1 主实验编排、图件、静态离线回放 |
| `evt_calibration.py`、`maha_ablation.py`、`bucket_sensitivity.py`、`drift_control.py` | 路线 A 探索入口（EVT 校准、马氏设计消融、桶数、漂移控制） |

细节文档：[评估协议](docs/protocol.md)、[数据协议](data/PROTOCOL.md)、[阈值与泄漏协议](PROTOCOL.md)、[模型约定](baselines/METHOD.md)、[谱与模态方法](detect/METHOD.md)、[优化路线与执行状态](docs/optimization_route.md)。

**路线 A 探索结果汇总**（全部为同一已重用测试段的探索性结果，未改写冻结 V1 主表）：

| 探索 | 关键结果 | 文档 / 入口 |
|---|---|---|
| EVT/GPD 阈值校准（5 种子） | 马氏分数 GPD@1%：F1 0.8513±0.0147、FPR 1.11%±0.66%、Recall 78.05%、Precision 93.67%、AUC 0.9211、AP 0.8645；同分数 P95 仅 F1 0.6777±0.0304、FPR 12.12%；GPD@5% 0.6815 vs P95 0.6777 几乎相同 | [evt_calibration.md](docs/evt_calibration.md) / `evt_calibration.py`、`scripts/check_evt_calibration.py` |
| 马氏设计消融（810 观测 = 2 臂 × 27 设计 × 5 种子 × 3 阈值设置） | GPD@1% 下完整马氏 > 对角 > 欧氏；估计器 LW/OAS/MLE 几乎持平；含 K 0.8513 vs 去 K 0.8175，p=0.071 不显著 | [maha_ablation.md](docs/maha_ablation.md)、[ablation_matrix.md](docs/ablation_matrix.md) / `maha_ablation.py` |
| 桶数敏感性（32–256，重训） | GPD@1% F1 0.826–0.856、FPR 0.0%–2.0%，不敏感；经验 P95 下 FPR 12%–18%；N=96 复现缓存逐元素差 0.0 | [bucket_sensitivity.md](docs/bucket_sensitivity.md) / `bucket_sensitivity.py` |
| 同协议基线矩阵（20 种子） | 见第 2 节 | [baseline_matrix.md](docs/baseline_matrix.md) / `route_a_baselines.py` |
| 独立数值对账（已通过） | 五类归档逐格重算：EVT、消融、桶数、机制探针、图件。阈值最大绝对差 1.64e-4（消融）/6.95e-5（桶数）/2.11e-5（EVT），指标类差 ≤1.1e-16；容差是经验包络，不是严格误差界 | [verification.json](results/route_a/verification.json) / `scripts/check_route_a.py` |
| 机制与漂移 | 960 个逐节点边际 Shapiro 全部拒绝高斯，两臂都重尾；局部谱半径触发不增加收益、损失召回；慢速动态阈值 α=0.0025 F1 0.7921 但前期误报约 9.09% | [koopman_mechanism.md](docs/koopman_mechanism.md)、[drift_control.md](docs/drift_control.md) |
| 预注册草案（未生效） | H1：新数据 5 种子均值 F1≥0.65 且 FPR≤5%；首选 UNSW-NB15 尚未到位并冻结 | [preregistration.md](docs/preregistration.md) |
| 原始数据审计 | 周一原始 CSV 行序非时间顺序，旧等距抽样按行号而非时间；周五仅分钟精度；负持续时间、重复行、哈希碰撞统计 | [dataset_card.md](docs/dataset_card.md) / `scripts/check_dataset.py`、`results/dataset_audit.json` |

---

## 5. 统一消融矩阵摘要（第 5 项）

完整数据、逐格表与口径见 [ablation_matrix.md](docs/ablation_matrix.md)（10 节，所有数字从三份归档 CSV 复算）。

- **分数形式**：三种打分里只有马氏分数 `maha_lw` 的 GPD 形状参数 ξ 在 5 个种子上全为正（0.555–1.045，均值 +0.7863）；`joint_full`、`scalar_rec` 均 4/5 为负（均值 −0.2006 / −0.2418）。GPD@1% 相对 P95 的增益：`maha_lw` +0.1736，`joint_full` −0.0385，`scalar_rec` −0.0297。`scalar_rec` 只是去掉演化项的标量重构分，其重构输出来自含 K 联合训练的 GraphAE，**不是**去 K 重训编码器。
- **距离轴**：完整马氏 0.8513 > 对角 0.8188 > 欧氏 0.6457。
- **估计器轴**：LW 0.8513 / OAS 0.8444 / MLE 0.8444，5 个种子里 3 个持平；去 K 臂 MLE 0.8201 略高于 LW 0.8175。不能写“LW 显著更好”。
- **变换轴**：含 K 单格 `log1p` 最优；但 27 格整轴均值（含 K）none 0.7736 略高于 log1p 0.7708，去 K 臂 none 0.7461 明显高于 log1p 0.7053。`log1p` 是特定组合的默认，不是任何编码器都该取。
- **阈值规则交互**：270 对同分数配对中 GPD@1% 胜 218 对（80.7%）、P95 胜 52 对、无持平；完整/对角马氏 179/180 由 GPD 胜出；52 个 P95 胜出 = 51 个欧氏 + 1 个去 K 完整马氏（seed 1024，sqrt+MLE：GPD 0.7143 vs P95 0.7191）。
- **整臂均值**（GPD@1%，135 观测/臂）：with_k 0.7405 vs no_k 0.7008；去 K 臂 GPD 增益仍为 +0.1477（5/5 为正），说明 GPD 收益不依赖 K。
- **未做**：`+Koopman 多步预测损失` 未做（V3 的 0.5268 属另一管线，不能塞进路线 A 消融表）；`KAIROS 式融合` 未做。

---

## 6. 必须与正结果同时读的负结果与局限

1. **归档不是约束最大似然**：GPD 拟合为 PWM 初值 → 三起点 Nelder–Mead → 事后把 ξ 裁到 [−0.5,5] 且不重拟合 β。270 个消融拟合中 32 个（11.9%）落在下界；固定 ξ=−0.5 重解时阈值可偏离约 10%。对账通过只说明归档可复现。
2. **GPD 不是普适更好**：见 §2.2、§5。20 种子矩阵的 180 次 GPD 拟合里有 61 次（33.9%）ξ 触 −0.5 下界；只有 `route_a_main` 20/20 为正、0 次触界，实测 FPR 1.26% 最接近目标，其余 8 个方法实测 FPR 是目标的 3.3–13.2 倍。
3. **含 K 无显著增益**（n=5，p=0.071），且不能说证明无影响（功效低）。
4. **机制假说被否证**：“K 使分数更接近高斯”不成立（960 个 Shapiro 全部拒绝）。
5. **容差是经验包络**：一阶灵敏度传播，覆盖实测最大差并有约 2–4 倍余量，不是严格证明的误差界。
6. **基线未调参、方法类别不对称**：OCSVM/IForest 是 768 维展平单窗方法，无逐节点归一化与图结构；主方法与 `full`/`gnn_ae`/`no_graph`/`latent_dmd` 共享编码器族。`full`→主方法叠在一起变了编码器、评分、校准，不能单归因于 Koopman。
7. **`no_graph` 种子不稳定**：F1 sd 0.1598，均值不能当稳定工作点。
8. **预注册密封评估未执行**；线上部署开销未做；无 C2 真实案例；旧 0.2953 是三类归因分类宏 F1，不是二值检测 F1；`data/fetch.py` 里 CAIDA/MAWI 仅为占位未验证；旧 `run_demo.py` 的自动回退、120 s `/24` 归因分类与本协议不同，不能混用指标。

---

## 7. 历史 V1（冻结）：三种子、联合分数 + 经验 P95

> 这一节是**历史冻结结果**，不是路线 A 主线；保留用于对照与论文 V1 部分。旧命名 `koopman-network-guard` 即指这套结果。

CIC-IDS-2017：Monday 正常拟合/校准，Friday DDoS + PortScan 测试；三文件各按行位置等距抽样 20,000 流，60 s 窗，固定 96 哈希桶，389 拟合窗 / 98 校准窗 / 243 测试窗，后两段各留四窗预热后评估 239 测试窗（198 正常、21 DDoS、20 扫描）。神经模型在 RTX 3060 Laptop 6GB、torch 2.13.0+cu126 上运行。三种子 42/123/456，每方法在正常校准段各自标定 95% 分位阈值：

| 方法 | 正类 F1 | FPR | Recall | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| 图增强深度 Koopman（完整） | 0.5691±0.0139 | 0.2121±0.0152 | 0.8049±0.0244 | 0.8372±0.0154 | 0.4713±0.0464 |
| GNN-AE | 0.5673±0.0028 | 0.2138±0.0029 | 0.8049±0.0000 | 0.8313±0.0147 | 0.4663±0.0369 |
| LSTM-AE | 0.5003±0.0150 | 0.1768±0.0175 | 0.6179±0.0141 | 0.8181±0.0049 | 0.4792±0.0106 |
| DMD | 0.4571±0.0000 | 0.2020±0.0000 | 0.5854±0.0000 | 0.7966±0.0000 | 0.4374±0.0000 |
| Isolation Forest | 0.3011±0.0187 | 0.1919±0.0182 | 0.3415±0.0244 | 0.6282±0.0069 | 0.2648±0.0110 |
| OCSVM | 0.5743±0.0000 | 0.1566±0.0000 | 0.7073±0.0000 | 0.8447±0.0000 | 0.5608±0.0000 |

**结论边界**：完整模型未胜过 OCSVM；去演化 GNN-AE 与完整模型接近，尚不支持演化模块带来显著增益。预警只在个别种子出现 1–2 分钟提前信号，其他事件未预警；正常测试窗谱预警 FPR 为 3.03%–7.07%，不能声称稳定提前预测。

定位真值是带攻击标签流的 Source IP，非攻击者身份；同桶源同分。条件命中分母为真阳性窗，端到端分母为全部攻击窗。模态排名强于随机，但不及梯度：

| 定位方法 | 条件 Hit@1 | 条件 Hit@5 | 端到端 Hit@5 |
|---|---:|---:|---:|
| 模态残差 | 0.5739 | 0.8514 | 0.6829 |
| 重构误差输入梯度 | 0.8187 | 0.9697 | 0.7805 |
| 独立注意力 AE 权重 | 0.0104 | 0.3177 | 0.2520 |
| 无放回随机期望 | 0.0580 | 0.2900 | 0.2336 |

以下两图属于历史 V1（联合分数 + 经验 P95），不是路线 A 主线：

![V1 主检测 ROC 与 PR](results/cic/roc_pr.png)

![V1 条件与端到端定位](results/cic/localization.png)

已入库证据：[主表](results/cic/main.csv)、[消融表](results/cic/ablation.csv)、[预警表](results/cic/warning.csv)、[定位表](results/cic/localization.csv)、[案例](results/cic/cases.csv)、[运行元数据](results/cic/metadata.json)。

`outputs/cic/` 运行后包含：`split.csv`（按窗划分、流数、碰撞数，不含 IP）、`main.csv`/`ablation.csv`/`warning.csv`/`events.csv`/`localization.csv`/`cases.csv`/`cost.csv`/`metrics.json`、`timeline_<seed>.csv`/`alerts_<seed>.json`/`replay.html`、`roc_pr.png`/`ablation.png`/`warning.png`/`localization.png`/`case_2.png`/`case_3.png`。

**V1 之后的诊断与漂移探索**（均为探索性，不进入 V1 主表、不宣称优化成功；无 IP 汇总在 `results/diagnosis/`、`results/drift_control/`）：

- [V1 失效诊断及负结果](docs/diagnosis.md)：仅重构评分 F1 0.5865±0.0090（仍非已验证改进）；随机打乱训练时间配对 F1 0.5749±0.0130（未变差）；桶数增至 256、增加结构统计、多步演化约束、分数归一化均未改善。核验 `python scripts/check_diagnosis.py`。
- [漂移控制探索](docs/drift_control.md)：五种子探索中逐节点残差收缩马氏评分把静态 F1 提到约 0.67（含 K 编码器 0.6777、去 K 编码器 0.6698；原始联合分数 0.5716），收益主要来自残差统计归一化；慢速动态阈值 α=0.0025 平均 F1 0.7921、FPR 4.75%，但 α 来自重用测试的追加网格；局部谱半径触发未增加收益且损失召回。核验 `python scripts/check_drift_control.py`。

---

## 8. 研究文稿与答辩材料

- [六章研究初稿 Word](deliverables/硕士论文研究初稿_何辉.docx)、[PDF](deliverables/硕士论文研究初稿_何辉.pdf)：9 表 4 图（图4-1、图5-1、图6-1、图6-2），图随正文位置插入；`scripts/audit_pdf.py` 报告 51 页、4 图、`geometry_errors=0`，**尚未逐页视觉复核**。
- [14 页离线答辩演示](deliverables/答辩演示_何辉.html)：自包含图表，浏览器打开，左右键翻页，N 键切换讲者提示；HTML 格式，不是 PPTX。
- [答辩讲稿与问答](docs/defense.md)、[研究阶段验收边界](docs/acceptance.md)。

**当前文稿的已知缺陷（交付前必须修）**：

1. 正文约 2.1 万字（源文件字符数约 4.6 万含格式），目标五至六万字，待扩写；新基线矩阵小节尚未进正文（待新增 `## 6.5 同一协议下的基线矩阵`）。
2. `scripts/build_documents.py` 硬编码旧 V1 中文摘要、旧英文 Abstract 与旧目录标题（缺附录 B）；**在修复并重建前，Word/PDF 的摘要、目录与正文不一致，不能当定稿**。
3. 逐页目视复核未做（`visual_review: false`）。

使用 `python scripts/build_documents.py` 重建 Word，`python scripts/build_defense.py` 重建演示。补充核验：`python -m unittest discover -s tests`、`python scripts/verify_archive.py`。

---

## 9. 已完成 / 未完成

**已完成并入库**：V1 冻结主表与负结果；EVT/GPD 探索；马氏消融；桶数敏感性；20 种子同协议基线矩阵；独立数值对账；统一消融矩阵（第 5 项）；预注册草案已写入但未生效；原始数据审计。

**未完成**（不得声称已完成）：第 6 项 Koopman 机制边界独立文档；第 7 项 KAIROS 对比（未检索到可核实文献，未做）；第 8 项 MaGOS-IDS 正面切割段落；第 10/11 项 `FAILURE_ANALYSIS.md`；第 12 项 README 重写（本文件即其成果）；第 13 项一页纸 PDF；第 14 项给作者的问题清单；第 15 项 mini-paper 与答辩三句话；第 16 项论文扩写、修构建脚本、重建 Word/PDF 并目视复核；第 9 项第二数据集密封验证（UNSW-NB15 尚未到位，预注册未生效）。

---

## 10. 引用与声明

- 方法归属：本仓库的 `maha-gpd-guard` 是实现与实验记录；外部方法（OCSVM、Isolation Forest、LSTM-AE、DMD、GraphAE、EVT/POT 极值理论）均为各自原始工作，引用见 [thesis.md](docs/thesis.md) 参考文献（当前 26 条）。本文不把任何第三方结果当作自己的结果。
- 数据集 CIC-IDS-2017 版权归加拿大网络安全研究所所有；使用请遵守其许可。
- 本项目当前证据不足以保证盲审、毕业或发表。任何对外表述都应带上第 2.3、6 节的边界。
