# maha-gpd-guard

面向工程型硕士研究的网络异常检测离线回放系统。仓库按当前主线方法命名：**Mahalanobis（马氏归一化重构残差）+ GPD（良性校准上尾广义帕累托阈值）**。路线 A 主线为：逐节点重构能量 → `log1p` → Ledoit-Wolf 收缩协方差 → 平方马氏距离 → GPD 尾部校准目标 FPR=1%；Koopman 潜在线性演化降级为附录对照/负结果。历史 V1 的“检测 → 谱变化提示 → 模态候选源定位”冻结结果仍保留在下方，不宣称真实在线部署、稳定攻击前预警或 SOTA。作者：何辉，成都大学物联网工程，hehui217@outlook.com。

> 仓库与论文题目按主方法命名：`maha-gpd-guard`；原 `koopman-network-guard` 仅作为历史名称与历史冻结结果的说明保留。

## 真实数据主结果

CIC-IDS-2017：Monday 正常拟合/校准，Friday DDoS + PortScan 测试；三文件各按行位置等距抽样 20,000 流，60 s 窗，固定 96 哈希桶，图与标准化仅由拟合段确定。389 拟合窗、98 校准窗、243 测试窗；后两段各留四窗预热后，统一评估 239 测试窗（198 正常、21 DDoS、20 扫描）。神经模型在 RTX 3060 Laptop 6GB 上运行，torch 2.13.0+cu126；sklearn/SVD 使用 CPU。

三种子 42/123/456，表中均值±样本标准差；同一数据划分，非三份独立测试集。每方法在正常校准段各自标定 95% 分位阈值。

| 方法 | 正类 F1 | FPR | Recall | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| 图增强深度 Koopman | 0.5691±0.0139 | 0.2121±0.0152 | 0.8049±0.0244 | 0.8372±0.0154 | 0.4713±0.0464 |
| GNN-AE | 0.5673±0.0028 | 0.2138±0.0029 | 0.8049±0.0000 | 0.8313±0.0147 | 0.4663±0.0369 |
| LSTM-AE | 0.5003±0.0150 | 0.1768±0.0175 | 0.6179±0.0141 | 0.8181±0.0049 | 0.4792±0.0106 |
| DMD | 0.4571±0.0000 | 0.2020±0.0000 | 0.5854±0.0000 | 0.7966±0.0000 | 0.4374±0.0000 |
| Isolation Forest | 0.3011±0.0187 | 0.1919±0.0182 | 0.3415±0.0244 | 0.6282±0.0069 | 0.2648±0.0110 |
| OCSVM | 0.5743±0.0000 | 0.1566±0.0000 | 0.7073±0.0000 | 0.8447±0.0000 | 0.5608±0.0000 |

**结论边界**：完整模型未胜过 OCSVM；去演化 GNN-AE 与完整模型接近，尚不支持演化模块带来显著增益。预警只在个别种子出现 1–2 分钟提前信号，其他事件未预警；正常测试窗谱预警 FPR 为 3.03%–7.07%，不能声称稳定提前预测。

| 定位方法 | 条件 Hit@1 | 条件 Hit@5 | 端到端 Hit@5 |
|---|---:|---:|---:|
| 模态残差 | 0.5739 | 0.8514 | 0.6829 |
| 重构误差输入梯度 | 0.8187 | 0.9697 | 0.7805 |
| 独立注意力 AE 权重 | 0.0104 | 0.3177 | 0.2520 |
| 无放回随机期望 | 0.0580 | 0.2900 | 0.2336 |

定位真值是带攻击标签流的 Source IP，非攻击者身份；同桶源同分。条件命中分母为真阳性窗，端到端分母为全部攻击窗。模态排名强于随机，但不及梯度。完整案例与各种子指标见结果目录，不挑选成功案例。

以下两图属于历史 V1（联合分数 + 经验 P95），不是路线 A 主线：

![V1 主检测 ROC 与 PR](results/cic/roc_pr.png)

![V1 条件与端到端定位](results/cic/localization.png)

已入库证据：[主表](results/cic/main.csv)、[消融表](results/cic/ablation.csv)、[预警表](results/cic/warning.csv)、[定位表](results/cic/localization.csv)、[案例](results/cic/cases.csv)、[运行元数据](results/cic/metadata.json)。

## 两条明确运行路径

安装项目依赖（GPU 需安装与驱动适配的 CUDA PyTorch；CPU 环境不能运行配置明确要求 CUDA 的真实实验）：

```powershell
python -m pip install -r requirements.txt
```

真实实验，缺文件立即失败，不回退：

```powershell
# 此机器使用解压的 CUDA wheel；正常安装 CUDA torch 的环境无需此行
$env:PYTHONPATH='.gpu_env'
python study.py --config configs/cic.yaml --root 'E:\datasets\CIC-IDS-2017\TrafficLabelling'
python scripts/check_results.py outputs/cic
```

合成演示，独立目录，**不进入论文结果**：

```powershell
python study.py --config configs/demo.yaml
python scripts/check_results.py outputs/demo
```

Linux/bash 可使用 `bash scripts/run_all.sh --root /path/to/TrafficLabelling`。Windows 使用上述 PowerShell 命令。配置各自固定 source、设备、种子、轮数和输出目录。

打开运行生成的 `outputs/cic/replay.html` 或 `outputs/demo/replay.html`，即可拖动时间、播放回放、跳到下一次报警并查看 Top-10 候选。纯静态文件，不联网、不接入生产流量。IP 候选和本地实验输出默认不进入仓库；发布汇总图表前检查数据集许可。

## 输出与验证

`outputs/cic/` 包含：

- `split.csv`：按窗划分、流数与碰撞数，不含 IP。
- `main.csv`、`ablation.csv`、`warning.csv`、`events.csv`、`localization.csv`、`cases.csv`、`cost.csv`、`metrics.json`。
- `timeline_<seed>.csv`、`alerts_<seed>.json`、`replay.html`：逐窗分数和离线系统。
- `roc_pr.png`、`ablation.png`、`warning.png`、`localization.png`、`case_2.png`、`case_3.png`。

独立核验脚本重算混淆矩阵、F1、FPR，核对时间/标签/报警与候选分母。单元测试：

```powershell
python -m unittest discover -s tests
python scripts/verify_archive.py
```

其中 `verify_archive.py` 不需要原始数据，直接核对已发布文件哈希与表内指标；它不代替真实数据重新训练。

## 研究文稿与答辩材料

- [六章研究初稿 Word](deliverables/硕士论文研究初稿_何辉.docx)、[50页 PDF](deliverables/硕士论文研究初稿_何辉.pdf)：9表4图（图4-1、图5-1、图6-1、图6-2），图随正文位置插入，PNG 结构与页边界检查通过（`scripts/audit_pdf.py` 报告 50 页、4 图、geometry_errors=0），**尚未逐页视觉复核**。
- [14页离线答辩演示](deliverables/答辩演示_何辉.html)：自包含图表，浏览器打开，左右键翻页，N键切换讲者提示；HTML 格式，不是 PPTX。
- [答辩讲稿与问答](docs/defense.md)、[研究阶段验收边界](docs/acceptance.md)。

使用 `python scripts/build_documents.py` 重建 Word；使用 `python scripts/build_defense.py` 重建演示。当前约一万中文字符的初稿尚非五六万字学位定稿。

## 后续诊断与未升级事项

[V1 失效诊断及负结果](docs/diagnosis.md)记录了在既有周五测试上复用的多组对照：仅重构评分 F1 0.5865±0.0090，仍不构成已验证改进；随机打乱训练时间配对 F1 0.5749±0.0130，未变差；桶数增至 256、增加结构统计、多步演化约束及分数归一化都未改善综合表现。该轮结果属于探索性诊断，不进入论文主表、不宣称优化成功。无 IP 汇总量在 `results/diagnosis/`。

[漂移控制探索](docs/drift_control.md)进一步检验了重构残差马氏归一化与因果动态阈值。五种子探索中，逐节点残差收缩马氏评分把静态 F1 提高到约 0.67（含 K 编码器 0.6777、去 K 编码器 0.6698；原始联合分数 0.5716），收益主要来自残差统计归一化，未证明 Koopman 必要性；慢速动态阈值 α=0.0025 的平均 F1 0.7921、FPR 4.75%，但前期误报约 9.09%，α 来自重用测试的追加网格；局部谱半径触发未增加收益且损失召回。**这些是新测试前的探索性信号，仍使用已重用周五测试，不能替代独立验证，也未替换论文主结果或答辩主张。** 无 IP 汇总量在 `results/drift_control/`。核验入口 `python scripts/check_drift_control.py`。

## 路线 A（用户 2026-12-20 选定）：马氏归一化重构残差 + GPD 尾部校准

路线决定与完整状态见 [优化路线与执行状态](docs/optimization_route.md)。主线候选为：逐节点重构能量 → `log1p` → Ledoit-Wolf 收缩协方差（仅拟合段）→ 平方马氏距离 → 良性校准段上尾 GPD 拟合 → 按目标 FPR 反解阈值；Koopman 演化项降级为附录对照。以下均为同一 CIC-IDS-2017 数据上的**事后探索**（测试段此前已查看，存在选择偏差），不是密封验证，未改写冻结主表与论文正文：

| 探索 | 关键结果 | 文档 / 入口 |
|---|---|---|
| EVT/GPD 阈值校准（5 种子） | 马氏分数 GPD@1%：F1 0.8513±0.0147、FPR 1.11%±0.66%、Recall 78.05%；同分数 P95 仅 F1 0.6777 | [evt_calibration.md](docs/evt_calibration.md) / `evt_calibration.py`、`scripts/check_evt_calibration.py` |
| 马氏设计消融（810 观测） | 完整马氏 > 对角 > 欧氏；缩放估计器差别小；GPD 对 P95 的配对胜出集中在马氏系（完整马氏 89/90、对角 90/90），平方欧氏上 P95 反而多数胜出（51/52 次反击来自欧氏）；含 K 0.8513 vs 去 K 0.8175，配对 p=0.071 不显著 | [maha_ablation.md](docs/maha_ablation.md) / `maha_ablation.py` |
| 桶数敏感性（32–256，重训） | GPD@1% F1 0.826–0.856、FPR 0.0%–2.0%，不敏感；经验 P95 FPR 12%–18%；N=96 复现缓存逐元素差 0.0 | [bucket_sensitivity.md](docs/bucket_sensitivity.md) / `bucket_sensitivity.py` |
| 预注册草案（未生效） | H1：新数据 5 种子均值 F1≥0.65 且 FPR≤5%；主数据 UNSW-NB15 未到位 | [preregistration.md](docs/preregistration.md) |
| 原始数据审计 | 周一原始 CSV 行序非时间顺序，旧等距抽样按行号而非按时间；周五仅分钟精度；负持续时间、重复行、哈希碰撞统计 | [dataset_card.md](docs/dataset_card.md) / `scripts/check_dataset.py`、`results/dataset_audit.json` |
| 独立数值对账（已通过） | 五类归档逐格重算：EVT、消融、桶数、机制探针、图件。阈值最大绝对差 1.64e-4（消融）/6.95e-5（桶数）/2.11e-5（EVT），指标类差 ≤1.1e-16 | [verification.json](results/route_a/verification.json) / `scripts/check_route_a.py` |
| 同协议基线矩阵（5 种子 × 9 方法 × 2 规则，2026-12-21 新增） | 同 94 校准窗、同 239 测试窗、同 GPD@1% 规则下，主方法 F1 **0.8513±0.0147** 领先最强基线 OCSVM（0.5542）**+0.2971**；8 个基线配对 t 经 Holm 校正后 p 全部 <0.001；主方法是唯一把实测 FPR 压到目标附近的（1.11% vs 基线 5%–13%） | `route_a_baselines.py` / [baseline_matrix_summary.json](results/route_a/baseline_matrix_summary.json) |

### 同协议基线矩阵：显著优于基线（探索性）

`route_a_baselines.py` 在路线 A 的**完全相同协议**下重跑全部基线：同一批窗口（split 与冻结 V1 逐字节一致，`split_identical_to_frozen_v1: true`）、同 94 个良性校准窗、同 239 个测试窗、同一冻结 GPD 拟合器、两条阈值规则（各自 P95 与各自 GPD@1%）各算一遍。GPD@1% 工作点：

| 方法 | F1（5 种子均值±SD） | 实测 FPR |
|---|---:|---:|
| **路线 A 主方法（马氏+GPD）** | **0.8513±0.0147** | **1.11%±0.66%** |
| OCSVM（最强基线） | 0.5542±0.0000 | 9.60% |
| V1 完整模型（联合分数） | 0.5331±0.0616 | 13.03% |
| latent DMD | 0.5203±0.0593 | 13.03% |
| GNN-AE | 0.4578±0.0607 | 9.49% |
| LSTM-AE | 0.4110±0.0587 | 5.35% |
| DMD | 0.3714±0.0000 | 8.08% |
| Isolation Forest | 0.1842±0.0711 | 7.47% |

配对 t 检验（主方法 vs 各基线，5 种子，Holm 校正 8 次比较）：**全部显著**。对最强基线 OCSVM 差 +0.2971、t=+45.25、原始 p=1.43e-06、Holm p=9.99e-06；对 V1 完整模型差 +0.3182、Holm p=5.95e-04。注意两点：其一，**主方法是唯一从 GPD 校准中获益的**（基线从 P95 换到 GPD@1% 后 F1 全部下降），且是唯一把实测 FPR 压到目标附近的——同一名义规则下 F1 与 FPR 两个轴同时占优；其二，管线回验最大差 P95 对冻结 V1 为 5.55e-17、主方法对 evt 归档为 0.000e+00，说明同一浮点路径。

口径说明：OCSVM 分数恒为负，GPD 拟合前加常数平移；Q90 超出量对平移严格不变，恢复后的 u 已对未平移分位数断言相等，因此是**精确仿射改写**而非近似，已在 summary JSON 记录。**该显著性是已反复查看的 Friday 测试段上的探索性结果，主方法本身在此测试段上被选择过；确认级结论仍须按预注册在未查看数据上一次性评估。** 复现：`$env:PYTHONPATH='.gpu_env'; python route_a_baselines.py`（RTX 3060 约 166 秒）。

### 独立对账与负结果

`scripts/check_route_a.py` 只读冻结归档，不重训、不写输入，输出 `results/route_a/verification.json`：

```powershell
$env:PYTHONPATH='.gpu_env'; $env:PYTHONUTF8='1'
python -X utf8 scripts/check_route_a.py
python -X utf8 -m unittest discover -s tests -p 'test_*.py'
```

单元测试 `tests/test_route_a_verification.py`（33 例）钉住检查器自身依赖的性质：容差边界、NaN/±inf 拒收、错方向防假通过、ξ→0 指数极限、负支撑越界、LW/OAS 与 sklearn 一致、严格 `>` 判报警、零分母保护。全套 50 例通过。

必须与正结果同时读的负结果：

1. **归档不是约束最大似然。** GPD 拟合为“Q90 → 严格超阈 → PWM 初值 → 三起点 Nelder–Mead 有限停止 → 事后把 ξ 裁到 [−0.5,5] 且不重拟合 β”。270 个消融拟合中 **32 个（11.9%）** 落在下界；按固定 ξ=−0.5 重解尺度方程，阈值可偏离约 10%。对账通过只说明**归档可复现**，不说明归档点是最优解。
2. **含 K 无显著增益。** 配对 t=2.44、p=0.071、df=4，5 种子中 3 胜 2 平；no-K 的 AP/AUC 还略高。
3. **GPD 不是普适更好。** GPD@5% 与经验 P95 的 F1 几乎相同（0.6815 vs 0.6777）；两个对照分数（joint_full、scalar_rec）的 GPD@1% 均不如其自身 P95；平方欧氏距离上 P95 多数胜出。
4. **机制假说被否证。** 960 个逐节点边际 Shapiro 检验全部拒绝高斯，两臂都重尾；“K 使分数更接近高斯”不成立，详见 [koopman_mechanism.md](docs/koopman_mechanism.md)。
5. **容差是经验包络。** 检查器用一阶灵敏度把 `|Δξ|≤1e-7`、`|Δβ|≤1e-5` 传播成逐格阈值界，覆盖实测最大差并有约 2–4 倍余量，但**不是严格证明的误差界**，已在 verification.json 标注。

复现探索（RTX 3060）：`$env:PYTHONPATH='.gpu_env'; python maha_ablation.py; python bucket_sensitivity.py; python evt_calibration.py`；审计 `python scripts/check_dataset.py`。新数据到位后按预注册流程先 `prereg:` commit 再一次性密封评估。

## 代码与协议

| 模块 | 作用 |
|---|---|
| `data/split.py` | 严格数据加载、墙钟解析、时序划分、拟合段图与标准化 |
| `baselines/` | 五基线、完整模型与结构消融，统一 fit/score/predict |
| `detect/spectral_warning.py` | 因果五窗算子重拟合与谱匹配 |
| `detect/modal_attribution.py` | 正确非正规模态投影与残差空间载荷 |
| `evaluate/study_metrics.py` | 检测、事件、提前量、条件/端到端定位 |
| `study.py` | 主实验编排，固定配置并落盘 |
| `study_plots.py`、`scripts/replay.py` | 图表与静态离线系统 |

细节见 [评估协议](docs/protocol.md)、[数据协议](data/PROTOCOL.md)、[模型约定](baselines/METHOD.md)、[谱与模态方法](detect/METHOD.md)。

## 数据集与历史结果

仅 CIC-IDS-2017 完成真实验证。CAIDA/MAWI 在旧 `data/fetch.py` 中仅为占位，未验证。旧 `run_demo.py` 保留原型兼容入口，其自动回退、120 s `/24` 归因分类与本主实验协议不同，不能混用指标。旧 0.2953 为三类归因分类宏 F1，不是本表二值检测 F1。旧 Word/Markdown 为历史探索初稿，不代表当前硕士研究文稿。

本项目当前证据不足以保证盲审、毕业或发表。文稿与答辩材料应将方法收益、失败事件、单数据集、时间戳/流记录可获得性限制和哈希碰撞明确写出。没有 C2 真实案例，不以 DDoS/扫描替代声称完成 C2。

## 当前状态与待办（2026-12-21 更新，标清楚）

**已完成并已推送：**

- 独立对账检查器 `scripts/check_route_a.py` 五段全过，`results/route_a/verification.json` 已生成（含输入 SHA256、实测最大差、传播界、估计量口径声明）。
- 单元测试 `tests/test_route_a_verification.py` 33 例 + 全套 50 例通过。
- 论文表 6-3 十八格回填完毕，正文占位符清零；§2.5 加入两篇已核验的 Koopman 控制文献 [25][26]（Crossref 元数据 + Semantic Scholar 摘要双重核验）并划出适用边界。
- 同协议基线矩阵：主方法对全部 8 个基线 Holm 校正后 p<0.001（详见上节）。
- Word/PDF 重建（51 页、geometry_errors=0），五图重建。

**明确未完成，不得声称已完成：**

1. **论文扩写**：当前中文正文约 2.1 万字，目标五至六万字，待写（约需补第 2/4/5 章理论与系统细节、第 6 章基线矩阵小节）。
2. **文稿构建脚本有三处已发现未修的排版缺陷**：`scripts/build_documents.py` 硬编码了旧 V1 中文摘要（F1 0.5691 那版）、旧英文 Abstract 与旧目录标题（第二至六章均为路线 A 重构前的标题、缺附录B）；`docs/thesis.md` 内的摘要/Abstract/目录因此在 Word 中不生效。修复前**当前 Word/PDF 的摘要与目录是过期的**。
3. **逐页目视复核未做**：`audit_pdf.py` 只查几何（51 页、4 图、geometry_errors=0），`visual_review: False`。
4. **预注册密封评估未执行**：首选新数据未到位（外网下载全断：UNSW 503、unb.ca 自签证书劫持、archive.org 超时；本地 CIC-IDS-2017 另有 5 天从未使用的数据可用作候选，但按 `docs/preregistration.md` §9 需先修订预注册）。基线矩阵与主结果的显著性均为**已查看测试段上的探索性结论**。
