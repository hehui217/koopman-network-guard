# Koopman-Network-Guard

基于深度 Koopman 算子的网络流量时空图异常检测与网络攻击分析系统。

> 适用场景：成都大学物联网工程期末项目 / 期刊投稿  
> 核心数据：CIC-IDS-2017 真实流量子集（Monday BENIGN + Friday DDoS/端口扫描），GPU 加速（RTX 3060 Laptop 6GB，torch 2.13.0+cu126）  
> 合成数据：仅用于快速功能验证（无数据集/无网络时自动回退，100% 可运行），**不作为论文主结果**

## 核心思想

把网络流量建模为**时变加权图**（节点=IP/网段，边=流量大小与连接关系），用图神经编码器捕捉空间拓扑，再用深度 Koopman 自编码器在高维可观测空间学习线性演化算子 K：

- **Encoder**：将原始流量观测 `X_t` 提升到高维可观测空间 `Z_t`
- **Koopman 算子 K**：在高维空间做线性演化 `Z_{t+1} ≈ K · Z_t`
- **Decoder**：将高维状态投影回原始空间得到重构值 `X̂_t`
- **异常评分**：`s_t = ||X_t - X̂_t||² + λ·||Z_{t+1} - K·Z_t||²`，重构误差大即判定为异常/攻击
- **攻击分析**：Koopman 特征值谱漂移作为早期预警，模态分解辅助攻击类型归因

覆盖攻击类型：DDoS、端口扫描（CIC-IDS-2017 子集已验证）；框架预留 CAIDA/MAWI 接口（未验证，见下方数据集说明）。

## 项目结构

```
koopman-network-guard/
├── README.md
├── requirements.txt
├── config.yaml                  # 实验配置（数据源/窗长/设备/超参）
├── run_demo.py                  # 一键运行：取数/合成→建图→训练→检测→评估→画图
│     --mode detection   # 异常检测（合成数据快速验证 / CIC-IDS-2017 检测）
│     --mode attribution # 攻击类型可解释归因（CIC-IDS-2017 论文主结果）
│     --mode ablation    # GCN/MLP × top_k × seed 消融
├── data/
│   ├── __init__.py
│   ├── fetch.py                 # 公开网络流量数据源接口（CIC-IDS-2017 已验证；CAIDA/MAWI 为接口预留，未验证）
│   └── synthetic.py             # 合成网络流量（fallback，无数据集也能跑）
├── graph/
│   ├── __init__.py
│   └── builder.py               # 时空图构建（IP/网段节点 + 流量边；standardize_train_test 防泄漏）
├── koopman/
│   ├── __init__.py
│   ├── dmd.py                   # 经典 DMD 基线
│   ├── deep_koopman.py          # 深度 Koopman 自编码器 (PyTorch，GCN/MLP 编码器)
│   ├── trainer.py               # 训练循环（早停 + LR 调度 + 检查点）
│   └── predictor.py             # 多步滚动预测
├── detect/
│   ├── __init__.py
│   ├── scorer.py                # 异常评分、攻击类型映射、特征值谱监测
│   ├── modal_scorer.py          # Koopman 模态归因评分器（方向二）
│   └── refit_monitor.py         # 在线 Koopman 算子重拟合 + 标定 fa ≈ α（定理 A/D 落地）
├── evaluate/
│   ├── __init__.py
│   └── attribution.py           # 归因统计评估（Kruskal-Wallis + BH-FDR + ε² + 基线对比）
├── viz.py                       # Matplotlib 可视化
└── outputs/                     # 运行产出（图表与指标）
```

## 快速开始

```powershell
# 1. 进入项目目录
cd E:\新建文件夹 (3)\koopman-network-guard

# 2. 安装依赖
pip install -r requirements.txt

# 3. 合成数据快速验证（无需下载数据集，无网络也能跑，约 1 分钟）
python run_demo.py --mode detection --seed 42

# 4. CIC-IDS-2017 真实数据归因实验（论文主结果，GPU 加速，约 10-20 分钟）
#    需先将 CIC-IDS-2017 CSV 放至 E:\datasets\CIC-IDS-2017\TrafficLabelling，
#    并设置 PYTHONPATH 指向已解压的 torch cu126 目录（见 config.yaml train.device=cuda）
$env:PYTHONPATH='.gpu_env'
python run_demo.py --mode attribution --seed 42
```

运行结束后，在 `outputs/` 目录查看：
- `outputs/metrics.json`：合成数据检测指标（AUC-ROC、AUC-PR、F1、检测延迟、与 DMD/LSTM-AE/Isolation Forest 对比）
- `outputs/attribution/`：CIC-IDS-2017 归因实验主结果
  - `attribution_report.json`：Kruskal-Wallis + BH-FDR + ε² 单变量显著性
  - `baseline_comparison.json`：模态特征 vs 仅残差 vs DMD 基线对比
  - `exp_attribution.json`：完整实验记录（配置、类别分布、测试窗索引与标签）
  - `effect_size_matrix.png`、`modal_energy_heatmap.png`、`spectral_distribution.png`、`koopman_spectrum.png`

## 数据说明（诚实声明）

| 数据集 | 接口状态 | 是否用于论文主结果 | 说明 |
|---|---|---|---|
| CIC-IDS-2017 | 已验证（`fetch_cic_ids_2017`） | **是** | Monday BENIGN 作为训练/标定正常段，Friday DDoS+端口扫描作为测试攻击段；窗长 120 s，每文件 20000 条记录，共 122 个窗口（正常 98 / DDoS 11 / 端口扫描 13） |
| CAIDA | 接口预留（`fetch_caida_trace` 返回 `None`） | 否 | 尚未接入真实 PCAP/NetFlow 数据，不作为论文结果 |
| MAWI | 接口预留（`fetch_mawi_trace` 返回 `None`） | 否 | 尚未接入真实工作点流量数据，不作为论文结果 |

**框架设计了多数据集接口，但本文仅在 CIC-IDS-2017 上完成了验证。** 如审稿人关注泛化性，可在后续工作中补 CAIDA 或 MAWI 子集实验，而不是一开始就铺开未验证的声明。

## 主要实验结果（CIC-IDS-2017 子集，GPU 加速）

以下数字均来自 `python run_demo.py --mode attribution --seed 42` 在真实 CIC-IDS-2017 数据上的实际运行，未编造。

### 样本与类别分布

| 类别 | 编号 | 样本数 | 占比 |
|---|---|---:|---:|
| 正常 (BENIGN) | 0 | 98 | 80.3% |
| DDoS | 2 | 11 | 9.0% |
| 端口扫描 (PORTSCAN) | 3 | 13 | 10.7% |
| 总计 | 3 | 122 | 100% |

### 主结果：模态特征可区分性（Kruskal–Wallis + BH-FDR，α=0.05）

| 基线/方法 | 特征维度 | 显著特征数 | 多变量 cv_f1_macro | 随机猜测基准 |
|---|---:|---:|---:|---:|
| Koopman 模态特征（本文） | 58 | **0** | **0.2953** | 0.3333 |
| 仅残差基线（重构+Koopman 残差） | 2 | 1 | 0.2953 | — |
| DMD 基线 | 1 | 1 | 0.3366 | — |

**关键发现**：58 维 Koopman 模态特征中 **0 个经 BH-FDR 校正后显著**（最小原始 p=0.0442，校正后 p_adj=1.0），多变量宏观 F1=0.2953（低于随机猜测 0.3333），DDoS 与端口扫描类召回率均为 0。对比基线中，仅残差基线有 1 个显著特征（ε²=0.0762，p=0.00396，p_adj=0.0079），DMD 基线有 1 个显著特征（ε²=0.0393，p=0.0355）。

> 这是一个**负结果**：在当前协议与子集条件下，Koopman 模态特征未能提供足够的攻击类型归因证据。负结果已如实报告，并分析了混合窗标签、样本量不足、弱信号攻击缺失等局限，作为未来改进方向。合成数据上的原型结果（cv_f1≈0.44，15/58 特征显著）**不作为论文结论依据**。

### 运行环境（实测）

| 项 | 实测值 |
|---|---|
| GPU 硬件 | NVIDIA GeForce RTX 3060 Laptop GPU，6GB 显存 |
| 驱动版本 | 560.81 |
| CUDA 版本 | 12.6（wheel 自带） |
| PyTorch 版本 | 2.13.0+cu126 |
| cuda.is_available() | True |
| 设备数 | 1 |

## 考研答辩 / 论文谈资

| 模块 | 可讲内容 |
|---|---|
| 时空图建模 | IP/网段作为节点，流量特征作为边权重，GCN 捕捉空间拓扑；`standardize_train_test` 仅用训练段统计量，防测试段信息泄漏 |
| 深度 Koopman 算子 | 非线性网络流量提升到高维线性空间，算子 K 训练后固定，特征值谱可解释性 |
| 网络攻击检测 | DDoS、端口扫描的流量特征表现与检测机制；仅正常数据训练，攻击标签仅用于最终评估 |
| 可量化指标 | AUC-ROC、AUC-PR、检测延迟、与 DMD/LSTM-AE/Isolation Forest 的误差对比；Kruskal-Wallis + BH-FDR + ε² 效应量 |
| 纯软件落地 | 零硬件依赖，公开数据集或合成数据，笔记本即可现场演示，答辩 100% 可复现 |

## 投稿建议

- 中文核心：《计算机网络》、《物联网杂志》、《自动化学报》
- IEEE 期刊：IEEE Access（快）、IEEE Sensors Journal（中等）
- 会议：CCC、CCDC、IEEE ICC/GLOBECOM（Workshop/Poster）
