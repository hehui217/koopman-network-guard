# Koopman-Network-Guard

基于深度 Koopman 算子的网络流量时空图异常检测与网络攻击分析系统。

> 适用场景：成都大学物联网工程期末项目 / 南京邮电大学物联网学院考研复试展示 / 期刊投稿  
> 零硬件：全部在电脑上运行，数据来自公开网络流量数据集（CIC-IDS-2017、CAIDA、MAWI 等），无 API Key，无网络或无数据集时自动回退合成网络流量，保证 100% 可运行。

## 核心思想

把网络流量建模为**时变加权图**（节点=IP/网段，边=流量大小与连接关系），用图神经编码器捕捉空间拓扑，再用深度 Koopman 自编码器在高维可观测空间学习线性演化算子 K：

- **Encoder**：将原始流量观测 `X_t` 提升到高维可观测空间 `Z_t`
- **Koopman 算子 K**：在高维空间做线性演化 `Z_{t+1} ≈ K · Z_t`
- **Decoder**：将高维状态投影回原始空间得到重构值 `X̂_t`
- **异常评分**：`s_t = ||X_t - X̂_t||² + λ·||Z_{t+1} - K·Z_t||²`，重构误差大即判定为异常/攻击
- **攻击分析**：Koopman 特征值谱漂移作为早期预警，模态分解辅助定位攻击源头

覆盖攻击类型：DDoS/DoS、端口扫描、暴力破解、僵尸网络 C2 心跳、流量劫持。

## 项目结构

```
koopman-network-guard/
├── README.md
├── requirements.txt
├── config.yaml
├── run_demo.py                 # 一键运行：取数/合成→建图→训练→检测→评估→画图
├── data/
│   ├── __init__.py
│   ├── fetch.py                # 公开网络流量数据源接口（CIC-IDS/CAIDA/MAWI）
│   └── synthetic.py            # 合成网络流量（fallback，无网络也能跑）
├── graph/
│   ├── __init__.py
│   └── builder.py              # 时空图构建（IP/网段节点 + 流量边）
├── koopman/
│   ├── __init__.py
│   ├── dmd.py                  # 经典 DMD 基线
│   ├── deep_koopman.py         # 深度 Koopman 自编码器 (PyTorch)
│   ├── trainer.py              # 训练循环
│   └── predictor.py            # 多步滚动预测
├── detect/
│   ├── __init__.py
│   └── scorer.py               # 异常评分、攻击类型映射、特征值谱监测
├── evaluate.py                 # ROC/PR、AUC、检测延迟、与基线对比
├── viz.py                      # Matplotlib 可视化
└── outputs/                    # 运行产出（图表与指标）
```

## 快速开始

```powershell
# 1. 进入项目目录
cd E:\新建文件夹 (3)\koopman-network-guard

# 2. 安装依赖
pip install -r requirements.txt

# 3. 一键运行演示（无需下载数据集，无网络也能跑）
python run_demo.py
```

运行结束后，在 `outputs/` 目录查看：
- `anomaly_score_curve.png`：异常分数时间序列与攻击窗口标注
- `roc_pr_curve.png`：ROC 曲线与 PR 曲线
- `koopman_spectrum.png`：Koopman 算子特征值谱随时间变化
- `topology_heatmap.png`：网络拓扑异常热力图
- `metrics.json`：AUC-ROC、AUC-PR、F1、检测延迟、与 DMD/LSTM-AE 对比表

## 考研答辩 / 论文谈资

| 模块 | 可讲内容 |
|---|---|
| 时空图建模 | IP/网段作为节点，流量特征作为边权重，GCN 捕捉空间拓扑 |
| 深度 Koopman 算子 | 非线性网络流量提升到高维线性空间，算子 K 的学习与特征值谱可解释性 |
| 网络攻击检测 | DDoS、端口扫描、暴力破解、C2 心跳的流量特征表现与检测机制 |
| 可量化指标 | AUC-ROC、AUC-PR、检测延迟、与经典 DMD / LSTM-AE 的误差对比 |
| 纯软件落地 | 零硬件依赖，公开数据集或合成数据，笔记本即可现场演示，答辩 100% 可复现 |

## 投稿建议

- 中文核心：《计算机网络》、《物联网杂志》、《自动化学报》
- IEEE 期刊：IEEE Access（快）、IEEE Sensors Journal（中等）
- 会议：CCC、CCDC、IEEE ICC/GLOBECOM（Workshop/Poster）
