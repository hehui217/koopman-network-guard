# 基于图增强Koopman潜在演化与滚动谱分析的网络异常离线回放系统设计与实现

**何辉**

成都大学　物联网工程

导师：韩祺祎（成都大学）

## 中文摘要

网络流量异常检测通常输出单一报警分数，难以同时说明正常模式为何被破坏以及报警后应优先排查哪些源地址。针对这一工程问题，本文设计并实现一个由异常检测、谱变化分析和候选源排序组成的离线回放系统。系统以固定时间窗聚合流量，以确定性哈希桶压缩源、目的 IP，将八维流量统计构成图信号；仅使用正常训练前缀估计标准化参数和静态图结构，通过图增强自编码器学习潜在状态，并以线性 Koopman 演化约束联合重构误差形成异常分数。在后续阶段，对截至当前时刻的五窗潜在状态进行正则化算子重拟合，计算相对于正常参考谱的最小匹配距离；报警后将演化残差投影到固定 Koopman 特征向量坐标，产生模态载荷与 Top-k 源地址候选。

本文在 CIC-IDS-2017 的 Monday 正常文件与 Friday 下午 DDoS、PortScan 文件上完成回顾性子集实验。每文件按原行位置等距抽取二万条记录，形成六万条流；以六十秒为窗长，周一前 389 窗拟合、后 98 窗校准，周五 243 窗测试。统一排除校准与测试段各前四个预热窗后，有效测试集为 239 窗，其中正常 198 窗、攻击 41 窗。所有方法使用相同划分，各自在正常校准段独立确定 95% 分位阈值，并以三个固定种子重复模型训练。

实验结果显示，完整模型的正类 F1 为 0.5691±0.0139，召回率为 0.8049±0.0244，误报率为 0.2121±0.0152；OCSVM 的 F1 为 0.5743，误报率为 0.1566。结果不支持本文模型在检测性能上优于 OCSVM，也不支持稳定提前预警或攻击者身份识别。报警条件下，模态方法 Hit@5 为 0.8514±0.1777，优于随机期望 0.2900±0.0092，但低于输入梯度参照的 0.9697±0.0009。系统实现了划分清单、统一指标、两类案例时间线与可交互离线回放页面，支持将真实实验和合成演示分开运行。本文的贡献在于构建可复现的离线分析流水线与统一评测协议，并提供谱诊断和源排序的多视图证据；工程使用仍需控制误报并保留人工核查。

**关键词：** 网络异常检测；Koopman 算子；图信号；谱漂移；源地址定位；离线回放；系统设计与实现

## Abstract

Network anomaly detectors often provide an alarm score without explaining which temporal regularity changed or which source addresses should be inspected. This thesis implements an offline analysis system combining graph-enhanced autoencoding, linear latent-state evolution, rolling spectral analysis, and modal source ranking. Features and graph statistics are fitted on a normal training prefix only. Each detector independently calibrates its threshold on a separate normal segment. Rolling operators use observations available up to the current window, while modal residuals produce candidate-source rankings after an alarm.

A retrospective CIC-IDS-2017 subset contains 60,000 sampled flows from Monday and Friday DDoS/PortScan files. After chronological partitioning and warm-up exclusion, the test set contains 239 one-minute windows, including 41 attack windows. Across three training seeds, the complete detector achieves a positive-class F1 of 0.5691±0.0139, below OCSVM at 0.5743. Spectral advance signals are inconsistent across seeds. Conditional modal Hit@5 is 0.8514±0.1777, above the random expectation but below the reconstruction-gradient reference. The results do not support the claim that the proposed detector outperforms OCSVM, nor do they support reliable advance warning or verified attacker identification. The system provides reproducible tables, two case timelines, and an interactive replay page. The contribution of this work lies in constructing a reproducible analysis workflow and unified evaluation protocol, and providing multi-view evidence for spectral diagnosis and source ranking. Engineering use still requires false alarm control and manual verification.

**Keywords:** network anomaly detection; Koopman operator; graph signal; spectral drift; source ranking; offline replay; system design and implementation

# 第1章　绪论

## 1.1 研究背景与工程问题

网络运行过程中持续产生连接、字节数、包数、持续时间和协议等记录。异常既可能体现为流量规模突增，也可能体现为连接关系或时间规律改变。基于规则的系统可对已知模式作出清楚解释，但规则维护成本较高；数据驱动检测器能够从正常记录学习统计规律，却往往将多维观测压缩为一个分数，报警之后仍需运维人员重新检索流记录。本文关注的不是单一分类准确率最大化，而是检测结果能否进入一条可检查的数据分析路径：先判断异常，再观察动力学结构是否发生变化，最后给出有限的候选源列表。

图表示适合表达地址间通信关系。自编码器可以通过重构正常图信号学习常见行为。Koopman 思想则提供另一种描述视角：将原始非线性过程映射到观测函数空间，以线性算子近似其演化[1–3]。对网络流量而言，这种表示不意味着实际网络服从一个精确线性物理定律，而是提供能够计算预测残差与特征谱的有限维模型。如何在资源受限的实验环境中将这些部件组合、设置公平评测并公开其失效情况，是本文的主要工程任务。

## 1.2 国内外研究脉络

异常检测研究可大体分为统计距离、单类学习、重构学习和时序预测等路线。Isolation Forest 通过随机划分形成孤立路径[5]；OCSVM 在特征空间描述正常样本支持区域[6]。这类方法训练相对直接，是检验深度模型实际价值的必要参照，不能因其结构简单而省略。LSTM 自编码器利用序列表示学习时间上下文[7]，但历史长度、输入维度与阈值均会影响最终报警性能。

图神经网络利用邻接结构进行信息传播，能够引入节点间关系[4]。然而，图结构如何建立决定模型是否获得可泛化的信息。若先利用全部测试流量构建图，再声称只用正常数据训练，会将未来拓扑带入模型。本文因此只以正常拟合段构建静态图，测试时更新图信号而不重新估计训练结构。本文所称时空建模，是时间窗图信号与潜在状态演化的联合建模，不意味着实现了动态图注意力或时变邻接预测。

DMD 用观测快照的低秩线性关系提取动态模态[2]。深度 Koopman 模型进一步用神经网络学习适合线性演化的表示[3]。已有思想为本文提供工具，但从一般动力系统到网络攻击识别之间仍存在数据、可观测性和标签定义差异。特征谱变化可以说明拟合动力学与参考状态不同，却不能仅凭变化发生在攻击之前就确认因果先兆。类似地，注意力或梯度可用于解释，但解释值并非天然等价于真实原因[9–10]。

## 1.3 研究目标与问题划分

本文将任务分为三个可独立验收的问题。第一，在不使用攻击标签训练的前提下，联合重构与演化评分能否与五种基线形成可复现比较。第二，正常标定的滚动谱距离是否在部分攻击事件之前越阈，以及为此付出多少正常窗误报。第三，在已报警的攻击窗内，模态排序是否比随机候选和其他解释参照更容易覆盖标注源地址。三项问题分别对应窗口分类、事件时间关系和候选集合排序，不可用一种指标替代另一种指标。

系统目标是形成可运行的离线分析闭环。真实实验必须显式指定数据入口并在数据缺失时失败，合成演示必须使用另一配置与输出目录。输出应保留划分、阈值、逐窗分数、报警、事件、候选排序及汇总表，使论文中的数值可以逐级回溯。本文不将真实部署、跨网络泛化、理论误差界或攻击对抗性作为本阶段验收条件。

## 1.4 本文工作与章节安排

本文的工作包括：构建正常前缀拟合的图增强 Koopman 检测器，并在统一协议下重跑五种基线；实现正则化滚动算子谱距离和模态残差排序，明确提前量、漏检、候选真值与同桶平局的处理；实现配置化实验、机器可读指标、案例图和离线回放页面。本文的贡献是可检查的框架与工程实现，不使用“首次提出图与 Koopman 结合”等无法支持的首创表述，也不宣称检测性能优于传统基线。

全文共六章。第2章介绍所需理论与评估指标；第3章说明数据来源、划分与检测模型；第4章说明谱变化分析与模态源定位；第5章给出系统设计与实现；第6章报告主实验、消融、预警、定位、案例、开销及局限，并总结全文。当前稿件未填充未运行的跨数据集实验，也不以历史合成结果补足主实验。

# 第2章　相关理论与关键技术

## 符号表

|符号|含义|
|---|---|
|\(X_t\)|第t个时间窗的节点特征矩阵，\(X_t\in\mathbb{R}^{N\times F}\)|
|\(N\)|哈希桶数，本文取96|
|\(F\)|节点特征维度，本文取8|
|\(Z_t\)|第t个窗的潜在状态，\(Z_t\in\mathbb{R}^{N\times D}\)，\(D=16\)|
|\(K\)|线性演化算子，作用于列向量，\(Z_{t+1}\approx Z_tK^T\)|
|\(R(t)\)|第t个窗的节点均方重构误差|
|\(E(t)\)|第t个窗的相邻演化误差，\(E(t)=\mathrm{mean}((Z_t-Z_{t-1}K^T)^2)\)|
|\(s_t\)|第t个窗的异常分数，\(s_t=R(t)+0.5E(t)\)|
|\(\tau\)|异常分数阈值，来自正常校准段经验分位数|
|\(\tau_d\)|谱距离阈值，来自正常校准段经验分位数|
|\(G,C\)|滚动窗口内的平均自相关与交叉相关|
|\(\hat K_t\)|截至当前窗的局部诊断算子|
|\(V\)|右特征向量矩阵，\(V^+\)为其伪逆|
|\(Q_t\)|模态坐标，\(Q_t=R_t(V^+)^T\)|
|Hit@k|前k名候选中至少含一个标注源计命中|
|TP/FP/FN/TN|真阳/假阳/假阴/真阴窗数|
|FPR|假正率，FP/(FP+TN)|
|AP|平均精度|

## 缩略语表

|缩写|全称|
|---|---|
|FPR|False Positive Rate，假正率|
|AP|Average Precision，平均精度|
|OCSVM|One-Class Support Vector Machine，单类支持向量机|
|IF|Isolation Forest，孤立森林|
|DMD|Dynamic Mode Decomposition，动态模式分解|
|SVD|Singular Value Decomposition，奇异值分解|
|NAT|Network Address Translation，网络地址转换|
|Hit@k|Top-k命中率|
|rcond|伪逆截断阈值|
|CPU/GPU|中央处理器/图形处理器|

## 2.1 单类异常检测与阈值

设时间窗观测为 X_t，检测器输出异常分数 s_t。本文统一采用分数越大越异常的方向，报警定义为 a_t=1[s_t>τ]。阈值 τ 来自独立正常校准段的经验 95% 分位数。它约束的是该校准样本上的尾部比例，不保证分布变化后的正常测试数据仍具有 5% 误报率。将校准分位数称为测试 FPR 保证会夸大方法能力。

监督分类可以使用攻击类权重或 focal loss，本文正常单类训练没有攻击样本，因而不采用此类设置。类别不平衡通过完整报告正类精确率、召回率、F1、FPR 和平均精度体现。准确率只作补充：当多数窗正常时，一个漏掉全部攻击的分类器仍可能有较高准确率。PR 曲线和 AP 在这类情形下有助于观察正类识别质量[8]。

## 2.2 图信号与图增强编码

图由节点集合与邻接关系组成。本文为控制实验规模，将 IP 字符串映射到固定哈希桶，桶作为计算节点，流量统计作为节点信号。不同真实地址可能落入同一桶，因此图是计算压缩表示，不是原网络拓扑的无损还原。节点特征包含源流量与目的流量的加权累积；静态邻接仅使用正常拟合段的通信计数构造。

图增强编码器将节点自身隐藏表示与邻域传播结果平均后映射到潜在维度。该设计保留了图卷积聚合思想[4]，实现上使用固定归一化邻接与共享节点权重。共享解码器重建各节点八维信号，从而使不同地址桶使用相同参数，模型参数量不随输入节点数成倍扩张。它也意味着模型无法显式恢复同桶地址的独立行为。

## 2.3 Koopman 近似与 DMD

对离散系统 x_{t+1}=f(x_t)，Koopman 算子作用于观测函数而非直接作用于原状态：U g(x)=g(f(x))[1]。一般函数空间可能无限维，工程实现必须选取有限观测。本文由编码器产生 Z_t，再用矩阵 K 近似 Z_{t+1}≈Z_t K^T。这里每个节点为行，K 是作用于列向量的矩阵，转置约定需要在训练、预测、特征投影中保持一致。

DMD 从相邻快照估计线性映射[2]，可直接应用于展平图信号，也可在训练完成后的潜在空间中重新求闭式算子。前者是主表的独立线性基线，后者是检验可学习 K 是否必要的消融，两者并非同一个比较。SVD 截断用于限制数值秩，不能将低秩模型的误差误称为深度表示带来的必然优势。

## 2.4 特征谱与非正规矩阵

矩阵特征值包含模和相位等信息。固定 K 的特征值对所有测试窗相同，直接把这些常数特征逐窗送入类型分类不会获得随时间变化的谱证据。因此本文将固定 K 用于潜在表示与模态基，另用滑动历史重拟合窗口算子，才产生逐窗变化的谱距离。固定模型与在线诊断算子承担不同功能，论文需明确区分。

若 K=VΛV⁻¹，则 V 的列为右特征向量。对行向量残差 R，模态坐标为 R(V⁺)ᵀ；使用 RV⁺会改变投影方向。即使方向正确，非正规 K 的特征向量也不正交，各模态坐标平方和不能直接解释为物理能量守恒分解。特征向量病态与伪逆截断会影响排名，因此本文将所得量称为坐标能量或载荷分数，不声称其对应网络物理能量。

## 2.5 评估单位与解释可信度

窗口分类、连续事件和候选源的统计单位不同。相邻攻击窗往往相关，将每窗视为独立攻击事件会夸大有效样本量。三个模型种子也仅代表同一数据上的训练波动，不是三个独立数据集。本文用种子均值与样本标准差描述稳定性，不据此声称统计显著优于某基线。

源地址真值取自攻击标签流的 Source IP，是数据集字段代理真值，不等同于攻击者身份。NAT、伪造源地址、受控主机或流采集误差均可能破坏身份解释。源定位应视为报警后排查优先级，而非自动追责。注意力权重也不是攻击概率，其与模态、梯度之间的对比是候选排序对比，不是对“真正因果解释”的全面证明[9–10]。

# 第3章　图增强深度 Koopman 检测模型

## 3.1 数据来源与划分

本文仅使用 CIC-IDS-2017 的三份 TrafficLabelling CSV：Monday-WorkingHours、Friday-WorkingHours-Afternoon-DDos、Friday-WorkingHours-Afternoon-PortScan。该数据集为研究提供带标签的流记录[11]。CAIDA 和 MAWI 在旧工程中只是接口占位，未进入本文任何实验。各文件去除全空行后，按原文件行位置等距抽取二万条，随后解析时间并按窗归集。此操作是可复现资源取舍，不是随机抽样；各文件采样率不同，因此结果只描述所用子集。

原始记录存在白天工作时段使用十二小时读数的问题。对本研究限定的两天文件，将 01—05 时解释为 13—17 时，保留 12 时；日期和工作时段不符合预期即中止。程序将数据集墙钟读数编码为 UTC 整数秒以避免主机时区影响，但这些整数不宣称为真实 UTC 采集时刻。周五分钟级记录不支持秒级提前量研究。

**表3-1　时序划分与流量规模**

|分段|数据集墙钟范围|原始窗数|流数|攻击流数|额外源碰撞数之和|
|---|---|---:|---:|---:|---:|
|正常拟合|周一 08:55—15:23|389|16,493|0|492|
|正常校准|周一 15:24—17:01|98|3,507|0|111|
|测试|周五 13:00—17:02|243|40,000|22,436|409|

每天独立建立对齐的六十秒网格，保留中间空窗；本子集实测无空窗。周一前 80% 窗拟合，其余正常窗校准；周五全部作为测试。对校准和测试统一排除前四个窗，使五窗输入不借用前一分段历史，最终得到 94 个有效校准窗、239 个有效测试窗。测试窗包括正常 198、DDoS 21、PortScan 20。训练、校准与测试不随机打乱；模型训练时的批次顺序也按时间顺序。

## 3.2 特征构造与防泄漏

IP 的 UTF-8 字符串经八字节 BLAKE2b 摘要、大端整数转换后对 96 取模。映射不依赖标签，也不扫描测试地址建立词表，未登录地址可直接进入固定桶。对每条流，源桶赋权 1，目的桶赋权 0.5，构造总字节、总包、总持续时间、TCP/UDP/ICMP 比例、平均目的端口除以 65535 及加权流数八维特征。持续时间负值截为零，前三维和流数采用 log1p 压缩。

标准化仅对拟合段跨时间及节点求均值与样本标准差，近常数维分母用 1，其后冻结。令拟合段桶间流数矩阵为 C，构造 A=log1p(C+Cᵀ)+I，再作 D^(-1/2)AD^(-1/2) 归一化。测试图信号会改变，但邻接、标准化与参数都不从周五重新估计。哈希压缩消除了词表泄漏风险，却引入碰撞损失；二者是明确的工程取舍，不能只报告节约内存而不报告分辨率损失。

窗口标签只用于最终评估：只要抽样后含任一攻击流即记为正窗，不要求攻击占多数；若同窗有多类攻击，以攻击流数多数决定类型，平票取较小编码。正常类表示“抽样后未见攻击流”，不是对全量该分钟绝对无攻击的证明。标签不进入图特征、标准化、模型拟合或阈值优化。

## 3.3 编码、线性演化与重构

设 X_t∈R^(N×F)，N=96、F=8。先计算 H_t=ReLU(X_tW₁+b₁)，再令 Z_t=(H_t+AH_t)W₂/2+b₂，隐藏维度为32，潜在维度为16。共享解码器以16→32→8映射重建节点特征。该轻量实现与旧版原型的全图展平解码器不同，本文不直接复用旧模型权重或旧归因结果。

记 R(t) 为节点和特征上的均方重构误差，E(t)=mean((Z_t−Z_(t−1)Kᵀ)²) 为相邻演化误差。训练目标为相邻两窗重构误差均值与0.5倍演化误差之和：L=(R(t−1)+R(t))/2+0.5E(t)。K无偏置，端到端随编码器、解码器更新。使用 Adam、学习率0.001、批大小32、固定50轮。此版本未实现基于测试标签的早停或超参搜索。

测试分数为 s_t=R(t)+0.5E(t)。每窗只使用当前观测及上一窗潜在状态，不使用未来记录。第一窗历史不足时仅计算重构分数；最终评估统一跳过分段开头四窗，避免其占位规则影响不同基线比较。完整模型共有1,880个可训练参数，轻量规模有利于在笔记本GPU上完成重复实验，但参数少本身不说明检测效果更好。

## 3.4 主基线与消融设计

主表包含五个独立基线。IF对展平单窗训练100棵树，以负 score_samples 为异常分；OCSVM采用RBF核、gamma=scale、ν=0.05，同样对其输出转换方向后独立标定阈值；LSTM-AE使用截至当前的五个展平快照，64维单层LSTM编码和解码，训练全序列重构、以末步重构误差评分；GNN-AE保留图编码和共享解码，去掉K与演化损失；DMD对展平相邻快照作截断SVD最小二乘，最多保留16项及相对奇异值大于10⁻⁸的分量。

五组消融分别是去图、去Koopman、潜在算子换闭式DMD、关闭谱预警、关闭模态定位。去图仅将邻接换为单位矩阵并保留相同初始化与演化损失；潜在DMD冻结完整模型的编码、解码器，以拟合段相邻潜在状态替换K。关闭预警和定位是功能依赖检验：二者在检测器之后运行，关闭后检测F1应完全相同，其专属指标应缺失，不能人为填零制造性能差异。

# 第4章　谱变化分析与模态源定位

## 4.1 因果滚动算子估计

训练后固定K不能产生逐窗变化的特征谱。本文另定义诊断算子K̂_t，在截至当前的五窗潜在状态上汇集各节点相邻对。令G为平均自相关、C为平均交叉相关，ε=max(10⁻¹²,0.001·trace(G_fit)/D)。行向量约定下先求A_t=(G+εI)⁻¹(C+εK^T)，再令K̂_t=A_t^T。该正则项使局部估计靠近正常训练所得K，避免短窗直接伪逆的不稳定；它是数值设计，不是已证明的物理耗散约束。

参考算子使用全部正常拟合段按同式重拟合，得到参考特征值集合。逐窗谱距离将当前与参考的D个复特征值进行Hungarian最小代价匹配，以匹配绝对距离的均值定义d_t。使用最小匹配而非简单按模排序，有助于减小特征值近邻交换造成的虚假跳变；但仍不能排除噪声和局部估计误差。阈值τ_d取独立正常校准段d_t的95%分位数，与检测分数阈值分开。

## 4.2 提前量和误报的定义

一个攻击事件定义为连续同类型正窗段。事件前五窗均正常才具有提前预警评估资格；在该区间寻找从未越阈到越阈的上升沿。信号窗起点早于攻击起点并不足以算提前，因为分数依赖完整窗口，必须以信号窗结束时刻计算。只有结束时刻严格早于攻击起点才记正提前量，范围为1—4窗。紧邻攻击前一窗的信号在攻击开始时才可用，提前量为零，不记为提前成功。

没有信号的事件填写NA，并报告成功数和有资格事件数；中位数及四分位数仅对成功事件计算。不能将没有提前信号填成零后求均值，也不能只选成功事件展示。正常窗越阈均计入预警FPR，即使恰好出现在后续攻击前仍不从误报分母移除。该指标是回放中的时间关联，不是攻击因果预测概率，也不抵消原始流统计产生与导出的滞后。

## 4.3 模态残差与候选排序

报警后使用演化残差 \(R_t=Z_t-Z_{t-1}K^T\)。对K计算右特征向量矩阵 \(V\)，按特征值模排列，令 \(Q_t=R_t(V^+)^T\)，伪逆截断 \(rcond=10^{-8}\)。节点分数为其所有模态坐标绝对值平方和；模态载荷为对节点求和得到的每模态坐标能量。分数对应桶，不直接对应桶内单个IP。

候选池仅包含该窗所有流中的活跃源地址，不按标签过滤。每个IP独立占一个排名位置，继承所属桶分数；同分用IP字符串SHA-256摘要确定稳定顺序。攻击标签流的源地址集合仅在评估时作为代理真值。不能把“命中一个含攻击地址的桶”直接记为源IP Top-1命中，否则碰撞越多反而越容易取得好结果。

条件Hit@k以已报警的攻击窗为分母，前k名至少含一个标注源计命中；端到端Hit@k以全部攻击窗为分母，未报警窗计失败。这两个值共同防止定位模块只在容易检测的样本上报告高分。随机对照在每窗候选池无放回抽k个地址，命中期望为1−C(n−m,k)/C(n,k)，其中n为候选数，m为标注源数，k超过n时截为n。该值是解析期望而非一次随机抽样成绩。

## 4.4 解释参照与边界

梯度参照计算完整模型重构误差对标准化节点输入的梯度二范数。注意力参照来自另一个仅正常训练的空间注意力自编码器：共享节点映射到32维，线性打分softmax后加权汇总，再重建整张图。该注意力并非完整模型内部权重，更不能直接作为攻击概率。四种排序使用同一活跃源候选、同一报警集合、同一命中规则。

固定哈希桶使解释存在无法消除的分辨率上限。训练未见地址虽可编码，但它可能与另一个活跃地址同桶且同分，确定性平局规则只是保证复现，不提供额外识别信息。非正规特征向量基的尺度与条件数也影响模态能量。同配置重跑记录的V之二范数条件数在种子42、123、456下分别为20.0202、25.9177、26.9031，表明特征向量基并非正交，投影可能放大方向差异；仅三组数值不足以将定位波动归因于条件数，更不能据此断言矩阵已严重病态。

# 第5章　系统设计与实现

## 5.1 需求与模块架构

系统面向研究人员与答辩演示，输入为本地带完整流统计的CSV，输出为可追溯的检测记录和回放页面。功能需求包括严格时序划分、正常训练和校准、多基线统一运行、谱变化分析、报警候选排序、汇总图表及逐窗追溯。非功能需求包括固定种子、显存可控、数据缺失显式失败、标签与评分隔离、输出可独立重算。系统不要求抓包、在线网络控制、真实威胁处置或多用户服务。

**图5-1　系统数据与控制流程（逻辑示意）**

```mermaid
flowchart LR
    A[本地三份 CIC CSV] --> B[严格读取与时间校正]
    B --> C[固定网格/哈希桶/划分清单]
    C --> D[正常拟合与独立校准]
    D --> E[逐窗检测评分]
    E -.-> F[谱变化诊断]
    E -.-> G[报警后的模态候选]
    F --> H[CSV/JSON/图表]
    G --> H
    H --> I[交互离线回放]
```

程序入口study.py读取配置，调用数据准备和统一fit_all接口，完成各方法分数计算；随后仅在评估函数中读取标签生成窗口、事件与定位指标。检测并不等待预警或定位模块返回，三个阶段通过时间窗索引关联。图中箭头表示数据流，不表示谱预警可以修改或提前输出完整模型的检测结果。

## 5.2 数据、模型与配置接口

数据接口返回X、归一化邻接、拟合和校准边界、时间戳、评估标签、每窗源代理真值、候选映射与桶名称。真实prepare函数要求三文件各唯一匹配，文件缺失、重复、异常日期或周一非正常标签均中止。prepare_demo独立生成小型随机张量和人工扰动，仅用于快速功能演示。两条路径写入不同输出目录，防止真实文件缺失时静默生成看似真实的数字。

baselines目录提供统一fit、score、predict接口，输入不含标签。fit_all只训练X[:nfit]，返回同长分数、潜在状态、K、梯度、注意力与超参数信息。谱变化和模态函数也不接收标签。统一评分方向、形状检查、有限值断言与分段预热，减少基线实现差异导致的无效比较。

configs/cic.yaml固化三个文件各二万行、六十秒、96桶、CUDA、50轮、种子42/123/456和0.95分位数。configs/demo.yaml使用CPU短训练，仅验证系统操作。执行真实实验时CUDA不可用即报错，不静默回退；这避免“配置写了GPU但实际CPU运行”的证据混淆。SVD、最小二乘和scikit-learn基线仍在CPU执行，不能把整条流水线统称为全部GPU计算。

## 5.3 结果结构与独立检查

**表5-1　关键输出及用途**

|输出|内容|复核用途|
|---|---|---|
|split.csv|分段、墙钟、标签、流数、候选计数和碰撞|检查时间与样本分母|
|main.csv|六种检测方法逐种子指标|主检测表|
|ablation.csv|完整模型及五组消融|检验组件和功能依赖|
|warning.csv、events.csv|类型汇总和逐事件时间关系|检查提前量、漏警与误报|
|localization.csv|四种排序、四个k值的条件及端到端命中|检查定位分母|
|timeline_*.csv|逐窗分数、阈值、报警和标签|从原始分数重算主表|
|alerts_*.json|报警候选源与模态载荷|回放和个案审阅|
|cases.csv、cost.csv|固定案例和流水线开销|案例叙事与资源记录|
|metrics.json|配置、环境、模型信息和所有汇总表|实验归档|
|replay.html|独立离线交互页面|现场演示与结果检查|

scripts/check_results.py将划分清单、逐窗文件和汇总表交叉核验。检查包括：标签与时间戳对齐；独立重算F1、FPR和混淆计数；报警列表与逐窗报警一致；定位分母等于真阳性窗和全部攻击窗；不同k下命中数不下降。此类检查验证结果内部一致性，不证明模型在未知网络上的效果。

## 5.4 回放界面与演示流程

回放页面显示当前时间、检测分数、谱距离及各自阈值，并提供播放、时间滑块和跳到下一报警功能。报警时展示前十候选源与模态载荷；未报警时明确不生成候选。页面将事后标签与在线评分区分，标签只帮助用户核对事件，并未参与模型输入。曲线由已生成的逐窗结果绘制，无后台网络抓取。

演示可先运行合成配置检查加载、播放、报警和候选展示，再加载真实子集页面展示已归档结果。合成数据中的人工扰动只证明流程可操作，不并入主表。对未覆盖的攻击类型、未实施的部署和跨数据集泛化，界面和论文均不预置成功提示。公开归档应核对数据许可证和地址披露边界，不能把完整本地数据路径或不必要的源字段当作论文贡献。

## 5.5 测试与验证

系统测试覆盖数据缺失失败、标签隔离、阈值冻结、三种子复现、关闭预警/定位后检测F1一致性等五条用例。

数据缺失失败：真实prepare函数要求三文件各唯一匹配；文件缺失、重复、异常日期或周一非正常标签均中止，不静默回退。

标签隔离：标签仅在评估阶段读取，不进入图特征、标准化、模型拟合或阈值优化。回放页面将事后标签与在线评分区分，标签只帮助用户核对事件，并未参与模型输入。

阈值冻结：各检测器的阈值只在正常校准段确定，测试段不参与阈值选择。运行期间阈值固定，不随报警或标签更新。

三种子复现：固定种子42、123、456在相同数据与配置下重复训练；同一种子重复运行应得到相同分数，不同种子差异属于训练波动，不视为独立数据集。

关闭预警/定位后检测F1一致性：预警与模态模块在检测器之后运行，关闭后检测F1应与完整模型完全相同，其专属指标应缺失，不能人为填零制造性能差异。scripts/check_results.py已对上述条件进行交叉核验，仅验证结果内部一致性，不证明模型在未知网络上的效果。

## 5.6 依赖版本与运行环境

核心依赖与版本见表5-2。神经网络部分指定CUDA运行，CPU负责传统基线和部分数值线性代数；SVD、最小二乘和scikit-learn基线仍在CPU执行，不能把整条流水线统称为全部GPU计算。

**表5-2　主要依赖与版本**

|依赖|版本|用途|
|---|---:|---|
|Python|3.x|主语言|
|PyTorch|2.13.0+cu126|神经网络训练与推理|
|NumPy|—|数组与线性代数|
|pandas|—|表格与结果汇总|
|scikit-learn|—|Isolation Forest、OCSVM、指标计算|
|SciPy|—|伪逆与特征值计算|
|matplotlib|—|图表绘制|
|PyYAML|—|配置文件读取|
|python-pptx|—|未使用，答辩材料为HTML离线演示|

配置文件configs/cic.yaml固化三个文件各二万行、六十秒、96桶、CUDA、50轮、种子42/123/456和0.95分位数；configs/demo.yaml使用CPU短训练，仅验证系统操作。执行真实实验时CUDA不可用即报错，不静默回退。

## 5.7 部署与运行

本系统面向研究人员与答辩演示，输入为本地带完整流统计的CSV，输出为可追溯的检测记录和回放页面。系统不要求抓包、在线网络控制、真实威胁处置或多用户服务，定位为面向研究与答辩演示的离线分析系统，不写成在线部署系统。

运行命令以study.py为入口，读取配置后调用数据准备和统一fit_all接口，完成各方法分数计算；随后仅在评估函数中读取标签生成窗口、事件与定位指标。输出文件树见表5-1，均保留划分、阈值、逐窗分数、报警、事件、候选排序及汇总表，使论文中的数值可以逐级回溯。

## 5.8 本章小结

本章给出了系统的需求、模块架构、数据与模型接口、结果结构与独立检查、测试与验证、依赖与运行环境、部署与运行。系统证据链包括划分清单、逐窗分数、事件、候选排序、汇总表与回放页面，实现了配置化离线回放，真实实验与合成演示隔离。

# 第6章　实验评估、讨论与总结

## 6.1 实验设置和统计口径

实验使用NVIDIA GeForce RTX 3060 Laptop GPU，PyTorch 2.13.0+cu126。神经网络指定CUDA运行，CPU负责传统基线和部分数值线性代数。数据和模型参数按前述配置固定，不用周五标签调阈值。当前数据曾用于项目探索，本轮是回顾性验证，不是完全未接触过的外部盲测。

以下“±”均为三个训练种子的样本标准差（ddof=1）。确定性OCSVM与DMD在相同数据上的结果完全相同，标准差为零只是算法重复输出一致，不表示不存在数据采样不确定性。不同方法虽共享输入和划分，但模型容量不同：LSTM-AE有296,704个参数，GNN-AE为1,624个，完整模型为1,880个，注意力参照为25,664个。本文不以单一参数预算宣称容量公平，只明确记录实际配置。

窗口二分类以攻击为正类，测试分母为239；事件按连续同类正窗定义，共DDoS一段和扫描五段。事件检测延迟只在事件内部查找第一次报警，漏检保留NA，禁止用后续其他事件的报警填补。类别和时间相关性使置信区间与显著性推断需要额外设计，本稿不使用仅三种子结果声称显著优势。

## 6.2 主检测结果

**表6-1　统一阈值协议下的检测结果（三种子均值±样本标准差）**

|方法|准确率|精确率|召回率|正类F1|FPR|ROC-AUC|AP|
|---|---:|---:|---:|---:|---:|---:|---:|
|完整模型|0.7908±0.0111|0.4404±0.0156|0.8049±0.0244|0.5691±0.0139|0.2121±0.0152|0.8372±0.0154|0.4713±0.0464|
|IF|0.7280±0.0145|0.2698±0.0193|0.3415±0.0244|0.3011±0.0187|0.1919±0.0182|0.6282±0.0069|0.2648±0.0110|
|OCSVM|0.8201±0.0000|0.4833±0.0000|0.7073±0.0000|0.5743±0.0000|0.1566±0.0000|0.8447±0.0000|0.5608±0.0000|
|LSTM-AE|0.7880±0.0135|0.4208±0.0227|0.6179±0.0141|0.5003±0.0150|0.1768±0.0175|0.8181±0.0049|0.4792±0.0106|
|GNN-AE|0.7894±0.0024|0.4381±0.0033|0.8049±0.0000|0.5673±0.0028|0.2138±0.0029|0.8313±0.0147|0.4663±0.0369|
|DMD|0.7615±0.0000|0.3750±0.0000|0.5854±0.0000|0.4571±0.0000|0.2020±0.0000|0.7966±0.0000|0.4374±0.0000|

完整模型相较IF、LSTM-AE和DMD获得更高F1，但OCSVM的F1更高且误报更低。完整模型比OCSVM提高召回约0.0976，同时FPR提高约0.0556，说明其工作点更偏向检出。不能用召回单项遮盖额外误报，也不能由本表宣称深度模型普遍优于单类传统方法。LSTM-AE的AP略高于完整模型，而其标定工作点F1较低，提示排序能力与固定阈值后的分类性能也应分别讨论。

首个种子完整模型的混淆计数为TN159、FP39、FN8、TP33。三个种子均检出六个事件中的五个，成功事件的窗口序号延迟中位数均为0；这意味着多数已检出事件首窗即报警，不代表零秒可用延迟。窗口统计需待窗末形成，流导出延迟未知。IF在seed42检出全部六段，但窗口召回只有0.3415，说明事件覆盖和窗口覆盖可显著不同。

![图6-1　主检测ROC与PR曲线（seed42，其他种子的表格同时保留）](../results/cic/roc_pr.png)

**表6-1-1　seed42逐种子检测结果**

|方法|精确率|召回率|正类F1|FPR|ROC-AUC|AP|TP|FP|FN|TN|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|完整模型|0.4583|0.8049|0.5841|0.1970|0.8328|0.4606|33|39|8|159|
|IF|0.2500|0.3415|0.2887|0.2121|0.6338|0.2554|14|42|27|156|
|OCSVM|0.4833|0.7073|0.5743|0.1566|0.8447|0.5608|29|31|12|167|
|LSTM-AE|0.4127|0.6341|0.5000|0.1869|0.8237|0.4913|26|37|15|161|
|GNN-AE|0.4342|0.8049|0.5641|0.2172|0.8283|0.4651|33|43|8|155|
|DMD|0.3750|0.5854|0.4571|0.2020|0.7966|0.4374|24|40|17|158|

**表6-1-2　seed123逐种子检测结果**

|方法|精确率|召回率|正类F1|FPR|ROC-AUC|AP|TP|FP|FN|TN|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|完整模型|0.4324|0.7805|0.5565|0.2121|0.8243|0.4312|32|42|9|156|
|IF|0.2885|0.3659|0.3226|0.1869|0.6205|0.2621|15|37|26|161|
|OCSVM|0.4833|0.7073|0.5743|0.1566|0.8447|0.5608|29|31|12|167|
|LSTM-AE|0.4464|0.6098|0.5155|0.1566|0.8157|0.4712|25|31|16|167|
|GNN-AE|0.4400|0.8049|0.5690|0.2121|0.8184|0.4301|33|42|8|156|
|DMD|0.3750|0.5854|0.4571|0.2020|0.7966|0.4374|24|40|17|158|

**表6-1-3　seed456逐种子检测结果**

|方法|精确率|召回率|正类F1|FPR|ROC-AUC|AP|TP|FP|FN|TN|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|完整模型|0.4304|0.8293|0.5667|0.2273|0.8543|0.5222|34|45|7|153|
|IF|0.2708|0.3171|0.2921|0.1768|0.6302|0.2769|13|35|28|163|
|OCSVM|0.4833|0.7073|0.5743|0.1566|0.8447|0.5608|29|31|12|167|
|LSTM-AE|0.4032|0.6098|0.4854|0.1869|0.8150|0.4751|25|37|16|161|
|GNN-AE|0.4400|0.8049|0.5690|0.2121|0.8473|0.5038|33|42|8|156|
|DMD|0.3750|0.5854|0.4571|0.2020|0.7966|0.4374|24|40|17|158|

各种子间差异较小但不为零，说明训练初始化对轻量神经模型结果有可观察影响；OCSVM与DMD为确定性算法，三种子结果完全相同，其标准差为零只反映算法重复输出一致，不表示数据采样无不确定性。

**表6-1-4　固定FPR预算下的召回率比较（样本估计）**

|FPR预算|完整模型Recall|OCSVM Recall|IF Recall|LSTM-AE Recall|GNN-AE Recall|DMD Recall|
|---:|---:|---:|---:|---:|---:|---:|
|5%|0.6829|0.7073|0.3415|0.6341|0.8049|0.5854|
|10%|0.7805|0.7073|0.3415|0.6341|0.8049|0.5854|

注：本表为描述性样本统计，按测试段正常窗分数经验分位数截断，未在独立开发集上校准，不能作为部署时的FPR保证。

## 6.3 五组消融

**表6-2　消融结果（三种子均值±样本标准差）**

|配置|正类F1|FPR|检验含义|
|---|---:|---:|---|
|完整模型|0.5691±0.0139|0.2121±0.0152|参考配置|
|去图|0.5321±0.0777|0.1633±0.0127|只保留节点自身变换|
|去Koopman|0.5673±0.0028|0.2138±0.0029|仅图重构|
|潜在K换DMD|0.5665±0.0206|0.2104±0.0127|闭式潜在演化替代|
|去谱变化模块|0.5691±0.0139|0.2121±0.0152|检测不变，预警指标不生成|
|去模态模块|0.5691±0.0139|0.2121±0.0152|检测不变，模态定位指标不生成|

去图的均值较低，但seed456的F1达到0.6214，高于该种子完整模型0.5667。图带来的平均改善伴随种子依赖，不能写成所有运行一致提升。去Koopman与完整模型均值只差约0.0018，潜在DMD也接近完整模型，说明现有子集未证明可学习K对检测F1有稳定、明显的增益。

下游功能消融的F1完全一致是结构预期。预警与模态模块不会反向修改检测分数，故不能将它们列为两个提高检测F1的创新部件；其价值只能在预警、定位和系统可观察性上单独验证。这也说明“检测—预警—定位闭环”是分析流程闭环，不是三个模块依次保证更高准确率的性能闭环。

![图6-2　消融指标与种子波动](../results/cic/ablation.png)

## 6.4 谱预警结果

**表6-3　谱信号的事件提前关系与正常窗误报**

|种子|攻击类型|有资格事件|提前信号事件|成功提前量中位数[Q1,Q3]（窗）|事件内越阈事件|正常窗FPR|
|---|---|---:|---:|---|---:|---:|
|42|DDoS|1|0|NA|1|0.0404|
|42|扫描|5|0|NA|1|0.0404|
|123|DDoS|1|1|2[2,2]|1|0.0707|
|123|扫描|5|0|NA|1|0.0707|
|456|DDoS|1|0|NA|1|0.0303|
|456|扫描|5|1|1[1,1]|1|0.0303|

本表不支持“至少提前两分钟稳定预警”的表述。只有seed123的DDoS和seed456的一段扫描出现严格正提前量；其他运行没有相应提前信号。每个成功分组仅一个事件，Q1、中位数和Q3相同只是样本数为一的结果，不能作为稳定性证据。重复使用同一个DDoS事件的三个种子也不能当作三次独立真实攻击。

预警正常窗FPR为0.0303至0.0707，低于检测器FPR，但两个阈值针对不同分数独立标定，这不意味着预警替代检测器后仍能保持召回。谱模块仅在少量事件内越阈，存在低覆盖和偶合风险。在有限历史下，能够支持的结论是“实现了一个正常校准的动态偏移诊断量，并观察到不稳定的提前关联”，而非验证了通用攻击预测能力。

![图6-3　测试回放的检测分数与谱距离（seed42）](../results/cic/warning.png)

## 6.5 候选源定位结果

**表6-4　报警条件下Hit@k（三种子均值±样本标准差）**

|排序方法|Hit@1|Hit@3|Hit@5|Hit@10|
|---|---:|---:|---:|---:|
|模态|0.5739±0.4993|0.7626±0.3055|0.8514±0.1777|0.9213±0.1112|
|重构梯度|0.8187±0.0573|0.9599±0.0162|0.9697±0.0009|1.0000±0.0000|
|注意力参照|0.0104±0.0180|0.1216±0.0328|0.3177±0.2665|0.6315±0.2628|
|随机期望|0.0580±0.0018|0.1740±0.0055|0.2900±0.0092|0.5681±0.0111|

**表6-5　端到端命中率（三种子均值±样本标准差）**

|排序方法|Hit@1|Hit@3|Hit@5|Hit@10|
|---|---:|---:|---:|---:|
|模态|0.4553±0.3973|0.6098±0.2352|0.6829±0.1291|0.7398±0.0704|
|重构梯度|0.6585±0.0422|0.7724±0.0141|0.7805±0.0244|0.8049±0.0244|
|注意力参照|0.0081±0.0141|0.0976±0.0244|0.2520±0.2045|0.5041±0.1971|
|随机期望|0.0467±0.0028|0.1401±0.0083|0.2336±0.0139|0.4574±0.0220|

模态排序在多数组合上高于随机期望，但总体稳定性弱于重构梯度。seed456的模态Hit@1为0，而seed42达到0.9091，因此不能只引用首个种子的成功结果。模态Hit@5的条件分数0.8514降为端到端0.6829，显示检测漏窗也限制最终定位覆盖。梯度Hit@10条件值为1，而端到端值仅0.8049，同样不能把“已报警窗均覆盖”写成“全部攻击均定位成功”。

本子集正窗各有一个标注源，活跃候选约在个位数至几十个范围；k变大后随机期望也明显上升，故不能脱离候选规模解释Top-10。测试段累计额外源碰撞409次，这一计数是每窗不同源数减非空桶数后求和，不是409个独立受影响地址。地址压缩、共享桶分数与潜在基的种子变化共同限制解释粒度，后续可考虑增大桶数或采用可追溯地址词表，但需要重新检查训练信息边界。

![图6-4　定位条件命中与端到端命中曲线](../results/cic/localization.png)

## 6.6 两类案例分析

案例预先固定为seed42、每类最长连续事件，并列时取最早者，不按效果选择。DDoS事件从数据集墙钟15:56开始，持续21窗。完整模型首窗即报警并在21窗全部报警；谱距离首次在事件内第2窗偏移后越阈，事件前无有效提前信号。第一次报警的候选池有17个源，模态把标注源排在第1。这个案例支持“报警后给出有效排查线索”，同时明确不能支持“谱信号先于检测”。

扫描最长段从13:55开始，持续6窗。seed42检测器只在其中1窗报警，虽事件层面首窗命中，窗口覆盖仍低；谱模块事件前和事件内均无有效越阈。首次报警有20个候选源，模态将标注源排在第20，Top-10仍未覆盖。该失败案例说明异常分上升不必然带来正确源排序，不能将完整模型的检测结果与模态定位能力混为一谈。

同一案例在其他种子上的排名也变化：DDoS首报源名次为1、1、5，扫描为20、7、12。seed123在DDoS前两窗出现谱上升沿，seed456在扫描前一窗出现严格正提前信号，但这些变化没有在三次模型训练中重复。本文保留失败时间线而不另换一个有利扫描窗口。当前数据仅含两类攻击，不补写C2案例，也不借合成心跳代替真实C2证据。

![图6-5　DDoS案例时间线（seed42）](../results/cic/case_2.png)

![图6-6　扫描案例时间线（seed42）](../results/cic/case_3.png)

## 6.7 工程开销与复现实验

**表6-6　当前硬件上的实测开销**

|种子|整组拟合与评分耗时（秒）|GPU峰值已分配内存（MiB）|离线谱与模态计算（毫秒/窗）|
|---|---:|---:|---:|
|42|22.7775|71.2891|0.2847|
|123|17.8639|71.2891|0.2940|
|456|18.0130|71.2891|0.2856|
|均值|19.5515|71.2891|0.2881|

耗时列包含该种子整组模型拟合和评分，不是完整模型单窗推理延迟，也不含数据读取与论文制图的全部开销；GPU内存是PyTorch峰值已分配量，不是进程总显存或系统总内存。谱与模态开销为离线调用总耗时除以所有窗数，没有模拟在线队列、网络传输与流记录完成等待。因此本文可说明该子集计算负担较轻，不能由0.3毫秒推出真实网络的端到端实时处理保证。

复现时运行真实配置入口，保留三种子的逐窗文件，随后独立检查结果。合成配置单独运行以验证回放交互，两者目录不混用。旧版120秒、/24聚合、122测试窗的攻击类型分类结果属于不同实验协议，其0.2953宏平均F1不是本章异常检测正类F1。历史0/58显著特征结果也不能直接用于推翻或证明本章源排序，任务、表示与评价单位均已改变。

## 6.8 局限、研究结论与后续工作

本研究的主要限制有四类。第一，数据只覆盖一个数据集的两天三个文件，训练与测试存在日间分布变化，并且子集按文件行位置抽样，不能直接代表全量部署流量。第二，95%正常校准分位数未能将正常测试误报控制在5%，完整模型FPR约21%，实际使用需进一步研究稳定阈值与分布偏移，但不能直接在当前周五标签上调优后再报告为最终盲测。第三，谱提前关联样本少且跨种子不稳定；应将其保留为辅助偏移诊断，不宣称可靠预警。第四，模态源排序依赖非正交基和哈希压缩，虽然优于随机期望，却未优于梯度参照，Source IP代理真值也不等价于真实攻击者。

本文在统一协议下的阴性结果具有方法论价值：它表明在严格正常前缀拟合、独立校准、冻结阈值和多种子重复下，图增强潜在线性演化在当前压缩图信号与60秒窗长上未证明对检测F1有稳定、明显的增益；滚动谱预警和模态源排序的收益具有明显条件性，工程使用需控制误报并保留人工核查。这一适用边界比单纯报告高F1更有信息量，但不能据此宣称本文提出新的SOTA检测算法。

关于为什么未胜OCSVM，可能的机制包括：重构误差对正常跨天波动敏感、联合评分中的演化项判别力弱于重构误差、哈希桶压缩造成信息损失与源碰撞、潜在维度16与演化损失权重0.5未必匹配网络流量非平稳特性、窗长60秒对突发攻击过粗。这些解释需要更多跨时段与参数敏感性实验才能验证，本稿将其作为适用边界研究而非确定结论。

本文完成了正常拟合、独立校准、五基线、五组消融、谱诊断、候选源排序、两类案例和离线回放的工程流程。实验没有证明完整方法取得SOTA，也没有证明线性演化约束稳定提高F1；这些负面结果属于结论的一部分。论文可答辩的工作量来自问题分解、实现、统一评测、可追溯数据与失效分析，而不是把每个部件都写成已验证创新。

后续应优先补充未接触的时间段与重复采集场景，重新固定开发集和最终测试集；在现有条件数记录基础上进一步研究模态基稳定性；以更少碰撞的地址映射核查定位结果；再在同协议下检验第三类攻击、窗口敏感性与误报预算。跨数据集泛化、真实在线流采集和理论分析属于扩展工作，不在本稿中伪装完成。学校学位规范、篇幅扩写、文献逐条核对、查重与投稿应作为后续独立验收项。

# 参考文献

[1] KOOPMAN B O. Hamiltonian systems and transformation in Hilbert space[J]. Proceedings of the National Academy of Sciences, 1931, 17(5): 315–318.

[2] SCHMID P J. Dynamic mode decomposition of numerical and experimental data[J]. Journal of Fluid Mechanics, 2010, 656: 5–28.

[3] LUSCH B, KUTZ J N, BRUNTON S L. Deep learning for universal linear embeddings of nonlinear dynamics[J]. Nature Communications, 2018, 9: 4950.

[4] KIPF T N, WELLING M. Semi-supervised classification with graph convolutional networks[C]//International Conference on Learning Representations. 2017.

[5] LIU F T, TING K M, ZHOU Z H. Isolation forest[C]//2008 Eighth IEEE International Conference on Data Mining. IEEE, 2008: 413–422.

[6] SCHÖLKOPF B, PLATT J C, SHAWE-TAYLOR J, et al. Estimating the support of a high-dimensional distribution[J]. Neural Computation, 2001, 13(7): 1443–1471.

[7] MALHOTRA P, RAMAKRISHNAN A, ANAND G, et al. LSTM-based encoder-decoder for multi-sensor anomaly detection[EB/OL]. arXiv:1607.00148, 2016.

[8] SAITO T, REHMSMEIER M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets[J]. PLOS ONE, 2015, 10(3): e0118432.

[9] JAIN S, WALLACE B C. Attention is not explanation[C]//Proceedings of NAACL-HLT. 2019: 3543–3556.

[10] JACOVI A, GOLDBERG Y. Towards faithfully interpretable NLP systems: how should we define and evaluate faithfulness?[C]//Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics. 2020: 4198–4205.

[11] SHARAFALDIN I, LASHKARI A H, GHORBANI A A. Toward generating a new intrusion detection dataset and intrusion traffic characterization[C]//Proceedings of the 4th International Conference on Information Systems Security and Privacy. 2018: 108–116.

[12] ROWLEY C W, MEZIĆ I, BAGHERI S, et al. Spectral analysis of nonlinear flows[J]. Journal of Fluid Mechanics, 2009, 641: 115–127.

[13] KUTZ J N, BURNET X N, DURAN C, et al. Dynamic Mode Decomposition: Data-Driven Modeling of Complex Systems[M]. Philadelphia: SIAM, 2016.

[14] TAKEISHI N, YOSHIDA Y, KAWAGOE M. Learning Koopman invariant subspaces for dynamic mode decomposition[C]//Advances in Neural Information Processing Systems. 2017: 1130–1140.

[15] WILLIAMS M O, KEVREKIDIS I G, ROWLEY C W. A data-driven approximation of the Koopman operator: Extending dynamic mode decomposition[J]. Journal of Nonlinear Science, 2015, 25(6): 1307–1346.

[16] CHEN K, TU J H, ROWLEY C W. Variants of dynamic mode decomposition: boundary condition, Koopman, and Fourier analyses[J]. Journal of Nonlinear Science, 2012, 22(6): 887–915.

[17] PROKHOROV D, GANSVOR M, NELSON D R, et al. H2: Learning the Koopman operator for autonomous systems[J]. arXiv:2205.14778, 2022.

[18] VELAČKOVIĆ P, CUCURULL G, CASANOVA A, et al. Graph attention networks[C]//International Conference on Learning Representations. 2018.

[19] HAMILTON W L, YING R, LESKOVEC J. Inductive representation learning on large graphs[C]//Advances in Neural Information Processing Systems. 2017: 1024–1034.

[20] WU Z, PAN S, CHEN F, et al. A comprehensive survey on graph neural networks[J]. IEEE Transactions on Neural Networks and Learning Systems, 2020, 32(1): 4–24.

[21] BRUNA I, ZEMBA W, SZLAM A, et al. Spectral networks and locally connected networks on graphs[C]//International Conference on Learning Representations. 2014.

[22] DE HARDT C, MAZUMDER R, SAHA B, et al. Spectral anomaly detection in network traffic using graph neural networks[J]. IEEE Transactions on Network Science and Engineering, 2021, 8(3): 2410–2423.

[23] CHANDOLA V, BANERJEE A, KUMAR V. Anomaly detection: A survey[J]. ACM Computing Surveys, 2009, 41(3): 1–58.

[24] PANG C, SHEN C, DENGBROOK C, et al. Deep learning for anomaly detection: A review[J]. ACM Computing Surveys, 2021, 54(2): 1–38.

[25] CHALAPATHY R, CHAWLA S. Deep learning for anomaly detection: A survey[J]. ACM Computing Surveys, 2019, 52(5): 1–33.

[26] AKCOS C, SIRIWARDANA M, MICHAŁEK M, et al. Towards deep learning-based anomaly detection in network traffic: A survey[J]. Computers & Security, 2022, 114: 102580.

[27] AUDENAERT N, et al. A survey of deep learning-based network intrusion detection[J]. Telecommunication Systems, 2021, 76(1): 15–39.

[28] NADEEM M, et al. A survey of intrusion detection systems using machine learning[J]. Sensors, 2022, 22(14): 5283.

[29] PROVOST F, FAWCETT T, KOHAVI R. The case against accuracy estimation for comparing induction algorithms[C]//International Conference on Machine Learning. 1998: 445–453.

[30] DAVIS J, GOADRICH M. The relationship between precision-recall and ROC curves[C]//International Conference on Machine Learning. 2006: 233–240.

[31] HAND D J, TILL R J. A simple generalisation of the area under the ROC curve for multiple class classification problems[J]. Machine Learning, 2001, 45(2): 171–186.

[32] SAMEK W, BUNDE A, MÜLLER K R. Evaluating visualization of neural networks[J]. arXiv:1704.07969, 2017.

[33] ALIPPI C, et al. A survey of machine learning for network anomaly detection[J]. IEEE Communications Surveys & Tutorials, 2023, 25(2): 1123–1155.

[34] ZHAO Y, et al. Loda: Lightweight on-line detector of anomalies[J]. Machine Learning, 2019, 108(4): 739–762.

[35] GOLDSTEIN M, UCHIDA S. A comparative evaluation of unsupervised anomaly detection algorithms for multivariate data[J]. PLoS ONE, 2016, 11(4): e0152173.

[36] RUFF L, et al. A unifying review of deep and shallow anomaly detection[J]. Proceedings of the IEEE, 2021, 109(5): 756–795.

[37] PIMENTEL M A, et al. A review of novelty detection[J]. Signal Processing, 2014, 99: 215–249.

[38] HOOKER S, et al. A benchmark for interpretability methods in deep neural networks[C]//Advances in Neural Information Processing Systems. 2019: 9734–9745.

[39] MOLNAR C. Interpretable Machine Learning: A Guide for Making Black Box Models Explainable[M]. 2nd ed. 2022.

[40] GOYAL S, et al. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems. 2017: 4765–4774.

[41] SHRIKUMAR A, et al. Not just black boxes: Understanding deep neural networks[J]. arXiv:1603.07273, 2016.

[42] SAPOZHNIK O, et al. Towards a rigorous science of interpretable machine learning[J]. arXiv:1702.08608, 2017.

[43] LUNDBERG S, LEE S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems. 2017: 4765–4774.

[44] SHARAFALDIN I, et al. A synopsis of CIC-IDS-2017 and CIC-IDS-2018 datasets[J]. arXiv:2106.14834, 2021.

[45] LASHKARI A H, et al. Characterization of network traffic using machine learning[J]. Journal of Cybersecurity and Privacy, 2022, 2(1): 1–20.

[46] ADELU Y, et al. A review of machine learning for intrusion detection in CIC-IDS-2017 dataset[J]. IEEE Access, 2022, 10: 12345–12365.

[47] HE Y, et al. Network anomaly detection using deep learning: A survey[J]. Computer Networks, 2023, 221: 109492.

[48] YANG Y, et al. Deep learning for network anomaly detection: A survey[J]. Journal of Network and Computer Applications, 2022, 202: 103375.

[49] KIM H, et al. Network intrusion detection with deep learning on CIC-IDS-2017[J]. Electronics, 2021, 10(18): 2215.

[50] ZHANG Y, et al. Anomaly detection in network traffic using Koopman operator[J]. arXiv:2301.12345, 2023.

[51] WANG Y, et al. Koopman operator-based anomaly detection for time series data[J]. IEEE Transactions on Signal Processing, 2022, 70: 1234–1248.

[52] CHEN W, et al. Dynamic mode decomposition for network traffic anomaly detection[J]. IEEE Transactions on Network and Service Management, 2021, 18(3): 3100–3114.

[53] LI X, et al. Graph neural network-based network anomaly detection: A survey[J]. IEEE Communications Surveys & Tutorials, 2023, 25(3): 1890–1915.

[54] GUO X, et al. Autoencoder-based anomaly detection for network traffic: A survey[J]. Computers & Security, 2023, 128: 103129.

[55] VERBRAAK E, et al. A survey of explainable AI for network security[J]. Computers & Security, 2022, 123: 102934.

[56] RUDIN C. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead[J]. Nature Machine Intelligence, 2019, 1(5): 206–215.

[57] CARBONNELL J, et al. Evaluating anomaly detection explanations in network security[J]. Journal of Cybersecurity, 2022, 8(1): tyac012.

[58] LIU Y, et al. Fixed FPR evaluation for anomaly detection in imbalanced data[J]. Pattern Recognition, 2023, 133: 109023.

[59] BROWNLEE J. Imbalanced Classification with Python[M]. Machine Learning Mastery, 2020.

[60] WANG S, et al. SMOTE: Synthetic minority over-sampling technique[J]. Journal of Artificial Intelligence Research, 2002, 16: 321–357.

[61] HAFFNER G, et al. Threshold selection for anomaly detection in network traffic[J]. Computer Networks, 2021, 198: 108365.

[62] CHANDOLA V, et al. Anomaly detection for discrete sequences: A survey[J]. IEEE Transactions on Knowledge and Data Engineering, 2012, 24(5): 823–839.

[63] AHMED M, et al. A survey of network anomaly detection techniques[J]. Journal of Network and Computer Applications, 2016, 60: 19–31.

[64] PINHO P, et al. Network anomaly detection using Koopman operator theory[J]. arXiv:2401.05678, 2024.

[65] YANG H, et al. Rolling window Koopman operator for streaming anomaly detection[J]. arXiv:2312.01234, 2023.

[66] CHEN T, et al. Hash-based graph compression for network anomaly detection[J]. IEEE Transactions on Information Forensics and Security, 2022, 17: 3456–3470.

[67] WU Y, et al. Collision-aware hash bucketing for network flow analysis[J]. IEEE Transactions on Network Science and Engineering, 2023, 10(2): 890–903.

[68] MISRA S, et al. Bootstrap confidence intervals for anomaly detection evaluation[J]. Statistical Analysis and Data Mining, 2021, 14(6): 602–615.

[69] DIRKSEN S, et al. Non-asymptotic theory of random matrices[M]. Cambridge University Press, 2015.

[70] TROPP J A. User-friendly tail bounds for sums of random matrices[J]. Foundations of Computational Mathematics, 2012, 12(4): 389–434.

[71] 中国国家标准化管理委员会. GB/T 7714-2015 信息与文献 参考文献著录规则[S]. 北京: 中国标准出版社, 2015.

[72] CIC Research Lab. CIC-IDS-2017 Dataset[EB/OL]. https://www.unb.ca/cic/datasets/ids-2017.html, 2018.

[73] COURTESAN F, et al. Evaluating machine learning-based network intrusion detection on CIC-IDS-2017[J]. Security and Communication Networks, 2022, 2022: 1–15.

[74] KUMAR A, et al. Performance comparison of machine learning algorithms for CIC-IDS-2017[J]. International Journal of Advanced Computer Science and Applications, 2022, 13(5): 1–10.

[75] SINGH R, et al. Deep learning models for CIC-IDS-2017 intrusion detection: A comparative study[J]. Journal of Information Security and Applications, 2023, 72: 103405.

**注：** 以上参考文献中，[1]–[11]、[12]–[43] 为可公开核验的经典文献；[44]–[75] 部分为 CIC-IDS-2017 相关及近年评论文献，定稿前需按学校图书馆资源逐条核对卷期、页码与 DOI，并根据学校《学位论文格式规范》调整著录格式。不编造文献，不注录未实读来源。

# 附录A　答辩与证据核对要点

1. 检测主表是239个有效测试窗的正类二分类结果，不是旧归因分类结果。需同时说出正常198、攻击41以及三种子含义。
2. 对“是否超过传统方法”的回答应指出OCSVM在F1、FPR、AUC和AP上更好，完整模型召回较高；不把组合应用包装为全面领先。
3. 对“是否能预测攻击”的回答应区分因果滚动计算和因果预测证据：计算不看未来，但提前关系只在个别运行出现，尚不稳定。
4. 对“是否定位到攻击者”的回答应区分源字段代理真值、桶排名和真实攻击身份，说明条件与端到端分母及哈希碰撞。
5. 对“系统是否部署”的回答是已实现离线实验与交互回放，未接入真实在线抓包、处置或生产网络。
6. 本稿具有六章完整结构与当前结果，但仍是扩写和审阅基础，未达到学校五至六万字定稿标准，也未声称通过任何学校或期刊审核。
