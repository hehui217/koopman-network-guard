"""Build a self-contained, keyboard-navigable research defense presentation."""
from pathlib import Path
import base64
import html
import csv


def build():
    root = Path('results/cic')
    def image(name, alt):
        b64=base64.b64encode((root/name).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'
    slides=[]
    def add(title,body,note):
        slides.append((title,body,note))
    add('网络异常检测系统设计与实现',
        '<p class="subtitle">基于 Koopman 算子与时空图建模</p><p>何辉　｜　成都大学 · 物联网工程</p><p>hehui217@outlook.com</p><aside>研究阶段答辩 · 离线回放验证 · 非学位提交定稿</aside>',
        '用一句话说明：将检测、谱变化提示和候选源定位组织成可复核的离线分析流程。')
    add('01　研究问题',
        '<div class="cards"><article><b>是否异常？</b><p>重构误差与演化残差联合评分。</p></article><article><b>何时变化？</b><p>滚动算子与正常参考谱的距离。</p></article><article><b>先查哪里？</b><p>报警后输出 Top-k 源字段候选。</p></article></div><p class="takeaway">三个任务分别验收，不以总体检测指标替代预警和定位证据。</p>',
        '不宣称新理论或首次结合图与 Koopman。强调工程问题：报警之后还需要复核。')
    add('02　数据与时序协议',
        '<div class="cards"><article><b>389 窗</b><p>Monday 正常拟合</p></article><article><b>98 窗</b><p>Monday 正常校准</p></article><article><b>243 窗</b><p>Friday DDoS / PortScan 测试</p></article></div><ul><li>三文件各按行位置等距取 20,000 流，60 秒窗、96 个确定性哈希桶。</li><li>标准化与邻接只拟合正常训练前缀；各方法独立标定 95% 分位阈值。</li><li>校准、测试各排除头 4 窗预热；有效测试 239 窗：正常 198、攻击 41。</li><li>种子 42 / 123 / 456 是同一数据上的训练波动，不是三个独立测试集。</li></ul>',
        '说明文件行采样不是全量数据，周五原始时间戳分钟精度，结果不能外推全量真实部署。')
    add('03　检测—变化提示—定位',image('architecture.png','系统流程'),
        '图编码器学习潜在状态，线性算子学习演化。固定模型后滚动重拟合局部算子。阈值冻结，报警才展示候选。')
    add('04　模型与解释坐标',
        '<ul><li>八维节点统计 → 图消息聚合 → 16 维潜状态 → 共享节点解码器。</li><li>正常训练目标：平均重构误差 + 0.5 × 平均演化误差。</li><li>五窗岭重拟合局部算子；谱距离用复平面最优匹配均值。</li><li>模态系数：R(V⁺)ᵀ，其中 R = Zₜ − Zₜ₋₁Kᵀ。</li><li>非正规基下的坐标能量不等于物理能量；条件数约 20.0–26.9。</li></ul><p class="takeaway">不能重复监控固定 K 并声称其谱在漂移。</p>',
        '完整模型1880参数，所有模型只用正常流量训练。局部算子变化不是预知未来。')
    methods=['full','gnn_ae','lstm_ae','dmd','iforest','ocsvm']
    names=['完整模型','GNN-AE','LSTM-AE','DMD','Isolation Forest','OCSVM']
    with (root/'main.csv').open(encoding='utf8') as f:
        data=list(csv.DictReader(f))
    def mean(key,method):
        vals=[float(r[key]) for r in data if r['method']==method]
        return sum(vals)/len(vals)
    rows=''.join('<tr><td>'+name+'</td>'+''.join(f'<td>{mean(k,m):.4f}</td>' for k in ['f1','fpr','recall','auc','ap'])+'</tr>' for m,name in zip(methods,names))
    add('05　主检测结果',
        '<table><tr><th>方法</th><th>F1</th><th>FPR</th><th>Recall</th><th>AUC</th><th>AP</th></tr>'+rows+'</table><p class="takeaway">完整模型 F1 = 0.5691 ± 0.0139；OCSVM F1 = 0.5743。完整模型未取得综合领先。</p>',
        '表内为三种子均值，标准差见论文。完整模型召回较高，但正常测试误报率约21.21%，明显偏高。')
    add('06　ROC / PR',image('roc_pr.png','固定首种子的ROC与PR曲线'),
        '图为预设首个种子，不是最优种子。主表保留全部种子；不平衡数据同时报告AP与FPR。')
    add('07　消融结果',image('ablation.png','消融与样本标准差'),
        '去Koopman几乎持平，不能宣称演化损失显著提高F1。去预警和去模态是下游功能开关，不改变检测分数。')
    add('08　谱变化提示的边界',image('warning.png','检测分数与谱变化'),
        '只有seed123的DDoS提前2窗，seed456的一次扫描提前1窗。正常测试谱越阈率为3.03%到7.07%。提前关联不稳定，可能偶合。')
    add('09　Top-k 候选源定位',image('localization.png','条件和端到端定位'),
        '模态条件Hit@5为85.14%，随机期望29.00%，但梯度96.97%更优。端到端模态Hit@5为68.29%。真值为带攻击标签流的Source IP，不是已确认攻击者。')
    add('10　DDoS 案例',image('case_2.png','DDoS固定案例'),
        '固定seed42，每类取最长连续事件：21窗均检测到，首次检测延迟0窗，谱信号晚2窗，首个标注源排第1。这里没有提前预警。')
    add('11　扫描失败案例',image('case_3.png','扫描固定失败案例'),
        '同样按预设规则取最长事件，6窗仅1窗报警，首次报警的标注源排第20。展示失败而不是只挑成功图。')
    add('12　离线系统与可复现性',
        '<ul><li>真实实验：study.py --config configs/cic.yaml；缺数据立即失败。</li><li>功能演示：study.py --config configs/demo.yaml；独立输出。</li><li>replay.html：播放、拖动时窗、跳到下一次报警、查看候选与模态能量。</li><li>split.csv → timeline → main / warning / localization → 独立核验脚本。</li><li>六项单元测试；三种子导出指标独立复算；发布表格附 SHA-256。</li></ul><p class="takeaway">本页描述已实现功能，不是实际界面截图。</p>',
        '演示时打开本地outputs/cic/replay.html，不把它说成在线部署或生产系统。')
    add('13　结论与下一步',
        '<ul><li>完成可复现的检测、谱诊断、候选排序与离线回放闭环。</li><li>检测未超过 OCSVM；演化增益不明确；谱预警不稳定；模态不及梯度。</li><li>局限：单数据集、行位置抽样、哈希碰撞、源字段代理真值、回顾性测试。</li><li>下一步：降低误报、独立时段验证、完善文献综述与学位格式。</li></ul><p class="takeaway">研究贡献是可检查的工程流程和失效分析，不是保证最优或保证过审。</p>',
        '结束时主动说明当前是研究初稿，未查重、投稿、盲审或真实部署。')
    sections=''.join(f'<section class="slide" aria-label="第{i+1}页"><h1>{title}</h1>{body}<footer><span>何辉 · 成都大学　|　研究阶段答辩</span><span>{i+1:02d} / {len(slides):02d}</span></footer><div class="note">讲者提示：{html.escape(note)}</div></section>' for i,(title,body,note) in enumerate(slides))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>何辉 · 网络异常检测研究答辩</title>
<style>*{box-sizing:border-box}body{margin:0;background:#e8eff0;color:#17364a;font-family:"Microsoft YaHei",sans-serif}.slide{position:relative;display:none;aspect-ratio:16/9;width:min(100vw,1440px);margin:3vh auto;background:#fff;padding:4.5% 5% 5%;overflow:hidden}.slide.active{display:block}h1{font-size:clamp(22px,3vw,42px);margin:0 0 3%;color:#006d77}p,li{font-size:clamp(14px,1.8vw,26px);line-height:1.6}li{margin-bottom:2%}.subtitle{font-size:clamp(20px,2.6vw,36px)}img{display:block;object-fit:contain;width:100%;height:76%}footer{position:absolute;bottom:3%;left:5%;right:5%;display:flex;justify-content:space-between;font-size:clamp(10px,1vw,14px);color:#637986}.cards{display:flex;gap:2%;margin-bottom:3%}article{flex:1;padding:3%;background:#eef6f5;border-top:4px solid #006d77}b{font-size:clamp(18px,2.2vw,32px)}article p{margin-bottom:0}.takeaway{padding:1.5% 2%;background:#fff3e8;border-left:5px solid #d05a36;font-size:clamp(13px,1.6vw,23px)}aside{margin-top:8%;color:#697f87}.note{display:none;font-size:16px;line-height:1.6;background:#f3f7f8;padding:14px}.notes .note{display:block;position:absolute;bottom:8%;left:5%;right:5%;border:1px solid #c4d6da}nav{text-align:center;margin:12px;font-size:14px}button{padding:9px 15px;margin:3px;border:0;border-radius:5px;background:#006d77;color:white;cursor:pointer}table{width:100%;border-collapse:collapse;font-size:clamp(13px,1.8vw,25px)}th,td{padding:1.1% 1.6%;text-align:right;border-bottom:1px solid #d6e2e5}th:first-child,td:first-child{text-align:left}th{background:#eef6f5}@media print{@page{size:landscape;margin:0}body{background:white}.slide,.slide.active{display:block;page-break-after:always;width:100vw;margin:0;height:100vh;aspect-ratio:auto}nav,.note{display:none!important}}</style>
<nav><button onclick="move(-1)">上一页</button><button onclick="move(1)">下一页</button><button onclick="document.body.classList.toggle('notes')">讲者提示</button><button onclick="document.documentElement.requestFullscreen()">全屏</button> ← / → 翻页　Home / End 跳转　N 提示</nav>SECTIONS
<script>let n=0;const slides=[...document.querySelectorAll('.slide')];function show(){slides.forEach((s,i)=>s.classList.toggle('active',i===n));location.hash=String(n+1)}function move(d){n=Math.max(0,Math.min(slides.length-1,n+d));show()}document.onkeydown=e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();move(1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();move(-1)}if(e.key==='Home'){n=0;show()}if(e.key==='End'){n=slides.length-1;show()}if(e.key.toLowerCase()==='n')document.body.classList.toggle('notes')};let start=parseInt(location.hash.slice(1));if(start>0&&start<=slides.length)n=start-1;show()</script></html>'''
    out=Path('deliverables/答辩演示_何辉.html')
    out.write_text(page.replace('SECTIONS',sections),encoding='utf8')
    assert out.read_text(encoding='utf8').count('<section class="slide"')==len(slides)
    print('slides',len(slides),'bytes',out.stat().st_size)


if __name__=='__main__':build()
