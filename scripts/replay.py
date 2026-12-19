"""Generate a standalone offline dashboard; keep source-level alerts local."""
import csv
import json
import sys
from pathlib import Path


def build(root):
    report = json.loads((root/'metrics.json').read_text(encoding='utf8'))
    config = report['meta']['config']
    seed = config['seeds'][0]
    with (root/f'timeline_{seed}.csv').open(encoding='utf8') as f:
        frames = list(csv.DictReader(f))
    alerts = json.loads((root/f'alerts_{seed}.json').read_text(encoding='utf8'))
    payload = json.dumps([config['source'],seed,frames,{a['timestamp']:a for a in alerts}]).replace('<','\\u003c')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>网络异常检测 · 离线回放</title><style>
body{background:#f3f6f6;color:#17364a;font:16px system-ui;margin:5vh auto;width:min(92%,1040px)}
header,section{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
article,main{background:white;border:1px solid #d7e1e4;border-radius:12px;padding:20px;margin:12px 0;flex:1;min-width:170px}
b{display:block;font-size:25px;margin:7px 0}small{color:#4c6574}input,svg{width:100%}button{border:0;padding:10px 16px;border-radius:6px;color:white;background:#006d77;cursor:pointer}pre{line-height:1.7;overflow:auto}h1{font-size:24px}h2{font-size:17px}</style>
<header><h1>网络异常检测　/　离线回放</h1><span id="source"></span></header>
<main><header><b id="time"></b><button id="play">播放</button><button id="next">下一次报警</button></header>
<svg viewBox="0 0 960 188" id="chart"></svg><input id="pos" type="range" min="0" value="0" aria-label="时间窗">
<small>上：检测分数　下：谱漂移　橙色虚线：各自标定阈值　竖线：当前窗口</small></main>
<section><article>异常检测<b id="det"></b><small id="ds"></small></article><article>谱漂移预警<b id="warn"></b><small id="ws"></small></article><article>事后核对<b id="label"></b><small>标签不参与评分</small></article></section>
<main><h2>报警定位　/　候选源与模态能量</h2><pre id="rank"></pre><small>同桶源共享分数，排名仅供排查；不是对攻击者身份的认定。</small></main>
<script>const [src,seed,frames,alerts]=DATA;const el=id=>document.getElementById(id), pos=el('pos');pos.max=frames.length-1;
el('source').textContent=(src==='synthetic'?'合成演示 · 非论文数据':'CIC-IDS-2017 · 子集')+'　seed '+seed;
const x=i=>960*i/(frames.length-1);let svg='';for(const [key,thr,base] of [['score','threshold',85],['drift','drift_threshold',180]]){
const max=Math.max(...frames.map(f=>+f[key]),+frames[0][thr],1e-12),y=v=>base-78*v/max;
svg+=`<polyline fill="none" stroke="#006d77" stroke-width="2" points="${frames.map((f,i)=>x(i)+','+y(+f[key])).join(' ')}"/><path stroke="#ce6034" stroke-dasharray="5 3" d="M0 ${y(+frames[0][thr])}h960"/>`}
el('chart').innerHTML=svg+'<path id="cursor" stroke="#152e4b" stroke-width="2" d="M0 0v188"/>';
const fmt=v=>Number(v).toPrecision(4);function show(){const f=frames[+pos.value],a=alerts[f.timestamp];el('cursor').setAttribute('transform',`translate(${x(+pos.value)} 0)`);
el('time').textContent=f.timestamp;el('det').textContent=+f.alarm?'报警':'未报警';el('warn').textContent=+f.triggered?'越阈':'未越阈';el('label').textContent=({0:'正常',2:'DDoS',3:'端口扫描'})[f.label]||f.label;
el('ds').textContent=fmt(f.score)+' / '+fmt(f.threshold);el('ws').textContent=fmt(f.drift)+' / '+fmt(f.drift_threshold);
el('rank').textContent=a?a.candidates.map(([ip,s],j)=>`${j+1}.  ${ip}    ${fmt(s)}`).join('\\n')+'\\n模态能量：'+a.energy.map(fmt).join('  '):'当前窗未报警，不生成候选。'}
pos.oninput=show;el('next').onclick=()=>{let j=frames.findIndex((f,i)=>i>+pos.value&&+f.alarm);if(j<0)j=frames.findIndex(f=>+f.alarm);if(j>=0)pos.value=j;show()};
let timer;el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;el('play').textContent='播放'}else{el('play').textContent='暂停';timer=setInterval(()=>{pos.value=(+pos.value+1)%frames.length;show()},600)}};show()</script></html>'''
    (root/'replay.html').write_text(html.replace('=DATA;', '='+payload+';'),encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
