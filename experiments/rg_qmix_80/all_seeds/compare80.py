"""Generate the offline Chinese companion to the two-method E3 report."""
import csv, json, sys, math
from pathlib import Path

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))

def create(base,run):
    raw = [json.loads((p/'evaluation.json').read_text(encoding='utf-8-sig')) for p in [base,run]]
    scores = read(run/'report/metrics.csv')
    summary = read(run/'report/summary.csv')
    pairs = {}
    by_id = {(x['case'],x['method']):x for x in scores}
    keys = ['time_score_s','imbalance_soc_s','balance_s','stable_balance_s','t80_s','first_joint_s']
    flat = []
    for left,right in zip(*(sorted(rows,key=lambda r:r['case']) for rows in raw)):
        label=left['case']
        assert label==right['case'] and all(abs(a-b)<1.e-8 for a,b in zip(left['soc'][0],right['soc'][0]))
        tiny=[]
        for r in [left,right]:
            entry=by_id[label,r['method']]
            n=r['n_charge']
            tiny.append(dict(ok=r['success'],z=r['soc'][:n+1],a=r['currents'][:n],
                             **{k:float(entry[k]) if entry[k] else None for k in keys}))
        pairs[label]=tiny
        record=dict(case=label, **{'soc'+str(i+1):v for i,v in enumerate(left['soc'][0])})
        for k in keys:
            a,b=(t[k] for t in tiny)
            record.update({k+'_MBA':a,k+'_RG':b,k+'_saved':a-b if a is not None and b is not None else None})
        flat.append(record)
    assert len(pairs)==12
    with (run/'report/paired.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    checks=read(run/'audit.csv')
    assert len(checks)==12 and all(c['passed']=='True' for c in checks)
    selected=json.loads((run/'selection.json').read_text())['selected']
    out=run/'report/compare80.html'
    out.write_text(TEMPLATE.replace('@@DATA@@',json.dumps(pairs,allow_nan=False))
                   .replace('@@SCORES@@',json.dumps({r['metric']:r for r in summary},allow_nan=False))
                   .replace('@@BEST@@',str(selected)),encoding='utf-8')
    print('Saved',out)

TEMPLATE=r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>80% 充电与均衡对照 · 种子 7</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f2;color:#162e3c;font:15px/1.65 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1060px,94%);margin:34px auto 65px}header{border-top:4px solid #143649;padding:22px 0 14px}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-1px;margin:8px 0}
h2{font-size:19px;margin:0 0 12px}h3{font-size:16px;margin:0}small,.hint,footer{color:#4e6670;font-size:13px}p{margin:5px 0}
section{background:white;border:1px solid #dce2e2;border-radius:12px;margin:15px 0;padding:20px 24px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.cards section{margin:0;padding:18px}
strong{font-size:24px;letter-spacing:-.3px}.up{color:#006a53}.down{color:#ab3919}.b{color:#2361a1}.r{color:#ac421d}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{font-size:14px;text-align:right;border-bottom:1px solid #e9eeec;padding:7px 10px}th{font-size:13px;background:#eff3f4;color:#354e58}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}button{font:inherit;border:0;background:none;color:#155675;text-decoration:underline;cursor:pointer}
#cases tr{cursor:pointer}#cases tr:hover,#cases tr.active{background:#e4f1ef}.flex{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}svg{display:block;width:100%;height:auto}select{padding:7px 10px;border:1px solid #a5babd;border-radius:6px;font:inherit;background:white;color:inherit}
.legend b{padding-right:15px}.key{letter-spacing:1.2px;font-size:13px;font-weight:bold;color:#255166}.foot{margin:12px 0 0}footer{margin:12px}
@media(max-width:730px){main{margin-top:15px}.grid{grid-template-columns:1fr}section{padding:15px}.cards{gap:6px;grid-template-columns:1fr}.cards section{padding:10px 14px}.cards strong{margin:0 12px 0 0}.cards p{display:inline}td,th{font-size:13px}}
@media print{section{break-inside:avoid}main{width:100%}button{text-decoration:none}body{background:#fff}}
</style></head><body><main>
<header><div class="key">SPMe　 /　 E3　 /　 SEED 7</div><h1>三电芯充到 80% 并均衡，用了多久？</h1>
<p>相同的 12 组未见初始 SOC。改进版 RG-QMIX 以 80% 为目标训练，基线沿用 MBA-RL 原 90% 策略的执行电流，按 80% 重算。</p></header>
<div class="cards" id="cards"></div>
<section><h2>同一工况下的平均表现</h2><div class="scroll"><table>
<thead><tr><th>指标</th><th>配对数</th><th class="b">MBA-RL</th><th class="r">RG-QMIX</th><th>相对变化</th></tr></thead>
<tbody id="metrics"></tbody></table></div>
<p class="hint foot">首次达标按秒采样。控制器每 90 秒决定是否停充，所以实际停充可能稍晚。时间和累计不均衡越小越好，未完成按 5400 秒计分。事件均值只统计双方均发生该事件的工况。</p></section>
<section>
<div class="flex"><h2>逐工况充电轨迹</h2><select id="pick" aria-label="选择初始工况"></select></div>
<div class="flex"><span id="init"></span><span class="legend"><b style="color:#007d74">● 电芯 1</b><b style="color:#bf501f">● 电芯 2</b><b style="color:#6553b0">● 电芯 3</b></span></div>
<div class="grid" id="charts"></div>
<p class="hint">上图显示每次决策时的 SOC，虚线表示 80%。下图显示安全筛查后实际执行的充电电流。两图均止于充电阶段结束，横轴单位为秒。</p>
</section>
<section><h2>12 组配对结果</h2><div class="scroll"><table>
<thead><tr><th>工况</th><th class="b">原版时间 / s</th><th class="r">改进时间 / s</th><th>节省 / s</th><th class="b">原版累积不均衡</th><th class="r">改进累积不均衡</th><th>节省 / SOC·s</th></tr></thead>
<tbody id="cases"></tbody></table></div><p class="hint foot">点击行可查看上面的轨迹。负的节省值表示表现变差。</p></section>
<footer><p>三芯 SOC 均达到 80%，总体标准差不超过 0.02，且零电流保持 270 秒期间持续满足条件与仿真约束，方计为成功。时间分和不均衡积分均不含保持期。</p>
<p>仅改进版训练 2500 次整包决策。第 @@BEST@@ 步的权重由 4 组独立验证工况选出。12 条改进版轨迹均经原版 SPMe 回放核验。原版 8 条直接采用归档保持记录，4 条提前停充并重新验证保持。</p>
<p>单个训练种子，且两种策略的训练目标不同。差值描述这两套策略在当前任务下的表现，无法单独量化算法结构的贡献。</p></footer>
</main><script>
const data=@@DATA@@, summary=@@SCORES@@;
const $=id=>document.getElementById(id), f=(x,n=2)=>x==null||x===''?'—':Number(x).toFixed(n);
const names={time_score_s:'停充时间分（s）',imbalance_soc_s:'累计不均衡（SOC·s）',success_pct:'完成率（%）',safety_pct:'约束满足率（%）',t80_s:'三芯均达到 80%（s）',balance_s:'首次均衡（s）',stable_balance_s:'持续均衡起点（s）',first_joint_s:'首次同时达标（s）'};
function delta(x,units,n=2){return '<span class="'+(x>0?'up':x<0?'down':'')+'">'+(x>0?'+':'')+f(x,n)+units+'</span>'}
for(const [k,name] of Object.entries(names)){
const row=summary[k],a=+row['MBA-RL'],b=+row['RG-QMIX'],pct=k.endsWith('pct'),d=+row.gain;
let change=!+row.n?'—':!d?'持平': (pct?(d>0?'提高 ':'下降 '):(d>0?'减少 ':'增加 '))+f(Math.abs(d))+(pct?' 个百分点':'%');
$('metrics').innerHTML+='<tr><td>'+name+'</td><td>'+row.n+'/12</td><td>'+f(row['MBA-RL'])+'</td><td>'+f(row['RG-QMIX'])+'</td><td class="'+(d>0?'up':d<0?'down':'')+'">'+change+'</td></tr>';
if(['time_score_s','imbalance_soc_s','success_pct'].includes(k))$('cards').innerHTML+='<section><small>'+name+'</small><br><strong>'+f(a)+' → '+f(b)+'</strong><p class="'+(d>0?'up':d<0?'down':'')+'">'+change+'</p></section>';
}
function draw(r,n,amps){
const y=amps?8:1,W=412,H=155, X=i=>43+i*348/n,Y=v=>128-v*108/y;
let html='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+(amps?'执行电流':'SOC')+'"><g font-family="system-ui" font-size="11" fill="#486069">';
for(const j of (amps?[0,2,4,6,8]:[0,.2,.4,.6,.8,1])){
html+='<path d="M43 '+Y(j)+'H391" stroke="'+(!amps&&j==.8?'#758590" stroke-dasharray="4,4':'#e1e7e9')+'"/><text x="36" text-anchor="end" y="'+(Y(j)+4)+'">'+(amps?j+' A':Math.round(100*j)+'%')+'</text>'}
for(let j=0;j<=4;j++){let i=Math.round(n*j/4);html+='<text x="'+X(i)+'" y="146" text-anchor="middle">'+(i*90)+'</text>'}
for(let cell=0;cell<3;cell++){let series=(amps?r.a:r.z).map(row=>row[cell]);
let d=series.map((v,i)=>(i?'L':'M')+X(i)+' '+Y(v)+(amps?'H'+X(i+1):'')).join(' ');
html+='<path fill="none" stroke="'+['#007d74','#bf501f','#6553b0'][cell]+'" stroke-width="2.2" stroke-linejoin="round" d="'+d+'"/>'}
return html+'</g></svg>'}
function update(id){
$('pick').value=id;
for(const el of $('cases').children)el.classList.toggle('active',el.dataset.id===id);
const rows=data[id],n=Math.max(...rows.map(r=>r.a.length));
$('init').textContent='初始 SOC　'+rows[0].z[0].map(v=>f(100*v,1)+'%').join(' / ');
$('charts').innerHTML=rows.map((r,i)=>'<div><h3>'+(i?'RG-QMIX':'MBA-RL')+'　'+(r.ok?'停充 '+r.time_score_s+' s':'未完成')+'</h3>'+draw(r,n,false)+draw(r,n,true)+'</div>').join('');
}
for(const [id,[a,b]] of Object.entries(data)){
$('pick').add(new Option(id,id));
const tr=document.createElement('tr');tr.dataset.id=id;tr.onclick=()=>update(id);
tr.innerHTML='<td><button>'+id+'</button></td><td>'+a.time_score_s+'</td><td>'+b.time_score_s+'</td><td>'+delta(a.time_score_s-b.time_score_s,'',0)+'</td><td>'+f(a.imbalance_soc_s)+'</td><td>'+f(b.imbalance_soc_s)+'</td><td>'+delta(a.imbalance_soc_s-b.imbalance_soc_s,'')+'</td>';
$('cases').appendChild(tr)}
$('pick').onchange=e=>update(e.target.value);update(Object.keys(data)[0]);
</script></body></html>'''
if __name__=='__main__':
    create(Path(sys.argv[1]),Path(sys.argv[2]))
