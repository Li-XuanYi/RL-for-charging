"""Make a portable summary of the paired E3 results. Read only already-computed metrics."""
from pathlib import Path
import csv,statistics,math
from html import escape
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parent
out=root/'multi/summary'
def read(file):
    with (out/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def fmt(n,p=2):
    return f"{float(n):,.{p}f}" if n not in (None,'') else '—'
def rate(a,b):
    return 100*(1-b/a) if a else 0
def arrow(val,pct=False):
    return ('↑ ' if val>0 else '↓ ' if val<0 else '')+fmt(abs(val))+(' pp' if pct else '%')
def color(v):
    return 'positive' if v>0 else 'negative' if v<0 else ''
def compare(val):
    return ('减少 ' if val>0 else '增加 ' if val<0 else '')+fmt(abs(val))+'%' if val else '持平'

def bars(choices,key,name,unit):
    pairs=[(r['seed'],float(r[key+'_MBA']),float(r[key+'_RG'])) for r in choices]
    cap=max(max(a,b) for i,a,b in pairs)
    groups=[]
    for i,a,b in pairs:
        pct=rate(a,b)
        html=f'<div class="entry"><strong>{i}</strong><div class="plots">'
        for cls,v in [('mba',a),('rg',b)]:
            html+=f'<div class="track"><div class="bar {cls}" style="width:{100*v/cap:.3f}%"></div><span>{fmt(v)}</span></div>'
        html+=f'</div><span class="value {color(pct)}">{compare(pct)}</span></div>'
        groups.append(html)
    return f'<section><h3>{name} <small>{unit}</small></h3><div class="cap"><span>种子</span><span>每个种子取 12 个工况的均值</span><span>变化</span></div>'+''.join(groups)+'</section>'

seeds=read('seeds.csv')
assert [int(r['seed']) for r in seeds]==[7,17,27,37,47]
summary={r['metric']:r for r in read('summary.csv')}
pairs=read('paired.csv')
runs=read('training.csv')
detail=read('cases.csv')
assert len(pairs)==60 and len(detail)==120
assert len(set(r['weights_sha256'] for r in runs))==5
traces=read('checks.csv')
assert sum(int(r['replay_passed']) for r in traces)==60
print('Selected checkpoints / train minutes',[(r['seed'],r['selected'],round(float(r['train_s'])/60,1)) for r in runs])
for method in ['MBA-RL','RG-QMIX']:
    met=[r for r in detail if r['method']==method]
    denom=sum(int(r['requests']) for r in met)
    print(method, 'max fraction and intervention fraction', [sum(int(r[key]) for r in met)/denom for key in ['max_requests','reductions']])
    print('Incomplete', [(r['seed'],r['case'],r['reason']) for r in met if int(r['success_pct'])!=100])
for k in ['time_score_s','imbalance_soc_s','t80_s','balance_s']:
    row=summary[k]
    vals=[float(r[k+'_MBA'])-float(r[k+'_RG']) for r in pairs if r[k+'_MBA'] and r[k+'_RG']]
    print(k,[round(float(row[v]),4) if row[v] else None for v in ('mba_mean','mba_sd','rg_mean','rg_sd','gain')],
          'wins/ties/losses:',[sum(x>0 for x in vals),sum(x==0 for x in vals),sum(x<0 for x in vals)])
    if k in ['time_score_s','imbalance_soc_s']:
        for tag in ['MBA','RG']:
            means=[statistics.mean(float(r[k+'_'+tag]) for r in pairs if r['seed']==s['seed']) for s in seeds]
            assert math.isclose(statistics.mean(means),float(row[tag.lower()+'_mean']))
            assert math.isclose(statistics.stdev(means),float(row[tag.lower()+'_sd']))
        for s in seeds:
            print(s['seed'],fmt(s[k+'_MBA']),fmt(s[k+'_RG']),fmt(s[k+'_gain']))
metrics=[
 ('time_score_s','停充时间分','秒'),('imbalance_soc_s','累计不均衡','SOC·s'),
 ('success_pct','完成率','%'),('safe_pct','约束满足率','%'),
 ('t80_s','三芯均达到 80%','秒'),('balance_s','首次均衡','秒'),
 ('stable_balance_s','持续均衡起点','秒'),('joint_onset_s','首次同时达标','秒')]
head='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>五种子充电与均衡对比</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums;background:#f4f6f6;color:#162f3f;margin:0}
main{max-width:1080px;width:95%;margin:34px auto}header{border-top:4px solid #1f4856;padding-top:15px}
h1{font-size:clamp(23px,4vw,34px);margin:6px 0}h3{margin:0 0 12px;font-size:17px}
small,.cap,footer{font-size:13px;color:#506572}small{font-weight:normal}p{margin:6px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:15px 0}
section{border:1px solid #d6dfe4;background:#fff;padding:19px 21px;border-radius:11px;min-width:0}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #edf0f3;padding:7px 10px;font-size:14px}
td:first-child,th:first-child{text-align:left}th{background:#eff3f5}th:nth-child(3){color:#35628f}th:nth-child(4){color:#a94412}.roll{overflow-x:auto}
.positive{color:#006c54}.negative{color:#ad3a26}.value{font-size:13px;text-align:right}
.cap,.entry{display:grid;grid-template-columns:35px 1fr 95px;align-items:center;gap:6px}
.cap span:last-child{text-align:right}.cap{font-size:12px}
.entry{padding:9px 0;border-bottom:1px solid #e1e8e9}.entry:last-child{border-bottom:0}
.bar{height:10px;border-radius:1px 4px 4px 1px}.mba{background:#396b99}.rg{background:#c15821}
.track{position:relative;width:calc(100% - 75px);height:20px;display:flex;align-items:center}
.track span{position:absolute;left:100%;width:75px;text-align:right;font-size:13px}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;margin-top:14px}
i{display:inline-block;width:13px;height:10px;margin-right:6px}
footer{padding:6px 4px 30px}section+section{margin:0}
@media(max-width:790px){.grid{grid-template-columns:1fr}section{padding:13px}.cap,.entry{grid-template-columns:28px 1fr 84px}.cap{font-size:11px}.track{width:calc(100% - 63px)}.track span{width:63px;font-size:12px}.value{font-size:12px}}
@media print{section{break-inside:avoid}body{background:white}main{margin:0 auto}.bar{print-color-adjust:exact}}
</style>
<main><header><small>E3　/　SPMe　三电芯　/　种子 7、17、27、37、47</small>
<h1>充至 80% 并均衡，五个种子的表现如何？</h1>
<p>每个种子测试 12 组相同的未见初始状态。两套策略各有 60 条轨迹。</p>
<div class="legend"><span><i class="mba"></i>MBA-RL　原 90% 策略按 80% 重算</span><span><i class="rg"></i>RG-QMIX　80% 目标训练</span></div>
</header><div class="grid">'''
page=head+bars(seeds,'time_score_s','停充时间分','秒')+bars(seeds,'imbalance_soc_s','累计不均衡','SOC·s')+'</div>'
page+='<section><h3>五个种子的均值与样本标准差</h3><div class="roll"><table><tr><th>指标</th><th>配对数</th><th>MBA-RL</th><th>RG-QMIX</th><th>变化</th></tr>'
for key,label,unit in metrics:
    row=summary[key]
    new=fmt(row['rg_mean'])+' ± '+fmt(row['rg_sd'])
    old=fmt(row['mba_mean'])+' ± '+fmt(row['mba_sd'])
    g=float(row['gain']) if row['gain'] else 0
    delta=(f'{g:+.2f} 个百分点' if key.endswith('pct') else compare(g)) if g else ('持平' if row['gain'] else '—')
    page+=f'<tr><td>{label}（{unit}）</td><td>{row["paired_cases"]}/60</td><td>{old}</td><td>{new}</td><td class="{color(g)}">{delta}</td></tr>'
page+='''</table></div><p><small>时间与累计不均衡越小越好。首次达到条件按 1 Hz 采样，实际停充按 90 秒决策点判断。未完成计 5400 秒。若某个时刻未发生，事件时间按双方都观测到的工况配对统计。表中变化按两列的种子均值计算。</small></p></section>'''
page+='<div class="grid"><section><h3>选模和训练记录</h3><div class="roll"><table><tr><th>种子</th><th>反事实样本</th><th>选中步数</th><th>训练分钟</th></tr>'
for r in runs:
    page+=f'<tr><td>{r["seed"]}</td><td>{r["pairs"]}</td><td>{r["selected"]}</td><td>{fmt(float(r["train_s"])/60,1)}</td></tr>'
page+='</table></div><small>每个种子完成 2500 步、50 次梯度更新。用 4 个独立验证工况选模。训练时长不含选模和回放。</small></section>'
page+='<section><h3>实际请求与筛查干预</h3><div class="roll"><table><tr><th>策略</th><th>最大电流请求</th><th>筛查降流</th></tr>'
for m in ('MBA-RL','RG-QMIX'):
    cases=[r for r in detail if r['method']==m]
    total=sum(int(r['requests']) for r in cases)
    page+=f'<tr><td>{m}</td>'+''.join(f'<td>{sum(int(r[x]) for r in cases)/total:.2%}</td>' for x in ['max_requests','reductions'])+'</tr>'
page+='''</table></div><p><small>按全部充电阶段的单芯请求统计，最大电流为 7.5 A。实际电流受到预测筛查影响。原版和改进版训练目标不同，表中差异无法单独归因于智能体协作或排序损失。</small></p></section></div>'''
page+='<section><h3>种子 17 对均值的影响</h3><p>种子 17 的基线停充时间最长。保留全部 5 个种子作为主结果，另看去掉种子 17 后的 4 个种子，检查改善是否仍然存在。</p>'
for key,name in [('time_score_s','平均停充时间分（秒）'),('imbalance_soc_s','累计不均衡（SOC·s）')]:
    a,b=[statistics.mean(float(r[key+'_'+tag]) for r in seeds if r['seed']!='17') for tag in ['MBA','RG']]
    page+=f'<p>{name}　{fmt(a)} → {fmt(b)}　<b>{compare(rate(a,b))}</b></p>'
    print('Without seed 17',key,a,b,rate(a,b))
page+='</section>'
page+=f'''<footer>完成要求每芯 SOC 至少 80%，三芯总体标准差不超过 0.02，且保持 270 秒零电流时满足条件及约束。停充时间和累计不均衡均排除保持期。原版使用已有执行电流，重新验证了 {sum(int(r["new_mba_holds"]) for r in traces)} 次提前停止后的保持。全部 60 条改进版测试轨迹已用原版 SPMe 独立回放核验。</footer></main></html>'''
(out/'report.html').write_text(page,encoding='utf8')
