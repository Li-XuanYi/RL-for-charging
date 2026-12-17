import csv,json,math,statistics as st,sys
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter as col
def read(f):
 with open(f,encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
names={'RG-QMIX':'RG-QMIX','qmix':'MBA-RL','mappo':'离散 MAPPO','iql_shared':'共享 IQL','dqn':'集中式 DQN','sac':'SAC','mappo_continuous':'连续 MAPPO','cccv':'离散 CC-CV','cccv_continuous':'连续 CC-CV','soc_rule':'SOC Rule'}
fields=dict(time='停充时间分 s',area='累计不均衡 SOC·s',t80='三芯≥80% s',balance='首次均衡 s',stable='持续均衡起点 s',joint='首次联合达标 s',success='完成率 %',safe='约束满足率 %',hold='保持通过率 %',vmax='峰值电压 V',tmax='峰值温度 K',zmax='最高 SOC',min_end='终点最低 SOC',sd_end='终点 SOC 标准差',energy='总充入能量 Wh',ah='总充入电量 Ah',intervene='整包干预步占比 %',maxreq='单芯满流请求率 %',steps='决策次数',duration='充电段长度 s',losses='均衡后失衡次数',z1='终点 SOC 1',z2='终点 SOC 2',z3='终点 SOC 3')
seeds=[7,17,27,37,47]
def group(m):return '规则' if m in ['cccv','cccv_continuous','soc_rule'] else ('连续学习' if m in ['sac','mappo_continuous'] else '离散学习')
def avg(a):return st.mean(a) if a else None
data=json.load(open('cross_results.json'))
orig=json.load(open('cross.json'))
def key(r):return (r['m'],r['s'],r['c'])
ref={key(r):r for r in orig}
assert len(data)==456 and set(map(key,data))==set(ref)
known={(r['method'],int(r['seed']),r['case']):r for r in read('all_seeds/multi/summary/cases.csv')}
errors=[]
for r in data:
 m,s,c=key(r)
 if not r['success']:r['stable']=None
 r.update(zip(['z1','z2','z3'],r['final']))
 old=ref[key(r)]['old']
 if m in ('qmix','RG-QMIX'):
  test=known[names[m],s,c]
  assert abs(float(test['time_score_s'])-r['time'])<1e-4
  assert abs(float(test['imbalance_soc_s'])-r['area'])<1e-5
 if old and int(old['decision_count'])==r['steps']:
  errors.append(abs(float(old['soc_std_integral_soc_s'])-r['area']))
 if not r['success']:print('FAIL',key(r),r['time'],r['duration'],r['safe'],r['joint'])
print('control checks',len(errors),max(errors),'error', [max(r['err'][i] for r in data) for i in range(3)])
assert max(errors)<1e-4
data.sort(key=lambda r:(list(names).index(r['m']),r['s'],r['c']))
detail={};summary={};sds={}
for m in names:
 a=[r for r in data if r['m']==m]
 ss=seeds if group(m)!='规则' else [-1]
 for s in ss:
  x=[r for r in a if r['s']==s];assert len(x)==12
  detail[m,s]={k:avg([r[k] for r in x if r[k]!=None]) for k in fields}
 summary[m]={k:avg([detail[m,s][k] for s in ss if detail[m,s][k]!=None]) for k in fields}
 sds[m]={k:st.stdev(v) if len(v)>1 else None for k in fields if (v:=[detail[m,s][k] for s in ss if detail[m,s][k]!=None]) or True}
 print(m,*[round(v,3) if v!=None else None for v in list(summary[m].values())[:12]],'sd',round(sds[m]['time'] or 0,3),round(sds[m]['area'] or 0,4))
 print('area', [round(detail[m,s]['area'],2) for s in ss])
wb=Workbook();wb.remove(wb.active)
def sheet(name,title,sub,head,rows,freeze=2):
 ws=wb.create_sheet(name);ws.sheet_view.showGridLines=False
 ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
 for j,txt in enumerate([title,sub],1):
  ws.merge_cells(start_row=j,start_column=1,end_row=j,end_column=min(len(head),10))
  t=ws.cell(j,1,txt);t.font=Font(name='Microsoft YaHei',bold=j==1,size=15 if j==1 else 10,color='FFFFFF' if j==1 else '194653')
  t.fill=PatternFill('solid',fgColor='103948' if j==1 else 'DBECE9');t.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
  ws.row_dimensions[j].height=35
 ws.append(head)
 for i,row in enumerate(rows):ws.append(row)
 ws.freeze_panes=col(freeze+1)+'4';ws.auto_filter.ref='A3:'+col(len(head))+str(len(rows)+3)
 ws.row_dimensions[3].height=40
 for j,h in enumerate(head,1):
  ws.column_dimensions[col(j)].width=min(37,max(16,len(h)*1.75,20 if j==1 else 14))
 for idx,row in enumerate(ws.iter_rows(min_row=3),3):
  rg=any(c.value=='RG-QMIX' for c in row[:3]);hdr=idx==3
  if not hdr:ws.row_dimensions[idx].height=21
  for j,c in enumerate(row):
   c.fill=PatternFill('solid',fgColor='24647A' if hdr else 'CEF1E7' if rg else 'F0F5F8' if idx%2 else 'FFFFFF')
   c.font=Font(name='Microsoft YaHei',bold=hdr or rg,size=10,color='FFFFFF' if hdr else '163343')
   c.alignment=Alignment(horizontal='center' if hdr else 'right' if isinstance(c.value,(float,int)) else 'left',vertical='center',wrap_text=hdr)
   if isinstance(c.value,float):c.number_format='0.0000' if ('SOC' in head[j] and '累计' not in head[j]) or '电压' in head[j] else '#,##0.00'
 ws.sheet_properties.tabColor='058568' if len(wb.sheetnames)<5 else '46778D'
note='学习算法按 5 个种子等权汇总，每个种子 12 个工况。规则控制器只有 12 个工况，不重复计数。原有策略按 80% 重新停止并复核保持。'
hh=['算法','类别']+list(fields.values())
sheet('均值','80% 充电与均衡  /  10 种方法',note,hh,[[names[m],group(m),*summary[m].values()] for m in names])
for k,n in [('time','时间分'),('area','累计不均衡'),('t80','达到80%'),('balance','首次均衡'),('stable','持续均衡'),('joint','联合达标'),('success','完成率'),('safe','约束满足率')]:
 sheet(n,fields[k]+'  /  各种子均值',note,['算法','类别']+['种子 '+str(s) for s in seeds]+['均值','样本标准差'],[[names[m],group(m)]+[detail.get((m,s),{}).get(k) for s in seeds]+[summary[m][k],sds[m][k]] for m in names])
sheet('逐种子指标','35 组训练结果与 3 种规则控制器','每行对应相同的 12 个未见初始状态。峰值列为各工况峰值的平均值。',['算法','种子']+list(fields.values()),[[names[m],s if s!=-1 else '固定',*vals.values()] for (m,s),vals in detail.items()])
sheet('标准差','五个种子均值的样本标准差','规则控制器不涉及训练随机性。',hh,[[names[m],group(m),*sds[m].values()] for m in names])
sheet('工况明细','全部 456 条 80% 评估记录','事件未发生时对应时刻留空。完成率、约束满足率和保持通过率在本表中以 100 或 0 表示单次是否通过。',['算法','种子','工况']+list(fields.values())+['终止原因'],[[names[r['m']],r['s'] if r['s']!=-1 else '固定',r['c']]+[r[k] for k in fields]+['' if r['success'] else ref[key(r)]['old']['failure_reason']] for r in data],3)
sheet('口径说明','复核说明','数据来自论文 E3 归档和 SSH107 的 RG-QMIX 训练结果。',['项目','说明','补充一','补充二'],[
 ['训练目标','RG-QMIX 80%','其余学习方法 90%','统一评估 80%'],
 ['时间分','每 90 秒停充判定','失败记 5400 秒','不含保持期'],
 ['完成条件','三芯均达到 80%','总体标准差 ≤ 0.02','零流保持 270 秒'],
 ['采样','1 Hz','未发生事件留空','按可用事件求均值'],
 ['累计不均衡','梯形积分','仅含充电段','SOC 使用 0 到 1'],
 ['约束','4.2 V','309 K','SOC ≤ 0.95'],
 ['干预','任一芯实际电流','与请求电流不同','按整包步数统计'],
 ['满流请求','单芯请求 7.5 A','按单芯次数统计','不含保持期'],
 ['原始归档','原90%明细保留','未经80%重算','不含新策略']])
for c in 'ABCD':wb['口径说明'].column_dimensions[c].width=32
raw=read('others7/episode_metrics.csv')
raw=[r for r in raw if r['test_family']=='random_nominal']
def num(x):
 try:return float(x)
 except:return x
sheet('原90%明细','原始 E3 归档  /  90% 任务','本页是原始记录，含硬件计时与各电芯分项。未用于 80% 任务的直接排名。',list(raw[0]),[[num(x) for x in r.values()] for r in raw],4)
wb.save('E3_all_80.xlsx')
print('checked',len(load_workbook('E3_all_80.xlsx',read_only=True).sheetnames))
for n in ['均值','逐种子指标','工况明细']:
 with open(n+'.csv','w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(wb[n].iter_rows(min_row=3,values_only=True))
