"""Recreate the paper tables from the recorded trials. Standard library only."""
import csv, json, math
from pathlib import Path
from statistics import median,mean
from collections import Counter
from counts import score
from audit_wide import count_bound
root=Path(__file__).resolve().parent/'results'
def read(name):return list(csv.DictReader((root/(name+'.csv')).open(encoding='utf8')))
def traces(name):return list(map(json.loads,(root/(name+'.jsonl')).read_text().splitlines()))
def group(name,T=None):
    rows=[r for r in read(name)if T is None or int(r['calls'])==T]
    ids=sorted({int(x['input'])for x in rows})
    assert len(ids)==6 and len({x['calls']for x in rows})==1
    methods=sorted({x['method']for x in rows})
    n=6 if name.startswith('micro')else 4
    assert len(rows)==len(ids)*n*len(methods)
    values={}
    for k in methods:
        values[k]=[]
        for i in ids:
            batch=[float(x['elapsed_ms'])/int(x['calls'])for x in rows if x['method']==k and int(x['input'])==i]
            assert len(batch)==n and all(math.isfinite(t)and t>0 for t in batch)
            values[k].append(median(batch))
    return values
def avg(g,k):return mean(g[k])
def pct(a,b):return 100*(a/b-1)
def gain(g,a,b):return pct(avg(g,b),avg(g,a))
def better(g,a,b):return sum(x<y for x,y in zip(g[a],g[b]))
def prior(k,b):return mean([median([float(r['whole_ms'])/24 for r in read('decode_'+str(b))if r['method']==k and int(r['prompt'])==j])for j in range(18,24)])
def earlier(k):
    z=read('factorial_32')
    return mean([median([float(r['steady_ms'])/16 for r in z if r['method']==k and int(r['prompt'])==j])for j in range(18,24)])
def perf(g,who,n,keys):
    return [[k,f'{avg(g,k):.3f}',f'{avg(g,k)*n:.2f}',f'{1000/avg(g,k):.2f}',f'{gain(g,who,k):+.2f}%'if who!=k else '---',str(better(g,who,k))+'/6'if who!=k else '---']for k in keys]
def paper():
    x=group('final_32');y=group('fresh_128');z=group('roll_32')
    m='p43.linked.2.kv';v='tree1.reuse.4'
    t1=perf(x,m,24,['ring.detach.2.kv','f44.detach.2.kv','p40.linked.2.kv','p43.old','p43.linked','p43.linked.4.kv',m])
    t2=perf(y,v,6,['rank0.old.2','tree1.old.4','tree1.copy.4','tree1.indexed.4','rank1.reuse.4',v])
    traces32=traces('final_32')
    first=traces('decode_32')
    assert len(traces32)==len(first)==6
    assert not set(t['prompt_hash']for t in traces('short_128'))&set(t['prompt_hash']for t in traces('fresh_128'))
    assert len({t['prompt_hash']for t in traces32+traces('short_128')+traces('fresh_128')})==18
    for a,b in zip(traces32,first):
        assert a['id']==b['id'] and a['last']==b['logit_sha256']
        assert a['parents'][:-1]==b['parents'][1:] and b['parents'][0]==[0]*32
    t3=[]
    for k in ['p40','p45','p41','p44','p42','p43']:
        u=Counter();w=Counter()
        for a in traces32:
            parent=[[0]*32]+a['parents'][:-1]
            for j,c in enumerate(score(parent,4,k)):
                u.update(c)
                if j>=8:w.update(c)
        expected=next(a for a in read('checks')if a['suite']=='factorial'and a['method']==k and a['width']=='32')
        assert all(int(expected[y])==w[x]for x,y in [('reads','logical_reads'),('replay','replay_steps'),('writes','writes')])
        t3.append([k,str(u['reads']),str(u['replay']),str(u['writes']),str(w['replay']),f'{earlier(k):.3f}'])
    t4=[];t5=[];t6=[]
    for b in [64,128,256]:
        g=group('micro_'+str(b))
        t4.append([str(b),*[f'{avg(g,k):.3f}'for k in ('rank0r4','rank1r4','tree1r4')],*[f'{gain(g,"tree1r4",k):+.2f}%'for k in ('rank0r4','rank1r4')]])
        for n in [2,6]:
            s=group('short_'+str(b),n)
            t5.append([str(b),str(n),*[f'{avg(s,k):.3f}'for k in ('rank0','rank2','tree2')],f'{gain(s,"tree2","rank2"):+.2f}%'])
        if b==128:
            for i,k in enumerate(['rank0','tree1','tree2','tree3']):
                tot=sum(v[1]for item in traces('short_128')for v in item['counts'][k])
                t6.append([str(1<<i),str(tot),f'{avg(g,k+"r4"):.4f}',f'{avg(group("short_128",6),k):.4f}'])
    t7=[]
    for b in [8,16,32,'PG19']:
        if b=='PG19':
            w={r['method']:float(r['ms_per_step'])for r in read('pg19/summary')}
        else:w={k:prior(k,b)for k in ('ring','f44','p40','p43')}
        t7.append([str(b),*[f'{w[k]:.3f}'for k in ('ring','f44','p43')],*[f'{pct(w[k],w["p43"]):+.2f}%'for k in ('ring','f44')]])
    win=[['method','ms_per_step','total_ms','steps_per_s','candidate_gain','candidate_wins']]
    header=win[0]
    return {'rolling':[header]+t1,'transfer':[header]+t2,
    'operations':[['method','loads24','updates24','writes24','updates9to24','prior_ms9to24']]+t3,
    'layers':[['width','solo','adjacent','ancestry','vs_solo','vs_adjacent']]+t4,
    'screen':[['width','calls','solo','rank4','tree4','vs_rank4']]+t5,
    'hierarchy':[['size','total_updates','state_ms_at_r4','model_ms_at_r2']]+t6,
    'legacy':[['width_or_PG19','direct','half','joint','vs_direct','vs_half']]+t7,
    'roll_only':[header]+perf(z,'p43.linked',24,sorted(z)),
    'paired_prompts':[['input','direct_ms','half_ms','off_ms','previous_ms','joint_ms']]+[[str(i+18),*[f'{x[k][i]:.5f}'for k in ['ring.detach.2.kv','f44.detach.2.kv','p40.linked.2.kv','p43.old',m]]]for i in range(6)]}
if __name__=='__main__':
    dest=root/'paper';dest.mkdir(exist_ok=True)
    for name,tab in paper().items():
        with (dest/(name+'.csv')).open('w',newline='')as f:csv.writer(f,lineterminator='\n').writerows(tab)
        print(name)
        for row in tab:print(' '.join(row))
