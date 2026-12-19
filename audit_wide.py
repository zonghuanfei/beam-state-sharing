"""Recompute the short and rolling tables, check alignment of paths, and summarize timings."""
from pathlib import Path
from collections import Counter
import sys,json,statistics as st,csv,math
R=Path('results')
def read(p):return list(map(json.loads,p.open(encoding='utf8')))
def count_bound(parents,B,m):
    q=[()]*B;record=[]
    for j,next_parent in enumerate(parents):
        saved=sum(n//(1<<l)for k in range(j)for n in Counter(v[k]for v in q).values()for l in range(1,m.bit_length()))
        record.append([B//m,j*B-saved])
        q=[q[p]+(p,)for p in next_parent]
    return record
def calc(fn,allow=False):
    rows=list(csv.DictReader(fn.open()))
    if not rows:return []
    name=fn.stem;B=int(rows[0]['width'])
    micro=name.startswith('micro')
    short=name.startswith('short')
    traces=read(fn.with_suffix('.jsonl')) if not micro else []
    if not allow and not micro:assert len(traces)==6
    if not micro:
        for tr in traces:
            assert len(tr['parents'])== (6 if short else int(tr['calls']))
            assert all(len(row)==B and all(0<=v<B for v in row)for row in tr['parents'])
            for k,v in tr['counts'].items():
                if k.startswith('tree'):
                    group=1<<int(k[4]);assert v==count_bound(tr['parents'],B,group),(k,tr['parents'])
    tab=[]
    for t in sorted({int(r['calls'])for r in rows}):
        data=[r for r in rows if int(r['calls'])==t]
        names=sorted({r['method'] for r in data})
        num=6 if micro else 4
        ids=sorted({int(r['input']) for r in data if sum(s['input']==r['input'] for s in data)==num*len(names)})
        if not ids:continue
        if not allow:assert len(ids)==6 and len(data)==6*num*len(names)
        for j in ids:
            for i in range(num):
                batch=[r for r in data if int(r['input'])==j and int(r['rep'])==i]
                assert [int(r['pos'])for r in batch]==list(range(len(names)))
                order=[r['method']for r in batch]
                assert sorted(order)==names
                if i%2:assert order==old[::-1]
                old=order
        med={k:[st.median(float(r['elapsed_ms'])/t for r in data if r['method']==k and int(r['input'])==j)for j in ids]for k in names}
        avg={k:st.mean(v) for k,v in med.items()}
        comp=['tree2'] if short else (['tree1r4']if micro else (['p43.linked']if name.startswith('roll')else ['tree1.reuse.4','tree1.indexed.4'] if name.startswith('fresh')else ['p43.linked.2.kv','p43.linked.4.kv']))
        for a in comp:
            for b in names:
                gain=100*(avg[b]/avg[a]-1)
                wins=sum(x<y for x,y in zip(med[a],med[b]))
                tab.append([name,t,len(ids),a,b,avg[a],avg[b],gain,wins])
                if b in ('rank0','rank2','rank1r4','rank0r4') or not(micro or short):
                    print('%s t%d n%d %s/%s: %.4f vs %.4f (%+.2f%% %d/%d)'%(name,t,len(ids),a,b,avg[a],avg[b],gain,wins,len(ids)))
    return tab
def main():
    partial=len(sys.argv)>1
    names=['short_64','short_128','short_256','micro_64','micro_128','micro_256','roll_32','fresh_128','final_32']
    allrows=[]
    for name in names:
        p=R/(name+'.csv')
        if partial and not p.exists():continue
        allrows+=calc(p,partial)
    if partial:return
    old=read(R/'archive_declarations.jsonl')
    for run in ('roll','final'):
        new=read(R/(run+'_32.jsonl'))
        for a,b in zip(new,old):
            assert a['id']==b['id']and a['last']==b['logit_sha256']
            assert a['parents'][:-1]==b['parents'][1:]
    with (R/'comparisons.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('suite steps prompts candidate reference candidate_ms_per_step reference_ms_per_step gain_pct wins'.split())
        w.writerows(allrows)
    print('PASS: complete trials and pair order, hierarchical bounds, and archived final logits and overlapping parents.')
if __name__=='__main__':main()
