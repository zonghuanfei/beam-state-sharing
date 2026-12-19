"""Recalculate every primary table from per-run CSVs and validate the route logs.
No torch, model or GPU required."""
from pathlib import Path
import sys,csv,json,statistics as stat,collections
from counts import score
def measure(root,tag,B,partial=False):
    fixed=tag=='kernels'
    ref='p43'
    repeat='p41' if tag=='factorial' else 'f44'
    name=f'{tag}_{B}'
    rows=list(csv.DictReader((root/(name+'.csv')).open()))
    traces=list(map(json.loads,(root/(name+'.jsonl')).open()))
    methods=(['ring','vFull','vReplay','f44','p43']if fixed else ['p40','p45','p41','p44','p42','p43'])+['repeat']
    if tag=='decode':methods=['ring','f44','p40','p43','repeat']
    ids=[a['id']for a in traces if sum(int(r['prompt'])==a['id']for r in rows)==4*len(methods)]
    if not partial:
        assert ids==list(range(18,24)) and len(rows)==6*4*len(methods) and len(traces)==6
    if not ids:return [],[],[]
    for j in ids:
        for i in range(4):
            batch=[r for r in rows if int(r['prompt'])==j and int(r['rep'])==i]
            assert sorted(r['method']for r in batch)==sorted(methods)
            assert [int(r['pos']) for r in batch]==list(range(len(methods)))
            order=[r['method']for r in batch]
            if i%2:assert order==prev[::-1]
            prev=order
        rec=next(a for a in traces if a['id']==j)
        assert len(rec['parents'])==24 and all(len(r)==B and max(r)<B and min(r)>=0 for r in rec['parents'])
        if tag=='factorial':assert len(set(rec['bytes'].values()))==1
        else:assert rec['bytes']['p43']==rec['bytes']['f44']
        if tag=='decode':assert rec['bytes']['p43']==rec['bytes']['p40']
        assert set(rec['checks'])==set(methods[:-1])
        for k,info in rec['checks'].items():
            if k not in ('vFull','vReplay'):
                assert info['equal'] and info['total']==info['same_candidates']==B*24
            if k.startswith('p'):
                c=collections.Counter()
                for r in score(rec['parents'],4,k)[8:]:c.update(r)
                assert all(c[key]==n for key,n in info['work'].items())
    trace=[a for a in traces if a['id']in ids]
    out=[]; comparisons=[]; checks=[]
    for k in methods[:-1]:
        c=[a['checks'][k] for a in trace]
        eq=all(r['equal']for r in c)
        hits=sum(r['same_candidates'] for r in c)
        n=sum(r['total'] for r in c)
        checks.append([tag,B,k,hits,n,hits/n,eq,stat.mean(r['last_logit_mae']for r in c),max(r['last_logit_max']for r in c),
                    trace[0]['bytes'][k],*[sum(r.get('work',{}).get(x,0)for r in c) if k.startswith('p') else '' for x in ['reads','replay','writes']]])
    for field,div in ([('whole_ms',24)] if tag=='decode' else [('steady_ms',16),('short_ms',4)]):
        table={m:[stat.median(float(r[field])/div for r in rows if r['method']==m and int(r['prompt'])==j) for j in ids]for m in methods}
        for m,v in table.items():out.append([tag,B,field,m,len(v),stat.mean(v),1000/stat.mean(v)])
        pairs=[(ref,k)for k in methods if k!=ref]+[('repeat',repeat)]
        if tag=='factorial':pairs+=[('p45','p40'),('p41','p40'),('p42','p41'),('p44','p41'),('p44','p45')]
        for a,b in pairs:
            u,v=table[a],table[b]
            comparisons.append([tag,B,field,a,b,100*(sum(v)/sum(u)-1),sum(x<y for x,y in zip(u,v)),len(ids)])
        print(name,field,len(ids),' '.join(k+' %.4f'%stat.mean(v)for k,v in table.items()))
        print(' '.join(f'{r[3]}/{r[4]} {r[5]:+.2f}%({r[6]})'for r in comparisons if r[2]==field))
    return out,comparisons,checks
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('results'))
    root=ap.parse_args().root
    acc=[[],[],[]]
    for tag in ['kernels','factorial','decode']:
        for B in (8,16,32):
            for o,t in zip(acc,measure(root,tag,B)):o.extend(t)
    for B in (8,16,32):
        def hashes(name):
            return [(t['id'],t['parents'],t['token_sha256'],t['logit_sha256'])for t in map(json.loads,(root/f'{name}_{B}.jsonl').open())]
        assert hashes('kernels')==hashes('factorial')==hashes('decode')
    print('Identical input paths and final reference logits across experiments.')
    for f,h,t in zip(['times','effects','checks'],['suite width phase method n ms_per_step steps_per_s','suite width phase method baseline improvement_percent wins n','suite width method chosen_overlap_count chosen_count overlap final_logits_equal mean_final_mae max_final_error state_bytes logical_reads replay_steps writes'],acc):
        with (root/(f+'.csv')).open('w',newline='')as out:
            w=csv.writer(out,lineterminator='\n');w.writerow(h.split());w.writerows(t)
if __name__=='__main__':main()
