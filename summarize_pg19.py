"""Validate the PG-19 independent run and recover every cell in the transfer table."""
import argparse,csv,json,statistics
from pathlib import Path
from counts import score
from collections import Counter

def summarize(folder):
    trials=list(csv.DictReader((folder/'decode_16.csv').open()))
    traces=list(map(json.loads,(folder/'decode_16.jsonl').open()))
    names=['ring','f44','p40','p43']
    assert len(trials)==120 and [t['id'] for t in traces]==list(range(6))
    for i,t in enumerate(traces):
        assert t['B']==16 and set(t['checks'])==set(names)
        assert len({t['bytes'][k]for k in names[1:]})==1
        assert len(t['parents'])==24 and all(len(x)==16 and 0<=min(x)<=max(x)<16 for x in t['parents'])
        for k,c in t['checks'].items():
            assert c['equal'] and c['last_logit_max']==0 and c['same_candidates']==c['total']==384
            if k.startswith('p'):
                work=Counter()
                for w in score(t['parents'],4,k)[8:]:work.update(w)
                assert all(work[q]==v for q,v in c['work'].items())
        for j in range(4):
            r=[x for x in trials if int(x['prompt'])==i and int(x['rep'])==j]
            assert [int(x['pos']) for x in r]==list(range(5))
            assert all(int(x['B'])==16 and float(x['whole_ms'])>0 for x in r)
            order=[x['method']for x in r]
            assert sorted(order)==sorted(names+['repeat'])
            if j%2:assert order==last[::-1]
            last=order
    med={k:[statistics.median(float(x['whole_ms']) for x in trials if x['method']==k and int(x['prompt'])==i)for i in range(6)] for k in names+['repeat']}
    avg={k:statistics.mean(v)for k,v in med.items()}
    mem={}
    if (folder/'memory.json').exists():
        data=json.loads((folder/'memory.json').read_text())
        assert [m['method']for m in data]==names
        assert len({m['pre_decode_bytes']for m in data})==1
        assert all(m['logit_sha256']==traces[0]['logit_sha256']for m in data)
        for m in data:
            assert m['peak_bytes']-m['model_bytes']==m['above_bytes']
            mem[m['method']]=m['above_bytes']/1048576
    with (folder/'summary.csv').open('w',newline='')as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('method whole_ms ms_per_step steps_per_s time_vs_direct speedup_vs_direct joint_gain_percent joint_wins above_model_mib'.split())
        for k,d in avg.items():
            row=[k,d,d/24,24000/d,d/avg['ring'],avg['ring']/d,100*(d/avg['p43']-1),sum(a<b for a,b in zip(med['p43'],med[k])),mem.get(k,'')]
            print(*row);w.writerow(row)
    return med
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results/pg19'))
    summarize(p.parse_args().root)
