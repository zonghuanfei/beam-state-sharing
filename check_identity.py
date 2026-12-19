"""Test the replay identity per decoding step for all paired policies.
The root labels use (depth, slot), not token values. No accelerator is needed."""
from pathlib import Path
from collections import Counter,defaultdict
from counts import score
import csv,json,random,argparse

def schedule(parents,k):
    B=len(parents[0])
    root=list(range(B));extra=[0]*B;history=[()]*B
    for p in parents:
        x=[history[i] for i in p]
        r=[root[i] for i in p]
        z=[extra[i] for i in p]
        groups=defaultdict(list)
        for j,u in enumerate(r):groups[u].append(j)
        assert all(len({z[j] for j in g})==1 for g in groups.values())
        limit=k if len(x[0])==2*k else len(x[0])
        assert all(z[i]<=limit for i in range(B))
        for g in groups.values():
            a=z[g[0]]
            assert all(x[j][:a]==x[g[0]][:a] for j in g)
        yield sum(z),sum((len(g)+1)//2*z[g[0]] for g in groups.values())
        if len(x[0])==2*k:
            r=[v[k-1]for v in x]
            z=[]
            for i in range(B):
                a=k
                while a<2*k and all(x[j][a]==x[i][a] for j in range(B) if r[j]==r[i]):a+=1
                z.append(a-k)
            x=[v[k:] for v in x]
        root=r;extra=z;history=[v+(j,)for j,v in enumerate(x)]

def check(parents,k=4):
    # IDs denote the policy. The replay counter receives k separately.
    tab={i:score(parents,k,'p4'+str(i)) for i in range(6)}
    for t,(solo,packed)in enumerate(schedule(parents,k)):
        s=[tab[i][t]for i in range(6)]
        a,b,c,d,e,f=[x['replay'] for x in s]
        assert len({x['writes']for x in s})==1
        assert len({s[j]['reads']for j in (1,2,3,4)})==1
        assert a-f==solo and b-e==c-d==packed
        assert b-c==e-d>=0
        yield dict(step=t+1,unpaired_drop=solo,paired_drop=packed,
                   overlap=solo-packed,partner_gap=b-c,partner_gap_after=e-d)

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--root',type=Path,default=Path('results'))
    root=arg.parse_args().root
    rng=random.Random(82547)
    n=0
    for j in range(350):
        b=rng.randint(2,10);k=rng.choice([2,4])
        seq=[[rng.randrange(b)for _ in range(b)]for t in range(24)]
        n+=len(list(check(seq,k)))
    print(n,'random tree steps')
    rows=[]
    for sub in ['decode_8','decode_16','decode_32','pg19/decode_16']:
        sums=Counter()
        for rec in map(json.loads,(root/(sub+'.jsonl')).read_text().splitlines()):
            for d in check(rec['parents']):
                rows.append(dict(trace=sub,prompt=rec['id'],**d))
                if d['step']>8:sums.update(d)
        del sums['step']
        print(sub,dict(sums))
    assert len(rows)==576
    with (root/'identity.csv').open('w',newline='')as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
