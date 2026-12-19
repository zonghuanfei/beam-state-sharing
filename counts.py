"""Count checkpoint loads and scalar transition recurrences per row, not DRAM bytes."""
from functools import lru_cache
from collections import defaultdict,Counter
import random
def score(pmap,K,policy,verify=False):
    B=len(pmap[0])
    pool=list(range(B));old=[()]*B;off=[0]*B
    res=[]
    for t,p in enumerate(pmap):
        u=[pool[j] for j in p]
        x=[old[j] for j in p]
        start=[off[j]for j in p]
        d=len(x[0]); fold=d==2*K
        cap=K if fold else d
        def join(i,j):
            assert u[i]==u[j] and start[i]==start[j]
            k=start[i]
            while k<cap and x[i][k]==x[j][k]:k+=1
            return k-start[i]
        done=set();pairs=[]
        if policy[0]=='p' and policy[-1] not in '05':
            for depth in (range(cap,-1,-1)if policy[-1] in '23' else [0]):
                groups=defaultdict(list)
                for i in range(B):
                    if i in done or (depth and depth<=start[i]):continue
                    key=x[i][depth-1]if depth else u[i]
                    groups[key].append(i)
                for v in groups.values():
                    for i,j in zip(v[::2],v[1::2]):
                        done.update([i,j]);pairs.append((i,j))
        gain=sum(join(i,j)for i,j in pairs)
        if policy[0]=='p' and policy[-1] in '23':
            bound=0
            for h in range(cap):
                a=Counter(x[i][h]for i in range(B)if start[i]<=h)
                bound+=sum(v//2 for v in a.values())
            assert bound==gain
            assert len(pairs)==sum(v//2 for v in Counter(u).values())
            if verify:
                @lru_cache(None)
                def opt(S):
                    if not S:return (0,0)
                    i=min(S);R=S-{i}
                    best=opt(R)
                    for j in R:
                        if u[i]==u[j]:
                            a,b=opt(R-{j});best=max(best,(a+1,b+join(i,j)))
                    return best
                assert opt(frozenset(range(B)))==(len(pairs),gain)
        cnt=dict(t=t,replay=sum(d-z for z in start)-gain,reads=B-len(pairs),writes=0,
                 pairs=len(pairs),shared=gain,extra=sum(start))
        if fold:
            g=defaultdict(list)
            for i,q in enumerate(x):g[q[K-1]].append(i)
            cnt['writes']=len(g)
            pool=[v[K-1]for v in x];off=[0]*B
            if policy in ('p43','p44','p45','p23'):
                for ids in g.values():
                    z=0
                    for h in range(K,d):
                        if len({x[i][h]for i in ids})!=1:break
                        z+=1
                    if verify:
                        choices=[v for v in range(K,d+1)if len({x[i][:v]for i in ids})==1]
                        assert max(choices)==K+z
                    for i in ids:off[i]=z
            old=[v[K:]+(i,)for i,v in enumerate(x)]
        else:pool=u;off=start;old=[v+(i,)for i,v in enumerate(x)]
        res.append(cnt)
    return res
if __name__=='__main__':
    r=random.Random(667)
    for i in range(350):
        b=r.randint(2,10);K=r.choice([2,4])
        p=[[r.randrange(b)for _ in range(b)]for j in range(24)]
        for k in ('p42','p43'):score(p,K,k,True)
    print('checked 16800 time points against enumeration')
