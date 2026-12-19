"""Check the balanced-subtree replay bound using exhaustive subset DP.
Observations are rooted paths; path IDs at each depth denote a unique subtree."""
from functools import lru_cache
from collections import Counter,defaultdict
from itertools import combinations
import random,sys
def solve(x,m,weights):
    B=len(x);depth=len(weights)
    @lru_cache(None)
    def group(a):
        if len(a)==1:return 0
        half=len(a)//2
        reward=sum(weights[j] for j in range(depth)if len({x[i][j]for i in a})==1)
        return reward+max(group((a[0],)+h)+group(tuple(b for b in a[1:]if b not in h))for h in combinations(a[1:],half-1))
    def forest(a):
        if not a:return 0
        if len(a)==m:return group(a)
        return max(group((a[0],)+h)+forest(tuple(b for b in a[1:]if b not in h))for h in combinations(a[1:],m-1))
    theory=sum(weights[j]*(c//(1<<l))for j in range(depth)for c in Counter(v[j]for v in x).values()for l in range(1,m.bit_length()))
    assert forest(tuple(range(B)))==theory
    return theory

def schedule(x,m):
    pools=[([i],len(v))for i,v in enumerate(x)]
    answer=0
    for level in range(1,m.bit_length()):
        new=[]
        for j in range(len(x[0]),-1,-1):
            bins=defaultdict(list);remain=[]
            for ids,d in pools:
                if d>=j:bins[x[ids[0]][j-1]if j else 0].append((ids,d))
                else:remain.append((ids,d))
            for v in bins.values():
                if len(v)%2:remain.append(v.pop())
                for a,b in zip(v[::2],v[1::2]):
                    answer+=j
                    new.append((a[0]+b[0],j))
            pools=remain
        assert not pools
        pools=sorted(new)
    return answer
if __name__=='__main__':
    rng=random.Random(515)
    for t in range(100):
        x=[() for _ in range(8)]
        for j in range(rng.randrange(1,8)):
            x=[x[rng.randrange(8)]+(i,)for i in range(8)]
        x=[rng.choice(x)for _ in range(8)]
        for m in (2,4,8):
            assert schedule(x,m)==solve(x,m,[1]*len(x[0]))
            solve(x,m,[rng.randrange(5) for _ in x[0]])
    print('PASS: 100 random eight-reader trees x three group sizes x two cost vectors')
