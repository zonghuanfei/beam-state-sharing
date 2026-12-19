"""Finite-horizon GDN replay. One shared base, T log entries per reader."""
from ops import *
from collections import Counter
from pathlib import Path
import sys
@functools.lru_cache(None)
def build(B,R):
    assert B in [32,64,128,256,512] and R in [1,2,4,8]
    s=Path('beam.cu').read_text()
    src=f'#define B {B}\n#define R {R}\n'+s[s.index('#define H 16'):s.index('typedef unsigned long long')]+s[s.index('__device__ __forceinline__ float dot4'):s.index('// Each warp')]+Path('block.cu').read_text()
    return Driver(nvrtc(source=src))
class Compact:
    def __init__(self,B,R,kind,storage,logs,d):
        self.driver=build(B,R);self.B=B;self.R=R
        self.states=storage;self.logs=logs;self.d=d;self.kind=kind;self.L=int(kind[-1])
        self.priming()
    def priming(self):self.d.zero_()
    def step(self,p,cn,y,t,layer):
        ops=[]
        if not layer and getattr(getattr(self,"cv",None),"policy",None) not in ("indexed","reuse"):ops.append(self.driver.prepare(self.kind,[p,self.d],1,1,torch.cuda.current_stream().cuda_stream,self.B))
        ops.append(prep(self.driver,'group'+str(self.L),[self.states[layer],self.logs[layer],self.d,*cn,y],2048//(4*self.R),self.B>>self.L))
        return ops

def work(d,L,t,B,opt):
    a=d.cpu().tolist()
    seen=[]
    hist=[a[i*B:(i+1)*B]for i in range(t)]
    def descend(i,level):
        if not level:
            seen.append(i);return [i],0
        v=a[(9+level-1)*B+i];j=v&65535;cut=v>>16
        assert j<B and 0<=cut<=t
        u,s=descend(i,level-1);w,m=descend(j,level-1)
        same=sum(len({h[p]for p in u+w})==1 for h in hist)
        assert same==cut,(i,j,same,cut)
        return u+w,s+m+cut
    saved=sum(descend(a[13*B+g],L)[1]for g in range(B>>L))
    assert sorted(seen)==list(range(B))
    bound=sum(n//(1<<l)for h in hist for n in Counter(h).values()for l in range(1,L+1))
    assert saved<=bound
    if opt:assert saved==bound,(saved,bound)
    return (B>>L,t*B-saved)

def trial(B,R):
    n=7
    st=alloc(1,1,16,128,128).normal_(0,0.1)
    logs=alloc(1,n,B,16,260)
    d=alloc(B*14+1,kind=torch.int32)
    p=torch.randint(B,(n,B),device='cuda',dtype=torch.int32)
    p[0].zero_();p[2].zero_();p[3]=torch.arange(B,device='cuda').flip(0)
    p[4]=torch.arange(B,device='cuda')//3
    p[5]=torch.arange(B,device='cuda')%13
    z=rnd(B,n)
    y=alloc(B,16,128)
    gold=[]
    if B<=256:
        root=alloc(B,16,128,128);root[0].copy_(st[0,0])
        import ops
        from cuda_host import Driver,nvrtc
        body=Path('beam.cu').read_text()
        src=f'#define B {B}\n#define R {R}\n'+body[body.index('#define H 16'):body.index('typedef unsigned long long')]+body[body.index('__device__ __forceinline__ float dot4'):body.index('extern "C" __global__ void reorder')]
        direct=Driver(nvrtc(source=src.replace(':(1u<<i)',':1u')))
        for t in range(n):
            x=root.index_select(0,p[t])
            prep(direct,'in_place',[x,root,p[t],*[v[t]for v in z],y],2048//(4*R),B)()
            gold.append(y.clone())
        del root,x
    for k in ['rank0','rank1','tree1','rank2','tree2','rank3','tree3']:
        a=Compact(B,R,k,st,logs,d)
        for t in range(n):
            for f in a.step(p[t],[v[t]for v in z],y,0,0):f()
            work(d,int(k[-1]),t,B,k.startswith('tree'))
            if len(gold)==t:gold.append(y.clone())
            assert torch.equal(gold[t],y),(B,R,k,t,(gold[t]-y).abs().max().item())
    print('ok',B,R,flush=True)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for b in map(int,sys.argv[1:]):trial(b,2)
