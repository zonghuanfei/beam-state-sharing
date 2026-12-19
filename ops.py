import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch,functools
from cuda_host import nvrtc,Driver
torch.set_num_threads(1)
torch.manual_seed(799)
def alloc(*shape,kind=torch.float32):
    return torch.empty(shape,device='cuda',dtype=kind)
def create_map(B):
    return torch.arange(3*B,dtype=torch.int32,device='cuda')%B
def prep(D,name,args,x,y=1):
    return D.prepare(name,args,x,y,torch.cuda.current_stream().cuda_stream)
@functools.lru_cache(None)
def module(B,R):
    assert B in (1,2,4,8,16,32) and R in (1,2,4,8)
    src=f"#define B {B}\n#define R {R}\n"+Path('beam.cu').read_text()
    return Driver(nvrtc(source=src))

class Run:
    def __init__(self,B,R,kind,nlayer=1,storage=None):
        self.B=B;self.kind=kind;self.R=R
        self.driver=module(B,R)
        self.isgroup=kind.startswith('g')
        extra=B//(1+int(kind[1:])) if self.isgroup else B
        self.states=alloc(nlayer,B+extra,16,128,128) if storage is None else storage[:,:B+extra]
        self.desc=[create_map(B),create_map(B)]
    def reset(self,base):
        self.states[:,:self.B].copy_(base)
        self.desc[0].copy_(create_map(self.B))
    def step(self,p,cn,y,t,layer=0):
        B=self.B;D=self.driver
        seq=[];slot=t%2
        s=self.states[layer];d=p
        if self.isgroup:
            d=self.desc[1-slot]
            if layer==0:seq.append(prep(D,'plan'+self.kind[1:],[p,self.desc[slot],d],1))
            a=b=s;name='grouped'
        else:
            a=s[slot*B:slot*B+B];b=s[(1-slot)*B:(1-slot)*B+B]
            name='direct'
            if self.kind=='copy':
                seq.append(prep(D,'reorder',[a,b,p],512,B))
                a=b;name='in_place'
        seq.append(prep(D,name,[a,b,d,*cn,y],2048//(4*self.R),B))
        return seq
    def logical(self,steps,layer=0):
        if self.isgroup:return self.states[layer].index_select(0,self.desc[steps%2][2*self.B:])
        return self.states[layer].view(2,self.B,16,128,128)[steps%2]
def rnd(B,n):
    x=torch.randn(n,B,3,16,128,device='cuda')
    q,k,v=x.unbind(2)
    q=torch.nn.functional.normalize(q,dim=-1)*128**-.5
    k=torch.nn.functional.normalize(k,dim=-1)
    gate=torch.rand(2,n,B,16,device='cuda')
    return [q.contiguous(),k.contiguous(),v.contiguous(),.5+gate[0]*.5,gate[1]]
def check(B,R):
    T=15
    parents=torch.randint(0,B,(T,B),dtype=torch.int32,device='cuda')
    parents[0].zero_();parents[1]=torch.arange(B,device='cuda').flip(0)
    parents[2]=torch.arange(B,device='cuda')//3
    parents[3]=torch.arange(B,device='cuda')//5
    base=torch.randn(B,16,128,128,device='cuda')
    zz=rnd(B,T)
    ref=base.clone();y=alloc(T,B,16,128)
    out=alloc(T,B,16,128)
    torch.backends.cuda.matmul.allow_tf32=False
    for t in range(T):
        q,k,v,a,b=(z[t]for z in zz)
        r=ref.index_select(0,parents[t])*a[:,:,None,None]
        h=(v-(r@k.unsqueeze(-1)).squeeze(-1))*b[:,:,None]
        ref=r+h.unsqueeze(-1)*k.unsqueeze(-2)
        y[t]=(ref@q.unsqueeze(-1)).squeeze(-1)
    for alg in ['direct','copy','g1','g2','g4','g32']:
        run=Run(B,R,alg)
        run.reset(base)
        for t in range(T):
            for f in run.step(parents[t],[z[t]for z in zz],out[t],t):f()
            if run.isgroup:
                idx=run.desc[1-t%2][2*B:].tolist()
                assert len(set(idx))==B and min(idx)>=0 and max(idx)<run.states.shape[1]
        s=run.logical(T)
        torch.testing.assert_close(s,ref,rtol=2e-5,atol=3e-6)
        torch.testing.assert_close(y,out,rtol=2e-5,atol=3e-6)
        if alg=='direct':s0=s.clone();o0=out.clone()
        else:
            assert torch.equal(s0,s) and torch.equal(o0,out),(B,R,alg,(s0-s).abs().max())
    print('pass',B,R,float((s0-ref).abs().max()),float((o0-y).abs().max()),flush=True)
if __name__=='__main__':
    for B in [4,8,16,32]:
        for R in [2,4,8]:check(B,R)
