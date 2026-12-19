import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ops import *
from ring import Ring
@functools.lru_cache(None)
def build(B,R):
    assert B in (2,4,8,16,32)
    prefix=Path('survive.cu').read_text().split('extern "C" __global__ void advance_lag')[0]
    aux=Path('front.cu').read_text().split('extern "C" __global__ void unpack')[1].split('extern "C" __global__ void frontier')[0].replace('t=d[B+i]>>16','t=(d[B+i]>>16)&15')
    src=f'#define B {B}\n#define R {R}\n'+Path('beam.cu').read_text()+'\n'+prefix+'\n'+Path('pairs.cu').read_text()+'\nextern "C" __global__ void unpack'+aux+'\n'
    return Driver(nvrtc(source=src))
class Duo(Ring):
    def __init__(self,B,R,kind,nlayer=18,storage=None):
        self.driver=build(B,R);self.B=B;self.R=R;self.kind=kind
        assert nlayer==18
        self.K=int(kind[1]);self.mode=int(kind[2])
        self.states=alloc(19,B,16,128,128) if storage is None else storage[:19,:B]
        assert self.states.is_contiguous()
        self.logs=alloc(18,(2*self.K+1)*B,16,260)
        self.layer=torch.arange(18,device='cuda',dtype=torch.int32)
        self.desc=[alloc(13*B+6,kind=torch.int32)for _ in range(2)]
        self.priming()
    def step(self,p,cn,y,t,layer):
        s=[];D=self.driver;d=self.desc[1-t%2]
        if layer==0 and getattr(getattr(self,"cv",None),"policy",None) not in ("linked","sibling"):s.append(prep(D,'pair'+self.kind[1:],[p,self.desc[t%2],d],1))
        s.append(prep(D,'duo',[self.states,self.logs[layer],d,self.layer[layer],*cn,y],2048//(4*self.R),self.B))
        return s
    def logical(self,t,layer):
        y=alloc(self.B,16,128,128)
        prep(self.driver,'unpack',[self.states,self.logs[layer],self.desc[t%2],y,self.layer[layer]],512,self.B)()
        return y

def check(B,K):
    n=31;R=2
    p=torch.randint(B,(n,B),dtype=torch.int32,device='cuda')
    p[0].zero_();p[1].zero_()
    p[2:7]=torch.arange(B,device='cuda').flip(0)
    p[10]=torch.arange(B,device='cuda')//3
    p[16].zero_()
    z=rnd(B,n)
    buf=alloc(19,B,16,128,128)
    root=torch.randn(B,16,128,128,device='cuda')
    ref=Run(B,R,'direct')
    y=alloc(B,16,128);v=y.clone()
    for kind in [f'p{K}{m}'for m in range(6 if K==4 else 4)]:
        f=Duo(B,R,kind,18,buf)
        f.states[0].copy_(root);ref.reset(root)
        for t in range(n):
            for o,target in [(ref,y),(f,v)]:
                for q in o.step(p[t],[s[t]for s in z],target,t,0):q()
            assert torch.equal(y,v),(B,K,t,kind,'y',float((y-v).abs().max()))
            assert torch.equal(ref.logical(t+1),f.logical(t+1,0)),(B,K,t,kind,'S')
    print('PASS',B,K,flush=True)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for B in [32,8,16,4]:
            for k in [2,4]:check(B,k)
