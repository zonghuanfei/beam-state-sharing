import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ops import *
@functools.lru_cache(None)
def rolling_driver(B,R):
    # Use the very same update and history loops, changing only state addresses.
    code=Path('survive.cu').read_text()
    def replace(a,b):
        nonlocal code
        assert code.count(a)==1
        code=code.replace(a,b)
    replace('dst=B*(1-side)+(M==0?i:par);','dst=M==0?i:par;')
    replace('o[9*B+3]=(depth==K)?1-side:side;','o[9*B+4]=side;o[9*B+3]=depth==K?(side+18)%19:side;')
    replace('float4 *state,float *logs,const int *d,','float4 *state,float *logs,const int *d,const int *layer,')
    replace('int src=d[id];','int src=d[id]+((*layer+d[9*B+4])%19)*B;')
    replace('int dst=d[2*B+c];','int dst=d[2*B+c]+((*layer+d[9*B+3])%19)*B;')
    replace('const int*d,float4*out){','const int*d,float4*out,const int*layer){')
    replace('state[d[2*B+i]*(W/4)+u]','state[(d[2*B+i]+((*layer+d[9*B+3])%19)*B)*(W/4)+u]')
    src=f'#define B {B}\n#define R {R}\n'+Path('beam.cu').read_text()+'\n'+code+'\n'+Path('ring.cu').read_text()
    return Driver(nvrtc(source=src))

class Ring:
    def __init__(self,B,R,kind,nlayer=18,storage=None):
        assert nlayer==18
        self.kind=kind;self.driver=rolling_driver(B,R)
        self.B=B;self.R=R
        self.states=alloc(19,B,16,128,128) if storage is None else storage[:19,:B]
        assert self.states.is_contiguous() and len(self.states)==19
        self.K=0 if kind=='ring' else int(kind[1])
        if self.K:self.logs=alloc(18,(self.K+1)*B,16,260)
        self.layer=torch.arange(18,device='cuda',dtype=torch.int32)
        self.desc=[alloc(9*B+5,kind=torch.int32)for _ in range(2)]
        self.priming()
    def priming(self):
        self.desc[0].zero_()
        self.desc[0][2*self.B:3*self.B].copy_(torch.arange(self.B,dtype=torch.int32,device='cuda'))
    def step(self,p,cn,y,t,layer):
        s=[];D=self.driver;B=self.B;d=self.desc[1-t%2]
        if layer==0:
            op='rotate_plan' if not self.K else f'choose{self.K}_{self.kind[2]}'
            s.append(prep(D,op,[p,self.desc[t%2],d],1))
        if not self.K:
            op='rotate_direct';args=[self.states,d,self.layer[layer],*cn,y]
        else:
            op='advance_lag';args=[self.states,self.logs[layer],d,self.layer[layer],*cn,y]
        s.append(prep(D,op,args,2048//(4*self.R),B))
        return s
    def logical(self,steps,layer):
        d=self.desc[steps%2]
        if not self.K:return self.states[(layer+int(d[9*self.B+3]))%19]
        y=alloc(self.B,16,128,128)
        prep(self.driver,'restore',[self.states,self.logs[layer],d,y,self.layer[layer]],512,self.B)()
        return y
