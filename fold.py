"""Same kernel for alternative exact folding positions. The half-prefix
case is a local algorithmic control, not the StateCake runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ops import *
from ring import Ring
@functools.lru_cache(None)
def fold_driver(B,R):
    src=f'#define B {B}\n#define R {R}\n'+Path('beam.cu').read_text()+'\n'
    body=Path('survive.cu').read_text()
    src+=body[:body.index('extern "C" __global__ void advance_lag')]
    src+='\n'+Path('fold.cu').read_text()+'\n'
    code=body[body.index('extern "C" __global__ void advance_lag'):body.index('extern "C" __global__ void restore')]
    code=code.replace('advance_lag','beam_fold')
    code=code.replace('float4 *state,float *logs,const int *d,','float4 *state,float *logs,const int *d,const int*layer,')
    code=code.replace('int src=d[id];','int src=d[id]+((*layer+d[13*B+4])%19)*B;')
    code=code.replace('int dst=d[2*B+c];','int dst=d[2*B+c]+((*layer+d[13*B+3])%19)*B;')
    code=code.replace('d[9*B+2]','d[13*B+2]').replace('d[8*B+i]','d[12*B+i]').replace('d[8*B+c]','d[12*B+c]')
    a=code.index('        #pragma unroll 1')
    b=code.index('        if(d[3*B+c])')
    c=code.index('        int u=c*H+h;')
    loop=code[a:b]
    code=code[:a]+'        int boundary=d[13*B+5];\n'+loop.replace('t<depth','t<boundary')+code[b:c]+loop.replace('t=0;t<depth','t=boundary;t<depth')+code[c:]
    return Driver(nvrtc(source=src+code))
class Fold(Ring):
    def __init__(self,B,R,kind,nlayer=18,storage=None):
        self.driver=fold_driver(B,R)
        self.kind=kind;self.B=B;self.R=R
        self.states=alloc(19,B,16,128,128) if storage is None else storage[:19,:B]
        assert self.states.is_contiguous()
        self.K=int(kind[1]);self.L=int(kind[2])
        self.logs=alloc(18,(self.K+self.L+1)*B,16,260)
        self.layer=torch.arange(18,device='cuda',dtype=torch.int32)
        self.desc=[alloc(13*B+6,kind=torch.int32)for _ in range(2)]
        self.priming()
    def step(self,p,cn,y,t,layer):
        d=self.desc[1-t%2];D=self.driver;s=[]
        if layer==0:s.append(prep(D,'fold'+self.kind[1:],[p,self.desc[t%2],d],1))
        s.append(prep(D,'beam_fold',[self.states,self.logs[layer],d,self.layer[layer],*cn,y],2048//(4*self.R),self.B))
        return s
    def logical(self,steps,layer):
        y=alloc(self.B,16,128,128)
        prep(self.driver,'recover_fold',[self.states,self.logs[layer],self.desc[steps%2],y,self.layer[layer]],512,self.B)()
        return y
