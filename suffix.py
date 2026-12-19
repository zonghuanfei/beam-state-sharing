"""Rebuild only the live suffix. No extra K/V buffers; requires padded, masked capacity."""
import torch,functools
from pathlib import Path
from ops import alloc,prep,nvrtc,Driver
@functools.lru_cache(None)
def driver(B,T,C,P):
    assert P==32 and T>0 and T<=P and C>=P+2*T-1 and B<=128
    return Driver(nvrtc(source=f'#define B {B}\n#define T {T}\n#define C {C}\n#define P {P}\n'+Path('suffix.cu').read_text()))
class Suffix:
    def __init__(self,B,T,C,P=32):
        self.driver=driver(B,T,C,P)
        self.B=B;self.P=P
        self.ids=alloc(B*T,kind=torch.int32)
    def apply(self,mem,k,v,p,idx,layer):
        assert k.is_contiguous() and v.stride()==(5120,1)
        if not layer:prep(self.driver,'ancestry',[p,self.ids,idx],1)()
        prep(self.driver,'stitch',[mem,k,v,self.ids,idx],self.P*2,self.B)()
