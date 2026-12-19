from pathlib import Path
from ops import *
from ref.use_vf import fused_recurrent_gated_delta_rule_packed_decode as full
from ref.use_vr import fused_recurrent_gated_delta_rule_replayssm as replay
@functools.lru_cache(None)
def branch_driver(B):
    src=f'#define B {B}\n'+Path('beam.cu').read_text()+'\n'+Path('branch.cu').read_text()
    return Driver(nvrtc(source=src))
class VKernel:
    external=True
    def __init__(self,B,R,kind,nlayer,storage):
        self.driver=branch_driver(B)
        self.B=B;self.kind=kind;self.states=storage
        assert storage.shape[0]==19 and storage.shape[1]==B and storage.is_contiguous()
        self.desc=[create_map(B),create_map(B)]
        self.slots=alloc(B,kind=torch.int32)
        self.pos=alloc(B,kind=torch.int32)
        self.flush=alloc(B,kind=torch.int8)
        self.replay=kind=='vReplay'
        self.cache=alloc(18,B+1,16*8*257).zero_() if self.replay else storage
    def priming(self):self.desc[0].copy_(create_map(self.B))
    def call(self,p,t,l,qkv,ga,gb,al,dt,y,index):
        B=self.B;data=self.desc[1-t%2]
        if l==0:
            prep(self.driver,'layout',[p,self.desc[t%2],data,self.slots,self.pos,self.flush,index],1)()
            prep(self.driver,'branch',[self.states,self.cache,data,self.pos],32,18*B)()
        base=self.states.flatten(0,1)[(l+1)*B-1:(l+2)*B]
        arg=(qkv,ga,gb,al,dt,128**-.5,base)
        o=y.view(B,1,16,128)
        if self.replay:
            x=self.cache[l];u=16*8*128
            d=x[:,:u].view(B+1,16,8,128)
            k=x[:,u:2*u].view(B+1,16,8,128)
            g=x[:,2*u:].view(B+1,16,8)
            replay(*arg,d,k,g,o,self.slots,self.pos,self.flush,True)
        else:
            full(*arg,o,self.slots,True)
