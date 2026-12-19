import torch,functools
from ops import alloc,prep,Driver,nvrtc
from pathlib import Path
@functools.lru_cache(None)
def build(B):
    return Driver(nvrtc(source=f'#define B {B}\n'+Path('conv.cu').read_text()+Path('rolling.cu').read_text()+Path('shift.cu').read_text()))
class Conv:
    def __init__(self,B,policy,buf=None):
        self.B=B;self.policy=policy
        self.buf=alloc(18,4,B,6144)if buf is None else buf
        if policy=='copy':
            self.buf=self.buf.flatten()[:19*B*3*6144].view(19,B,3,6144)
            self.ids=torch.arange(18,device='cuda',dtype=torch.int32)
        self.temp=alloc(B,6144)
        self.driver=build(B)
        self.d=alloc(14*B+1,kind=torch.int32).zero_()
    def reset(self,conv):
        if self.policy=='copy':self.buf[:18,0].copy_(conv[:,0])
        else:self.buf[:,:3,0].copy_(conv[:,0])
        self.d.zero_()
    def call(self,p,raw,w,layer,r,parity=0,index=None):
        assert raw.stride()==(8224,1)and w.is_contiguous()and w.shape==(4,6144)
        if self.policy=='copy':
            prep(self.driver,'shifted',[p,raw,w,self.buf,self.temp,index,self.ids[layer]],12,self.B)()
            return self.temp
        if self.policy in ('linked','sibling'):
            assert self.B<=32 and r.kind.startswith('p')
            desc=r.desc[1-parity]
            if not layer:prep(r.driver,'pair'+r.kind[1:],[p,r.desc[parity],desc],1)()
            prep(self.driver,self.policy,[desc,raw,w,self.buf[layer],self.temp,index],12,self.B)()
            return self.temp
        independent=self.policy=='detach'
        if not layer:
            if independent:self.driver.prepare('taps',[p,self.d],1,1,torch.cuda.current_stream().cuda_stream,self.B)()
            else:r.driver.prepare(r.kind,[p,r.d],1,1,torch.cuda.current_stream().cuda_stream,self.B)()
        D=r.L if self.policy=='reuse'else 0
        key='detach' if independent else ('reuse'+str(D) if D else 'indexed')
        prep(self.driver,key,[self.d if independent else r.d,raw,w,self.buf[layer],self.temp],12,self.B>>D)()
        return self.temp

def check(B):
    from wide import Compact
    z=torch.randn(24,B,8224,device='cuda')
    p=torch.randint(B,(24,B),dtype=torch.int32,device='cuda')
    p[0].zero_();p[2].zero_();p[4]=torch.arange(B,device='cuda').flip(0)
    w=torch.randn(4,6144,device='cuda')
    base=torch.randn((1,1,3,6144),device='cuda')
    for mode in ['detach','indexed','reuse']:
        for k in (['rank0']if mode=='detach' else ['rank1','tree2','tree3']):
            d=alloc(14*B+1,kind=torch.int32)
            r=Compact(B,2,k,None,None,d)
            r.cv=Conv(B,mode,alloc(1,4,B,6144))
            r.cv.reset(base)
            x=base[0].expand(B,-1,-1).clone()
            for t in range(24 if mode=='detach'else 8):
                old=x.index_select(0,p[t])
                raw=z[t,:,:6144];ans=raw*w[3]
                for j in range(3):ans.addcmul_(old[:,2-j],w[2-j])
                x[:,:2].copy_(old[:,1:]);x[:,2].copy_(raw)
                obs=r.cv.call(p[t],raw,w,0,r)
                assert torch.equal(obs,ans),(B,mode,k,t,(obs-ans).abs().max().item())
    print('PASS history',B)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for B in [32,128,256]:check(B)
