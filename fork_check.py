from hybrid import *
from framework import VKernel
def test(B):
    torch.backends.cuda.matmul.allow_tf32=False
    block=alloc(19,B,16,128,128).zero_()
    for kind in ('vFull','vReplay'):
        o=VKernel(B,2,kind,18,block);o.priming()
        z=torch.randn((B,16,128,128),device='cuda')*.07
        block[1].copy_(z)
        y=alloc(B,16,128)
        al=alloc(16).uniform_(-4.,-1.);dt=alloc(16).zero_()
        worst=0.
        for t in range(24):
            p=torch.randint(B,(B,),dtype=torch.int32,device='cuda')
            if t in (2,9):p.zero_()
            if t==14:p=torch.arange(B,device='cuda',dtype=torch.int32).flip(0)
            x=alloc(B,6144).normal_(0.,.4)
            a=alloc(B,16).normal_();b=alloc(B,16).normal_()
            idx=torch.tensor([t+32],device='cuda')
            o.call(p,t%2,0,x,a,b,al,dt,y,idx)
            q,k,v=x.view(B,3,16,128).unbind(1)
            q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+1e-6)*(128**-.5)
            k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+1e-6)
            s=z.index_select(0,p)*torch.exp(-al.exp()*F.softplus(a+dt))[:,:,None,None]
            delta=(v-(s@k[...,None]).squeeze(-1))*b.sigmoid()[...,None]
            z=s+delta[...,None]*k[:,:,None,:]
            gold=(z@q[...,None]).squeeze(-1)
            worst=max(worst,(y-gold).abs().max().item())
            assert len(set(o.slots.tolist()))==B
            torch.testing.assert_close(y,gold,rtol=2e-4,atol=4e-6)
        print(B,kind,worst,flush=True)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for b in [32,16,8]:test(b)
