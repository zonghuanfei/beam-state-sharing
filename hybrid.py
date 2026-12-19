"""Local BF16 text decoder for Qwen3.5-0.8B. All 24 blocks, fixed-length
beam search. No stopping/length penalty. State, convolution history and KV paths are configurable."""
from pathlib import Path
import os,sys,json,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ops import *
import torch.nn.functional as F
from tokenizers import Tokenizer
source=Path(os.getenv('QWEN_DIR','weights'))
V=248320
L=96
def rms(x,weight=None):
    z=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
    return z if weight is None else z*weight
def load():
    folder=Path(os.getenv('TOKENIZER_DIR',str(source)))
    path=next(source.glob('*.safetensors'))
    verified=dict(pin='dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',size=1746942600)
    if path.stat().st_size!=verified['size']:raise ValueError('Expected the pinned single BF16 shard of Qwen3.5-0.8B')
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    vals={}
    with path.open('rb')as f:
        start=8+int.from_bytes(f.read(8),'little')
        header=json.loads(f.read(start-8))
        for name,info in header.items():
            if not name.startswith('model.language_model.'):continue
            a,b=info['data_offsets']
            f.seek(start+a)
            shape=info['shape']
            ty={'BF16':torch.bfloat16,'F32':torch.float32}[info['dtype']]
            buf=alloc(*shape,kind=ty)
            for j in range(0,b-a,8388608):
                raw=bytearray(f.read(min(b-a-j,8388608)))
                buf.view(torch.uint8).view(-1)[j:j+len(raw)].copy_(torch.frombuffer(raw,dtype=torch.uint8))
            vals[name.split('model.language_model.')[1]]=buf
    W=[]
    for i in range(24):
        stem=f'layers.{i}.'
        d={k[len(stem):]:v for k,v in vals.items()if k.startswith(stem)}
        def get(k):return d[k+'.weight']
        def norm(k):return 1+get(k).float()
        z=[norm('input_layernorm'),norm('post_attention_layernorm'),
           torch.cat([get('mlp.gate_proj'),get('mlp.up_proj')]),get('mlp.down_proj')]
        if i%4!=3:
            k='linear_attn.'
            z+=[torch.cat([get(k+'in_proj_'+u)for u in ['qkv','z','a','b']]),
                get(k+'conv1d')[:,0].float().T.contiguous(),-d[k+'A_log'].float().exp(),
                d[k+'dt_bias'].float(),get(k+'norm').float(),get(k+'out_proj'),d[k+'A_log'].float()]
        else:
            k='self_attn.'
            z+=[torch.cat([get(k+s+'_proj')for s in ['q','k','v']]),norm(k+'q_norm'),norm(k+'k_norm'),get(k+'o_proj')]
        W.append(z)
    assert vals['embed_tokens.weight'].shape==(V,1024)
    print('weights',verified['pin'],flush=True)
    return (vals['embed_tokens.weight'],1+vals['norm.weight'].float(),W),tok

def rope(v,c,s):
    a,b=v[...,:32],v[...,32:64]
    return torch.cat((a*c-b*s,b*c+a*s,v[...,64:]),dim=-1)

class Decoder:
    def __init__(self,net,B,R=2,rolling=False,compact=False):
        self.emb,self.norm,self.w=net
        self.B=B;self.R=R
        self.bank=alloc(18 if compact else (19 if rolling else 18),1 if compact else (B if rolling else 2*B),16,128,128)
        self.conv=alloc(18,B,3,6144)
        self.kv=alloc(6,B,2,2,L,256)
        self.steps=torch.arange(L,dtype=torch.int64,device='cuda')
        phase=self.steps[:,None]*10000000.**(-torch.arange(32,device='cuda')/32.)
        self.rope_c=phase.cos();self.rope_s=phase.sin()
        self.index=alloc(1,kind=torch.long)
        self.tok=alloc(B,kind=torch.long)
        self.parent=alloc(B,kind=torch.int32)
        self.score=alloc(B)
        self.gdn_out=alloc(B,16,128)
        self.clear()
    def clear(self):
        self.bank.zero_();self.conv.zero_();self.kv.zero_()
        self.index.zero_();self.tok.zero_();self.score.zero_();self.parent.zero_()
    def step(self,runner,parity,select=True,reference=False):
        B=self.B
        x=self.emb.index_select(0,self.tok).float()
        p=self.parent
        c=self.rope_c.index_select(0,self.index);s=self.rope_s.index_select(0,self.index)
        mask=self.steps>self.index
        layer=0
        for i,params in enumerate(self.w):
            before,after,up,down,*weights=params
            z=rms(x,before).bfloat16()
            if i%4!=3:
                wi,f,log,dt,gain,wo,alog=weights
                raw,g,ga,gb=F.linear(z,wi).float().split([6144,2048,16,16],dim=1)
                if getattr(runner,'cv',None) is not None:
                    y=runner.cv.call(p,raw,f,layer,runner,parity,self.index)
                else:
                    hist=self.conv[layer].index_select(0,p)
                    y=raw*f[3]
                    for j in range(3):y.addcmul_(hist[:,2-j],f[2-j])
                    self.conv[layer,:,:2].copy_(hist[:,1:])
                    self.conv[layer,:,2].copy_(raw)
                if getattr(runner,'external',False):
                    runner.call(p,parity,layer,F.silu(y),ga,gb,alog,dt,self.gdn_out,self.index)
                else:
                    q,k,v=F.silu(y).view(B,3,16,128).unbind(1)
                    q=(q*torch.rsqrt(q.square().sum(-1,keepdim=True)+1e-6)*128**-.5).contiguous()
                    k=(k*torch.rsqrt(k.square().sum(-1,keepdim=True)+1e-6)).contiguous()
                    v=v.contiguous()
                    a=(log*F.softplus(ga+dt)).exp().contiguous()
                    b=gb.sigmoid().contiguous()
                    if reference:
                        m=self.bank[layer,:B].index_select(0,p)*a[:,:,None,None]
                        delta=(v-(m@k[...,None]).squeeze(-1))*b[:,:,None]
                        m=m+delta[...,None]*k[:,:,None,:]
                        self.bank[layer,:B].copy_(m)
                        self.gdn_out.copy_((m@q[...,None]).squeeze(-1))
                    else:
                        for fn in runner.step(p,(q,k,v,a,b),self.gdn_out,parity,layer):fn()
                res=(rms(self.gdn_out)*gain)*F.silu(g.view(B,16,128))
                layer+=1
            else:
                wi,qn,kn,wo=weights
                qg,k,v=F.linear(z,wi).float().split((4096,512,512),dim=1)
                q,g=qg.view(B,8,512).chunk(2,dim=-1)
                q=rope(rms(q,qn),c,s)
                k=rope(rms(k.view(B,2,256),kn),c,s)
                if getattr(runner,'suffix',None) is not None:
                    mem=self.kv[i//4]
                    runner.suffix.apply(mem,k,v,p,self.index,i//4)
                else:
                    mem=self.kv[i//4];mem.copy_(mem.index_select(0,p))
                    mem[:,0].index_copy_(2,self.index,k.unsqueeze(2))
                    mem[:,1].index_copy_(2,self.index,v.view(B,2,1,256))
                scores=q.view(B,2,4,256)@mem[:,0].transpose(-1,-2)
                scores=(scores*(1/16.)).masked_fill_(mask,-torch.inf)
                res=(scores.softmax(-1)@mem[:,1]).view(B,8,256)*g.sigmoid()
            x=x+F.linear(res.flatten(1).bfloat16(),wo).float()
            a,b=F.linear(rms(x,after).bfloat16(),up).chunk(2,dim=-1)
            x=x+F.linear((F.silu(a)*b),down).float()
        logits=F.linear(rms(x,self.norm).bfloat16(),self.emb).float()
        self.index.add_(1)
        if select:
            # Ordinary fixed-width beam search. Same token selection for every variant.
            val,idx=torch.topk((logits.log_softmax(-1)+self.score[:,None]).flatten(),B)
            self.score.copy_(val);self.parent.copy_(idx//V);self.tok.copy_(idx%V)
        return logits
    def initialize(self,prefix,logits,r):
        self.index.copy_(prefix.index)
        start=int(getattr(r,"external",False))
        self.bank[start:start+18,0].copy_(prefix.bank[:,0])
        if getattr(r,'cv',None) is not None:r.cv.reset(prefix.conv)
        else:self.conv[:,0].copy_(prefix.conv[:,0])
        self.kv[:,0].copy_(prefix.kv[:,0])
        self.parent.zero_()
        s,t=torch.topk(logits[0].log_softmax(-1),self.B)
        self.score.copy_(s);self.tok.copy_(t)
        if hasattr(r,'priming'):r.priming()
        elif r.isgroup:r.desc[0].copy_(create_map(self.B))
    def graphs(self,kind,select):
        cls=Run
        if kind.startswith('r'):
            from ring import Ring
            cls=Ring
        if kind.startswith('f'):
            from fold import Fold
            cls=Fold
        if kind.startswith('p'):
            from pairs import Duo
            cls=Duo
        if kind in ('vFull','vReplay'):
            from framework import VKernel
            cls=VKernel
        run=cls(self.B,self.R,kind,18,self.bank)
        graphs=[];out=[]
        self.clear()
        for parity in (0,1):
            self.step(run,parity,select)
        self.clear()
        for parity in (0,1):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                y=self.step(run,parity,select)
            graphs.append(g);out.append(y)
        torch.cuda.synchronize()
        return run,graphs,out

def promptset(tokenizer,n):
    data=json.loads(Path(os.getenv('INPUT_DATA','natural.json')).read_text(encoding='utf8'))
    prompts=[]
    for j in range(n):
        texts=data[['wikitext','cmrc2018'][j%2]]['texts']
        ok=[t for t in texts if len(t)>160]
        z=tokenizer.encode(ok[(j//2)*37],add_special_tokens=False).ids
        assert len(z)>=32
        prompts.append(torch.tensor(z[:32],device='cuda'))
    return prompts
def prefill(pre,bundle,ids):
    r,gs,logits=bundle;pre.clear()
    for i in range(len(ids)):
        pre.tok.copy_(ids[i:i+1])
        gs[i%2].replay()
    assert len(ids)%2==0
    return logits[1]
