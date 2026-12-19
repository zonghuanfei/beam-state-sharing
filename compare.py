"""Same full decoder and shared graph memory pool across all schedules. Scored by wall clock."""
import torch,time,json,argparse,statistics as st,csv,random
import hybrid as h
from ops import alloc
from ring import Ring
from pairs import Duo
from fold import Fold
from wide import Compact,work
from taps import Conv
from experiment import digest
from pathlib import Path

def main(args):
    B=args.width;n=args.calls;compact=n<=8
    assert B<=32 or compact
    h.L=32+n if compact else 96
    net,tok=h.load()
    print('Device',torch.cuda.get_device_name(),torch.__version__,B,n,args.tags)
    pre=h.Decoder(net,1);pg=pre.graphs('direct',False)
    inputs=h.promptset(tok,args.first+args.count)[args.first:]
    dec=h.Decoder(net,B,args.R,True,compact)
    pool=torch.cuda.graph_pool_handle()
    cvpool=alloc(18,4,B,6144);cvpool.zero_()
    if compact:
        d=alloc(B*14+1,kind=torch.int32)
        logs=alloc(18,n,B,16,260)
    plans={}
    for tag in args.tags:
        kind,conv,*row=tag.split('.')
        R=int(row[0])if row else args.R
        if compact:
            r=Compact(B,R,kind,dec.bank,logs,d)
        else:
            cls={'p':Duo,'f':Fold,'r':Ring}[kind[0]]
            r=cls(B,R,kind,18,dec.bank)
        if 'kv' in row:
            from suffix import Suffix
            r.suffix=Suffix(B,n,h.L)
        if conv!='old':
            r.cv=Conv(B,conv,cvpool)
        dec.clear();r.priming()
        dec.step(r,0)
        if not compact:dec.step(r,1)
        dec.clear();r.priming()
        if conv!='old':r.cv.d.zero_()
        gs=[];ys=[]
        for parity in range(1 if compact else 2):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,pool=pool,stream=torch.cuda.current_stream()):y=dec.step(r,parity)
            gs.append(g);ys.append(y)
        plans[tag]=(r,gs,ys)
        torch.cuda.synchronize()
        print('capture',tag,torch.cuda.memory_reserved()//1048576,'MiB')
    def replay(tag,check=False):
        runner,graphs,outs=plans[tag]
        dec.initialize(pre,z,runner)
        ids=[];parents=[];counts=[]
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for t in range(n):
            graphs[t%len(graphs)].replay()
            if check:
                ids.append((dec.parent.long()*h.V+dec.tok).clone())
                parents.append(dec.parent.clone())
                if compact:counts.append(work(d,runner.L,t,B,tag.startswith('tree')))
        torch.cuda.synchronize()
        ms=(time.perf_counter_ns()-start)*1.e-6
        if check:
            logits=outs[(n-1)%len(outs)]
            assert torch.isfinite(logits).all()
            return dict(ordered=digest(torch.stack(ids)),parents=torch.stack(parents).tolist(),last=digest(logits),counts=counts)
        return ms
    root=Path('results');root.mkdir(exist_ok=True)
    name=root/(args.name+'_'+str(B))
    rng=random.Random(6832+B)
    with name.with_suffix('.csv').open('w',newline='')as f,name.with_suffix('.jsonl').open('w')as a:
        w=csv.writer(f,lineterminator='\n');w.writerow('width input calls rep pos method elapsed_ms'.split())
        for i,row in enumerate(inputs,args.first):
            z=h.prefill(pre,pg,row)
            counts={}
            for tag in args.tags:
                info=replay(tag,True)
                counts[tag]=info.pop('counts')
                if tag==args.tags[0]:gold=info
                else:assert info==gold,(i,tag,[k for k in info if info[k]!=gold[k]])
            a.write(json.dumps(dict(id=i,width=B,calls=n,prompt_hash=digest(row),**gold,methods=args.tags,counts=counts))+'\n');a.flush()
            nums={k:[]for k in args.tags}
            order=list(args.tags)
            for r in range(args.reps):
                if r%2==0:rng.shuffle(order)
                else:order.reverse()
                for j,tag in enumerate(order):
                    v=replay(tag)
                    w.writerow([B,i,n,r,j,tag,v]);nums[tag].append(v/n)
                f.flush()
            print('full',i,{k:round(st.median(v),3)for k,v in nums.items()},flush=True)
            time.sleep(args.cool)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('width',type=int)
    p.add_argument('calls',type=int)
    p.add_argument('tags',type=lambda s:s.split(','))
    p.add_argument('--first',type=int,default=18)
    p.add_argument('--count',type=int,default=6)
    p.add_argument('--reps',type=int,default=4)
    p.add_argument('--R',type=int,default=2)
    p.add_argument('--cool',type=float,default=3.)
    args=p.parse_args()
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main(args)
