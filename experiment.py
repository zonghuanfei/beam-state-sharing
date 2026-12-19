import gc,torch,sys,csv,time,random,json,hashlib,statistics as stat,argparse
import hybrid as h
from wide import Compact,work
from pathlib import Path
def digest(x):
    return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()
def main(opt):
    B=opt.width
    horizon=max(opt.steps)
    h.L=32+horizon
    print('Device',torch.cuda.get_device_name(),torch.__version__,B,opt.steps,opt.methods)
    net,tok=h.load()
    pre=h.Decoder(net,1);pg=pre.graphs('direct',False)
    inputs=h.promptset(tok,opt.first+opt.count)[opt.first:]
    dec=h.Decoder(net,B,opt.rows,compact=True)
    d=h.alloc(B*14+1,kind=torch.int32)
    logs=h.alloc(18,horizon,B,16,260)
    payload=sum(x.numel()*x.element_size() for x in (logs,d,dec.bank))
    plans={}
    pool=torch.cuda.graph_pool_handle()
    for kind in opt.methods:
        r=Compact(B,opt.rows,kind,dec.bank,logs,d)
        dec.clear()
        dec.step(r,0)
        dec.clear();r.priming()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,pool=pool,stream=torch.cuda.current_stream()):
            out=dec.step(r,0)
        plans[kind]=(r,g,out)
        torch.cuda.synchronize()
        print('capture',kind,torch.cuda.memory_reserved()//1048576,'MiB')
    def replay(k,n,check=False):
        if k=='repeat':k=opt.repeat
        r,g,out=plans[k]
        dec.initialize(pre,z,r)
        parents=[];ids=[];workload=[];st=[]
        torch.cuda.synchronize()
        a=time.perf_counter_ns()
        for t in range(n):
            g.replay()
            if check:
                ids.append((dec.parent.long()*h.V+dec.tok).clone())
                parents.append(dec.parent.clone())
                workload.append(work(d,r.L,t,B,k.startswith('tree')))
                if t+1 in opt.steps:
                    assert torch.isfinite(out).all()
                    st.append(digest(out))
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-a)*1.e-6
        if check:
            return dict(parents=torch.stack(parents).tolist(),ordered=digest(torch.stack(ids)),logits=st,work=workload)
        return elapsed
    root=Path(opt.folder);root.mkdir(exist_ok=True,parents=True)
    tag=root/(opt.tag+'_'+str(B))
    rng=random.Random(760+B)
    with tag.with_suffix('.csv').open('w',newline='')as f,tag.with_suffix('.jsonl').open('w')as audit:
        w=csv.writer(f,lineterminator='\n');w.writerow('width input calls rep pos method elapsed_ms'.split())
        for j,row in enumerate(inputs,opt.first):
            z=h.prefill(pre,pg,row)
            chk={}
            for k in opt.methods:
                c=replay(k,horizon,True)
                if k==opt.methods[0]:gold=c
                for field in ('parents','ordered','logits'):assert c[field]==gold[field],(k,field)
                chk[k]=c['work']
            rec=dict(width=B,prompt=j,first=opt.first,prompt_hash=digest(row),calls=opt.steps,parents=gold['parents'],ordered=gold['ordered'],logits=gold['logits'],counts=chk,bytes=payload)
            audit.write(json.dumps(rec)+'\n');audit.flush()
            for n in opt.steps:
                methods=opt.methods+(['repeat']if opt.repeat else [])
                nums={k:[]for k in methods}
                for r in range(opt.reps):
                    if r%2==0:rng.shuffle(methods)
                    else:methods.reverse()
                    for i,k in enumerate(methods):
                        t=replay(k,n)
                        w.writerow([B,j,n,r,i,k,t]);nums[k].append(t/n)
                print('result',B,j,n,{k:round(stat.median(v),3)for k,v in nums.items()},flush=True)
                f.flush()
            time.sleep(1)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('width',type=int)
    p.add_argument('--rows',type=int,default=2)
    p.add_argument('--methods',default='rank0,rank1,tree1,rank2,tree2,rank3,tree3')
    p.add_argument('--first',default=24,type=int)
    p.add_argument('--count',default=6,type=int)
    p.add_argument('--reps',default=4,type=int)
    p.add_argument('--folder',default='results')
    p.add_argument('--tag',default='short')
    p.add_argument('--steps',default='2,6')
    p.add_argument('--repeat',default='rank2')
    args=p.parse_args()
    args.steps=list(map(int,args.steps.split(',')));args.methods=args.methods.split(',')
    assert max(args.steps)<=8 and args.reps%2==0 and (not args.repeat or args.repeat in args.methods)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main(args)
