"""Use recorded beam parents with controlled synthetic GDN inputs. No model projection time."""
from wide import *
import statistics as st,csv,time,random,json

def bench(B,rows,inputs,reps=8):
    L=18
    parent=torch.empty((6,B),dtype=torch.int32,device='cuda')
    base=alloc(L,1,16,128,128).normal_(0,0.1)
    logs=alloc(L,6,B,16,260)
    d=alloc(14*B+1,kind=torch.int32)
    y=alloc(6,L,B,16,128)
    zz=rnd(B,6*L)
    configs={}
    for R in rows:
        for method in ['rank0','rank1','tree1','rank2','tree2','rank3','tree3']:
            name=method+'r'+str(R)
            r=Compact(B,R,method,base,logs,d)
            calls=[]
            for j in range(6):
                for lay in range(L):
                    calls.extend(r.step(parent[j],[z[j*L+lay] for z in zz],y[j,lay],0,lay))
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                r.priming()
                for call in calls:call()
            configs[name]=g
    print(B,rows,'graphs',len(configs),torch.cuda.memory_reserved()//1048576,flush=True)
    rng=random.Random(345132)
    with open('results/micro_%d.csv'%B,'w',newline='')as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('width input calls rep pos method elapsed_ms'.split())
        for idx,rec in enumerate(inputs):
            parent.zero_()
            parent[1:].copy_(torch.tensor(rec['parents'][:5],device='cuda',dtype=torch.int32))
            for j,(name,g)in enumerate(configs.items()):
                g.replay()
                if j==0:gold=y.clone()
                else:assert torch.equal(gold,y),name
            torch.cuda.synchronize()
            vals={name:[]for name in configs}
            order=list(configs)
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            for rep in range(reps):
                if not rep%2:rng.shuffle(order)
                else:order.reverse()
                for pos,name in enumerate(order):
                    start.record();configs[name].replay();end.record();end.synchronize()
                    dt=start.elapsed_time(end)
                    vals[name].append(dt/6)
                    wr.writerow([B,rec['prompt'],6,rep,pos,name,dt])
            print(B,rec['prompt'],{k:round(st.median(v),3) for k,v in vals.items()},flush=True)
            f.flush()

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for b in map(int,sys.argv[1:]):
            rows=[2,4,8] if b==128 else [4,8]
            inputs=list(map(json.loads,open('results/short_%d.jsonl'%b)))
            assert len(inputs)==6
            bench(b,rows,inputs,6)
            import gc
            gc.collect();torch.cuda.empty_cache()
