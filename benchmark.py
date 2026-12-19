"""Whole decoding, fixed-path integration timing and free beam factorial experiment.
Only reference beam decisions, not the state, are fed back in fixed-path mode."""
import argparse,csv,time,random,hashlib
from pathlib import Path
from hybrid import *
from counts import score as count_work
T=24
WARM=8
def select_suite(suite):
    if suite=='decode':return ['ring','f44','p40','p43']
    if suite=='kernels':return ['ring','vFull','vReplay','f44','p43']
    if suite=='factorial':return ['p40','p45','p41','p44','p42','p43']
    raise KeyError(suite)
def run(net,pre,pg,inputs,B,suite,reps,folder,first):
    random.seed(942+B)
    dec=Decoder(net,B,2,True)
    kinds=select_suite(suite)
    fixed=suite=='kernels'
    methods={}
    for kind in kinds:
        methods[kind]=dec.graphs(kind,True)
        print('captured',B,kind,torch.cuda.memory_reserved()//1048576,flush=True)
    sizes={}
    for k,(r,g,lo)in methods.items():
        pool=[r.states,*r.desc]
        if k in ('vFull','vReplay'):
            pool.extend([r.slots,r.pos,r.flush])
            if r.replay:pool.append(r.cache)
        else:
            pool.append(r.layer)
            if k!='ring':pool.append(r.logs)
        sizes[k]=sum(v.numel()*v.element_size() for v in pool)
    if suite=='factorial':assert len(set(sizes.values()))==1
    if suite=='decode':assert sizes['f44']==sizes['p40']==sizes['p43']
    print('payload',sizes,flush=True)
    parents=alloc(T,B,kind=torch.int32)
    tokens=alloc(T,B,kind=torch.long)
    scores=alloc(T,B)
    inp0=[(parents[t],tokens[t],scores[t])for t in range(T)]
    def execute(k,logits,record=False,inspect=False):
        run,graphs,out=methods[control if k=='repeat' else k]
        dec.initialize(pre,logits,run)
        snap=[];short=None
        for t,(p,tok,sc)in enumerate(inp0):
            if t==0 or (t==WARM and suite!='decode'):
                torch.cuda.synchronize()
                tic=time.perf_counter_ns()
            if t==4 and suite!='decode':
                torch.cuda.synchronize()
                short=(time.perf_counter_ns()-tic)*1e-6
            if record:
                p.copy_(dec.parent);tok.copy_(dec.tok);sc.copy_(dec.score)
            elif fixed:
                dec.parent.copy_(p);dec.tok.copy_(tok);dec.score.copy_(sc)
            graphs[t%2].replay()
            if record or inspect:
                snap.append((dec.parent.long()*V+dec.tok).clone())
        torch.cuda.synchronize()
        steady=(time.perf_counter_ns()-tic)*1e-6
        return steady,short,out[1],snap
    control='p41' if suite=='factorial' else 'f44'
    base=folder/f'{suite}_{B}'
    folder.mkdir(exist_ok=True,parents=True)
    with base.with_suffix('.csv').open('w',newline='') as f,base.with_suffix('.jsonl').open('w')as log:
        wr=csv.writer(f);wr.writerow(('B prompt rep pos method '+('whole_ms' if suite=='decode' else 'steady_ms short_ms')).split())
        for i,row in enumerate(inputs):
            label=first+i
            z=prefill(pre,pg,row)
            _,_,o,s=execute(kinds[0],z,record=True)
            gold=o.clone()
            assert torch.isfinite(gold).all()
            ids=torch.stack(s)
            r=methods[kinds[0]][0]
            states={l:r.logical(T,l).clone() for l in (0,8,17)}
            p=parents.tolist()
            assert all(0<=u<B for a in p for u in a)
            data={'B':B,'id':label,'bytes':sizes,'parents':p,
                  'token_sha256':hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
                  'logit_sha256':hashlib.sha256(gold.cpu().numpy().tobytes()).hexdigest(),'checks':{}}
            for k in kinds:
                _,_,lo,hst=execute(k,z,inspect=True)
                assert torch.isfinite(lo).all()
                v=torch.stack(hst)
                correct=(v[:,:,None]==ids[:,None,:]).any(-1)
                data['checks'][k]={'same_candidates':int(correct.sum()),
                    'total':ids.numel(),'last_logit_mae':float((gold-lo).abs().mean()),
                    'last_logit_max':float((gold-lo).abs().max()),'equal':torch.equal(lo,gold)}
                if k not in ('vFull','vReplay'):
                    assert torch.equal(lo,gold) and torch.equal(ids,v), (B,k,label)
                    for l in states:assert torch.equal(states[l],methods[k][0].logical(T,l)),(B,k,label,l)
                if k.startswith('p'):
                    counts=count_work(p,4,k)[WARM:]
                    data['checks'][k]['work']={s:sum(c[s]for c in counts)for s in ('reads','replay','writes','pairs')}
            del states
            log.write(json.dumps(data)+'\n');log.flush()
            stats={k:[]for k in kinds+['repeat']}
            for rep in range(reps):
                if rep%2==0:
                    order=kinds+['repeat'];random.shuffle(order)
                else:order=order[::-1]
                for ix,k in enumerate(order):
                    steady,short,lo,_=execute(k,z)
                    if k not in ('vFull','vReplay'):assert torch.equal(lo,gold)
                    wr.writerow([B,label,rep,ix,k,steady]+([] if suite=='decode' else [short]))
                    stats[k].append(steady/(T if suite=='decode' else T-WARM))
                f.flush()
            import statistics
            print(suite,B,label,{k:round(statistics.median(v),3)for k,v in stats.items()},flush=True)
            time.sleep(1.5)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('suite',choices=['factorial','kernels','decode'])
    a.add_argument('--widths',default='32,16,8')
    a.add_argument('--output',default='results')
    a.add_argument('--first',default=18,type=int);a.add_argument('--count',type=int,default=6)
    a.add_argument('--reps',type=int,default=4)
    args=a.parse_args()
    assert args.reps%2==0
    print('environment',torch.__version__,torch.cuda.get_device_name(),flush=True)
    net,tok=load();torch.cuda.empty_cache()
    rows=promptset(tok,args.first+args.count)[args.first:]
    pre=Decoder(net,1);pg=pre.graphs('direct',False)
    for B in map(int,args.widths.split(',')):
        run(net,pre,pg,rows,B,args.suite,args.reps,Path(args.output),args.first)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main()
