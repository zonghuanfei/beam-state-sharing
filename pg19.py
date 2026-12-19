"""Single-request PG-19 comparison with a 512-token prefix and a width of 16.
The recurrent policy changes, while the frontend, arithmetic and cache stay fixed."""
import argparse,hashlib,json,urllib.request,gc
from pathlib import Path
import torch,hybrid,benchmark
FILES={
 '10146':'f8dd4334fd8d422cd2f9153ffbff9b097611569592d7ca09fc6fe7881336d331',
 '10321':'fedcb2723c2ad091f76d45eb98efd810977e7b906f6fd8cbd815734d1e90c456',
 '10356':'af4b57d358448588adbc6da962cad655bf586ae746dba21f62e956d36d97c88e',
 '10762':'fcc71b161311d4854a078f8cdda6e4381542536167145f6dfdda84bcad256d5f',
 '12204':'e1c79655be744bc89fd291f84b77ddb1819d117f2bba142373f94d5ab309d0d0',
 '15562':'90eae481a404688312d407918b07e649643ce6c934a16ad31040614221673ca1'}
def prompts(tok,cache):
    cache.mkdir(exist_ok=True,parents=True)
    out=[]
    for i,sha in FILES.items():
        path=cache/(i+'.txt')
        if path.exists():buf=path.read_bytes()
        else:
            with urllib.request.urlopen('https://storage.googleapis.com/deepmind-gutenberg/test/'+i+'.txt',timeout=90) as r:buf=r.read()
        assert hashlib.sha256(buf).hexdigest()==sha
        if not path.exists():path.write_bytes(buf)
        ids=tok.encode(buf.decode('utf8')[:10000],add_special_tokens=False).ids[:512]
        assert len(ids)==512
        out.append(torch.tensor(ids,device='cuda',dtype=torch.long))
    return out
def probe(net,pre,z,kind,base):
    dec=hybrid.Decoder(net,16,2,True)
    r,graphs,lo=dec.graphs(kind,True)
    def cycle():
        dec.initialize(pre,z,r)
        for j in range(24):graphs[j%2].replay()
        torch.cuda.synchronize()
    cycle()
    torch.cuda.reset_peak_memory_stats()
    cycle()
    peak=torch.cuda.max_memory_allocated()
    digest=hashlib.sha256(lo[1].cpu().numpy().tobytes()).hexdigest()
    return dict(method=kind,peak_bytes=peak,model_bytes=base,above_bytes=peak-base,logit_sha256=digest)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--output',type=Path,default=Path('rerun/pg19'))
    a.add_argument('--cache',type=Path,default=Path('pg19-inputs'))
    a.add_argument('--memory',action='store_true')
    args=a.parse_args();folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    hybrid.L=536
    net,tok=hybrid.load()
    torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
    base=torch.cuda.memory_allocated()
    ids=prompts(tok,args.cache)
    print('PG-19',torch.__version__,torch.cuda.get_device_name(),base,list(FILES),flush=True)
    pre=hybrid.Decoder(net,1);pg=pre.graphs('direct',False)
    if args.memory:
        z=hybrid.prefill(pre,pg,ids[0])
        torch.cuda.synchronize()
        mem=[]
        for k in benchmark.select_suite('decode'):
            gc.collect();torch.cuda.empty_cache()
            before=torch.cuda.memory_allocated()
            rec=probe(net,pre,z,k,base)
            rec['pre_decode_bytes']=before
            mem.append(rec);print(rec,flush=True)
        assert len({x['pre_decode_bytes']for x in mem})==1
        assert len({x['logit_sha256']for x in mem})==1
        (folder/'memory.json').write_text(json.dumps(mem,indent=2)+'\n')
    else:
        benchmark.run(net,pre,pg,ids,16,'decode',4,folder,0)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main()
