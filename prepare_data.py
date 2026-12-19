"""Rebuild the input pool from two immutable public dataset revisions.
Weights and source text are not part of this repository."""
import hashlib, json, urllib.request
from pathlib import Path
DATA=[
('wikitext','Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet','5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91','text'),
('cmrc2018','hfl/cmrc2018/resolve/137f2c45a24275fb68f6961c4d357f46288886aa/data/validation-00000-of-00001.parquet','c3d3116e5845b8d3c44a863c1e2f973817c9f10a52e503b079ac49d4366f78b2','context')]
def main():
    import pyarrow.parquet as pq
    import pyarrow as pa
    out={}
    for label,sub,sha,col in DATA:
        url='https://huggingface.co/datasets/'+sub
        with urllib.request.urlopen(url,timeout=90)as response:raw=response.read()
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Unexpected dataset revision')
        t=pq.read_table(pa.BufferReader(raw),columns=[col])
        rows=list(dict.fromkeys(x.strip() for x in t[col].to_pylist() if x and len(x.strip())>40))
        out[label]={'texts':rows}
        print(label,len(rows))
    Path('natural.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
