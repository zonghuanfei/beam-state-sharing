"""Fetch three pinned Apache-2.0 files from the vLLM project for a standalone
kernel experiment. Adapt only import plumbing, never kernel bodies."""
from pathlib import Path
import hashlib,json,base64,urllib.request
base=Path(__file__).resolve().parent/'ref'
sources={
 'vf':('6c9c2347c0cd6324c91263752904303897a44a74','vllm/third_party/flash_linear_attention/ops/fused_recurrent.py'),
 'vr':('f866072042e7bbc7ba369cdd7fbf06e9c0776194','vllm/third_party/flash_linear_attention/ops/fused_recurrent_replayssm.py'),
 'cfg':('db4a5769d90b5b7a3159dbef1052fe41f94d0667','vllm/model_executor/layers/mamba/ops/replayssm_config.py')}
shim="""# Local standalone import adapter for an NVIDIA CUDA device.
import triton
import triton.language as tl
import torch
class Device:
    def is_rocm(self):return False
    def is_cuda(self):return True
    def is_device_capability(self,v,device_id=None):
        a,b=torch.cuda.get_device_capability(device_id)
        return 10*a+b==v
    def is_device_capability_family(self,v,device_id=None):
        return torch.cuda.get_device_capability(device_id)[0]==v//10
current_platform=Device()
exp=tl.exp
log=tl.log
"""
def main():
    base.mkdir(exist_ok=True)
    (base/'common.py').write_text(shim,encoding='utf8')
    for name,(sha,path)in sources.items():
        raw=base/(name+'.py')
        if not raw.exists():
            url='https://api.github.com/repos/vllm-project/vllm/git/blobs/'+sha
            with urllib.request.urlopen(url,timeout=40) as resp:buf=base64.b64decode(json.load(resp)['content'])
        else:buf=raw.read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha1(b'blob %d\0'%len(buf)+buf).hexdigest()!=sha:raise ValueError('wrong revision for '+path)
        raw.write_bytes(buf)
        s=buf.decode().replace('from vllm.platforms import current_platform','from .common import current_platform')
        s=s.replace('from vllm.triton_utils import tl, triton','from .common import tl, triton').replace('from vllm.triton_utils import triton','from .common import triton')
        s=s.replace('from .op import exp, log','from .common import exp, log').replace('from .fused_recurrent import','from .use_vf import').replace('from vllm.model_executor.layers.mamba.ops.replayssm_config import','from .use_cfg import')
        s='# Local modification: standalone CUDA imports only.\n'+s
        (base/('use_'+name+'.py')).write_text(s,encoding='utf8')
        print(name,sha)
if __name__=='__main__':main()
