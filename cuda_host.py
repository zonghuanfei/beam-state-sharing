"""NVRTC offline compiler and CUDA Driver launcher. Only Driver touches GPU."""
import ctypes as ct
from pathlib import Path
import platform,os,sys
def nvrtc(arch='89',filename='beam.cu',source=None):
    here=Path(__file__).resolve().parent
    if platform.system()=='Windows':
        folders=[Path(sys.prefix)/'Lib/site-packages/torch/lib',
                 Path(os.getenv('CUDA_PATH',sys.prefix))/'bin']
        paths=[p for d in folders for p in d.glob('nvrtc64*.dll')]
        if not paths:
            raise RuntimeError('NVRTC not found; install a CUDA toolkit or use a CUDA PyTorch environment.')
        handle=os.add_dll_directory(str(paths[0].parent))
        helpers=list(paths[0].parent.glob('nvrtc-builtins64*.dll'))
        if helpers:
            builtins=ct.WinDLL(str(helpers[0]))
        lib=ct.WinDLL(str(paths[0]))
    else:
        a=list(Path(sys.prefix).glob('lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*'))
        lib=ct.CDLL(str(a[0]) if a else 'libnvrtc.so')
    code=(here/filename).read_bytes() if source is None else source.encode()
    p=ct.c_void_p()
    def ok(rc):
        if rc!=0:
            raise RuntimeError(f'NVRTC error {rc}')
    ok(lib.nvrtcCreateProgram(ct.byref(p),code,b'attention.cu',0,None,None))
    try:
        options=[b'--std=c++14',('--gpu-architecture=compute_'+arch).encode()]
        opts=(ct.c_char_p*len(options))(*options)
        status=lib.nvrtcCompileProgram(p,len(options),opts)
        n=ct.c_size_t()
        ok(lib.nvrtcGetProgramLogSize(p,ct.byref(n)))
        log=ct.create_string_buffer(n.value)
        ok(lib.nvrtcGetProgramLog(p,log))
        if status:
            raise RuntimeError(log.value.decode(errors='replace'))
        ok(lib.nvrtcGetPTXSize(p,ct.byref(n)))
        data=ct.create_string_buffer(n.value)
        ok(lib.nvrtcGetPTX(p,data))
        return data.value
    finally:
        lib.nvrtcDestroyProgram(ct.byref(p))

class Driver:
    def __init__(self,ptx):
        self.api=ct.WinDLL('nvcuda.dll') if os.name=='nt' else ct.CDLL('libcuda.so.1')
        self.mod=ct.c_void_p()
        self.check(self.api.cuModuleLoadData(ct.byref(self.mod),ct.c_char_p(ptx)))
    def check(self,rc):
        if rc:
            msg=ct.c_char_p()
            self.api.cuGetErrorString(rc,ct.byref(msg))
            raise RuntimeError(f'CUDA Driver error {rc} {msg.value}')
    def prepare(self,name,tensors,n,heads,stream,threads=128):
        f=ct.c_void_p()
        self.check(self.api.cuModuleGetFunction(ct.byref(f),self.mod,name.encode()))
        ptrs=[ct.c_void_p(t.data_ptr()) for t in tensors]
        args=(ct.c_void_p*len(ptrs))(*(ct.addressof(p) for p in ptrs))
        def launch():
            _=ptrs,tensors
            self.check(self.api.cuLaunchKernel(f,n,heads,1,threads,1,1,0,ct.c_void_p(stream),args,None))
        return launch
