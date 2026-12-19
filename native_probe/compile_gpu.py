"""Compile only, with NVIDIA's runtime compiler. No GPU is needed."""
import ctypes as c
import hashlib
import site
from pathlib import Path

lib = next(file for directory in site.getsitepackages()
           for file in Path(directory).glob('nvidia/cuda_nvrtc/lib/libnvrtc.so.*'))
nv = c.CDLL(str(lib))
program = c.c_void_p()
src = Path('native_probe/closure.cu').read_bytes()
assert nv.nvrtcCreateProgram(c.byref(program), src, b'closure.cu', 0, None, None) == 0
options = (c.c_char_p * 1)(b'--gpu-architecture=sm_86')
status = nv.nvrtcCompileProgram(program, 1, options)
size = c.c_size_t()
nv.nvrtcGetProgramLogSize(program, c.byref(size))
log = c.create_string_buffer(size.value)
nv.nvrtcGetProgramLog(program, log)
print(log.value.decode())
assert status == 0
assert nv.nvrtcGetCUBINSize(program, c.byref(size)) == 0 and size.value > 0
image = c.create_string_buffer(size.value)
assert nv.nvrtcGetCUBIN(program, image) == 0
print('sm_86 compile only', size.value, hashlib.sha256(image.raw).hexdigest())
