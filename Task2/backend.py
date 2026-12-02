"""Load the CUDA extension and locate CUDA DLLs on Windows."""
import os
from pathlib import Path
import shutil

if os.name == "nt":
    toolkit = os.getenv("CUDA_PATH")
    nvcc = shutil.which("nvcc")
    cuda_bin = Path(toolkit) / "bin" if toolkit else Path(nvcc).parent if nvcc else None
    if cuda_bin is not None and cuda_bin.is_dir():
        _cuda_dlls = os.add_dll_directory(str(cuda_bin))

try:
    import cifar_cuda as cuda
except ImportError as exc:
    raise ImportError("Build cifar_cuda for this Python and ensure CUDA libraries are available.") from exc
