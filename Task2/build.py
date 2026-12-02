"""Compile the pybind11 extension with nvcc and the active Python ABI."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import pybind11


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="75", help="Minimum compute capability, such as 75 or 120")
    args = parser.parse_args()
    if not args.arch.isascii() or not args.arch.isdigit():
        parser.error("--arch must contain digits, for example 75 or 120")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise SystemExit("Install CUDA Toolkit and add its bin directory to PATH.")
    root = Path(__file__).resolve().parent
    name = "cifar_cuda" + sysconfig.get_config_var("EXT_SUFFIX")
    commands = [nvcc, "-std=c++17", "-O3", "--shared", "--cudart=shared",
                f"-gencode=arch=compute_{args.arch},code=sm_{args.arch}",
                f"-gencode=arch=compute_{args.arch},code=compute_{args.arch}",
                "src/cuda_ops.cu", "src/bindings.cpp", "-I" + pybind11.get_include(),
                "-I" + sysconfig.get_path("include"), "-lcublas"]
    if os.name == "nt":
        commands.extend(["-Xcompiler=/MD,/EHsc,/utf-8", "-L" + str(Path(sys.base_prefix) / "libs"),
                         f"-lpython{sys.version_info.major}{sys.version_info.minor}"])
    else:
        commands.append("-Xcompiler=-fPIC")

    # Stage nvcc input away from repository paths containing non-ASCII characters.
    with tempfile.TemporaryDirectory(prefix="cifar_cuda_") as temporary:
        staging = Path(temporary)
        shutil.copytree(root / "src", staging / "src")
        subprocess.run([*commands, "-o", name], cwd=staging, check=True)
        shutil.copy2(staging / name, root / name)
    print(f"Built {name}")


if __name__ == "__main__":
    main()
