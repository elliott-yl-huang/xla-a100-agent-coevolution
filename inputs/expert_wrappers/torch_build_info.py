"""What an extension module must be built with to load into this environment's torch.

Prints shell assignments for inputs/expert_wrappers/build_fa2_sm80.sh:
TORCH_VERSION, TORCH_INC, TORCH_LIB, PY_INC, CXX11_ABI, CXX_STD, PYBIND_ABI.
Run with the python of the environment the module is built for, isolated: python -I torch_build_info.py
"""
import os
import sysconfig

import torch

t = os.path.dirname(torch.__file__)
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
# Older torch builds state pybind11's ABI through these macros; an extension must repeat them.
# The double quotes are part of each value: they must reach the compiler.
abi = ['-DPYBIND11_%s="%s"' % (n, getattr(torch._C, "_PYBIND11_" + n)) for n in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI")
       if getattr(torch._C, "_PYBIND11_" + n, None)]
out = {
    "TORCH_VERSION": torch.__version__,
    "TORCH_INC": os.path.join(t, "include"),
    "TORCH_LIB": os.path.join(t, "lib"),
    "PY_INC": sysconfig.get_paths()["include"],
    "CXX11_ABI": str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
    # FlashAttention's setup.py: C++20 for torch 2.13 and later, whose ATen headers require it; else C++17
    "CXX_STD": "c++20" if (major, minor) >= (2, 13) else "c++17",
    "PYBIND_ABI": " ".join(abi),
}
for k, v in out.items():
    if "'" in v:
        raise SystemExit(f"{k} holds a single quote and cannot be passed to the shell: {v!r}")
    print(f"{k}='{v}'")
