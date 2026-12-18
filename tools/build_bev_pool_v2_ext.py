#!/usr/bin/env python3
"""Build only BEVPoolv2 against the active PyTorch, without MMCV."""

from pathlib import Path
import os
import shutil

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'mmdet3d/ops/bev_pool_v2/src'

nvcc = (Path(CUDA_HOME) / 'bin/nvcc' if CUDA_HOME is not None else None)
if (nvcc is None or not nvcc.is_file()) and shutil.which('nvcc') is None:
    raise RuntimeError(
        'A complete CUDA toolkit with nvcc is required. PyTorch carrying a '
        'CUDA runtime is not sufficient. Activate a CUDA development node or '
        'install the CUDA toolkit matching torch.version.cuda.')

# torch cannot infer an architecture when compiling on a node without a
# visible GPU. The training machine recorded by this project is an A100.
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')

setup(
    name='bevdet-mmengine-bev-pool-v2',
    ext_modules=[
        CUDAExtension(
            name='projects.bevdet_mmengine.ops.bev_pool_v2_ext',
            sources=[str(SOURCE / 'bev_pool.cpp'),
                     str(SOURCE / 'bev_pool_cuda.cu')],
            extra_compile_args={
                'cxx': ['-O2'],
                'nvcc': ['-O2', '--use_fast_math'],
            })
    ],
    cmdclass={'build_ext': BuildExtension},
)
