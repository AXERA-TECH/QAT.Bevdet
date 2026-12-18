#!/usr/bin/env python3
"""Build the standalone MMCV rotated-NMS CUDA operator."""

from pathlib import Path
import os
import shutil

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'projects/bevdet_mmengine/ops/rotated_nms/src'
nvcc = Path(CUDA_HOME) / 'bin/nvcc' if CUDA_HOME else None
if (nvcc is None or not nvcc.is_file()) and shutil.which('nvcc') is None:
    raise RuntimeError(
        'A CUDA toolkit with nvcc is required; the PyTorch CUDA runtime is '
        'not sufficient to compile rotated NMS.')

os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')

setup(
    name='bevdet-mmengine-rotated-nms',
    ext_modules=[CUDAExtension(
        name='projects.bevdet_mmengine.ops.rotated_nms_ext',
        sources=[str(SOURCE / 'rotated_nms.cpp'),
                 str(SOURCE / 'nms_rotated_cuda.cu')],
        include_dirs=[str(SOURCE)],
        define_macros=[('MMCV_WITH_CUDA', None)],
        extra_compile_args={'cxx': ['-O2'], 'nvcc': ['-O2']},
    )],
    cmdclass={'build_ext': BuildExtension},
)

