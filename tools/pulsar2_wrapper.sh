#!/usr/bin/env bash
# Enter the Axera pulsar2 x86 simulation environment and run the pulsar2 CLI.
#
# Usage:
#   python tools/eval_bevdet_mmengine_qat_axmodel.py --mode image-encoder \
#       --runtime pulsar2 --pulsar2-exe tools/pulsar2_wrapper.sh ...
#
# `pulsar2` itself only works after `source script/npu_dev` of the npu-codebase
# checkout (that script exports PATH/PYTHONPATH for the toolchain venv), and a
# sourced environment cannot be inherited by a child process, so the evaluation
# script has to call this wrapper instead of a bare `pulsar2`.
#
# Override NPU_CODEBASE when the checkout lives somewhere else; any extra
# argument is forwarded verbatim to `pulsar2`.
set -e

NPU_CODEBASE="${NPU_CODEBASE:-/home/zhangbangzhong/code/work/npu/uv/qat_new/npu-codebase}"

if [ ! -f "${NPU_CODEBASE}/script/npu_dev" ]; then
  echo "pulsar2_wrapper: ${NPU_CODEBASE}/script/npu_dev not found;" \
    "set NPU_CODEBASE to the npu-codebase checkout" >&2
  exit 2
fi

# shellcheck source=/dev/null
source "${NPU_CODEBASE}/script/npu_dev"

exec pulsar2 "$@"
