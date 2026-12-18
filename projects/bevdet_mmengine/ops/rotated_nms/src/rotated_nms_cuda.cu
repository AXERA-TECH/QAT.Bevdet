#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstring>
#include <vector>

#include "nms_rotated_cuda.cuh"

torch::Tensor rotated_nms_cuda(const torch::Tensor& boxes,
                               const torch::Tensor& order,
                               float iou_threshold) {
  c10::cuda::CUDAGuard device_guard(boxes.device());
  const int64_t box_count = boxes.size(0);
  if (box_count == 0) {
    return order.new_empty({0});
  }

  const int column_blocks =
      static_cast<int>((box_count + kThreadsPerBlock - 1) /
                       kThreadsPerBlock);
  auto mask = torch::empty(
      {box_count * column_blocks},
      boxes.options().dtype(torch::kInt64));

  const dim3 blocks(column_blocks, column_blocks);
  const dim3 threads(kThreadsPerBlock);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      boxes.scalar_type(), "rotated_nms_cuda", [&] {
        rotated_nms_cuda_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            static_cast<int>(box_count), iou_threshold,
            boxes.data_ptr<scalar_t>(),
            reinterpret_cast<unsigned long long*>(mask.data_ptr<int64_t>()));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto mask_cpu = mask.to(torch::kCPU);
  const auto* mask_data = reinterpret_cast<const unsigned long long*>(
      mask_cpu.data_ptr<int64_t>());
  std::vector<unsigned long long> removed(column_blocks, 0);
  auto keep_cpu = torch::empty(
      {box_count}, order.options().device(torch::kCPU));
  auto* keep_data = keep_cpu.data_ptr<int64_t>();
  int64_t keep_count = 0;
  for (int64_t index = 0; index < box_count; ++index) {
    const int block = static_cast<int>(index / kThreadsPerBlock);
    const int offset = static_cast<int>(index % kThreadsPerBlock);
    if ((removed[block] & (1ULL << offset)) != 0) {
      continue;
    }
    keep_data[keep_count++] = index;
    const auto* row = mask_data + index * column_blocks;
    for (int column = block; column < column_blocks; ++column) {
      removed[column] |= row[column];
    }
  }
  auto kept_sorted_indices = keep_cpu.narrow(0, 0, keep_count).to(
      order.device(), order.scalar_type());
  return order.index_select(0, kept_sorted_indices);
}
