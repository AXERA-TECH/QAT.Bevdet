#include <torch/extension.h>

torch::Tensor nms_rotated_cuda(
    const torch::Tensor dets,
    const torch::Tensor scores,
    const torch::Tensor order,
    const torch::Tensor dets_sorted,
    float iou_threshold,
    int multi_label);

torch::Tensor nms_rotated(
    const torch::Tensor dets,
    const torch::Tensor scores,
    const torch::Tensor order,
    const torch::Tensor dets_sorted,
    float iou_threshold,
    int multi_label) {
  TORCH_CHECK(dets.is_cuda(), "rotated NMS requires CUDA tensors");
  TORCH_CHECK(scores.is_cuda(), "scores must be a CUDA tensor");
  TORCH_CHECK(dets.dim() == 2 && dets.size(1) == 5,
              "dets must have shape [N, 5]");
  TORCH_CHECK(scores.dim() == 1 && scores.size(0) == dets.size(0),
              "scores must have shape [N]");
  return nms_rotated_cuda(
      dets, scores, order, dets_sorted, iou_threshold, multi_label);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nms_rotated", &nms_rotated, "MMCV-compatible rotated NMS (CUDA)");
}

