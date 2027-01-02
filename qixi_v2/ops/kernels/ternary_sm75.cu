// Optional packed ternary GEMV for Turing (sm_75) using __dp4a.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

// Expand one packed byte into four signed int8 lanes packed in an int32.
__device__ __forceinline__ int expand4(uint32_t b) {
  uint32_t lanes = (b & 3u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
  return static_cast<int>(__vsub4(lanes, 0x01010101u));
}

__global__ void ternary_gemv_kernel(const int8_t* __restrict__ x, const float* __restrict__ sx,
                                    const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                    const int64_t* __restrict__ ids, float* __restrict__ y,
                                    int T, int O, int I) {
  const int gt = blockIdx.y;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= O) return;
  const int64_t bank = ids[gt / T];
  const uint8_t* wr = w + (bank * O + row) * (I / 4);
  const int* xr = reinterpret_cast<const int*>(x + static_cast<int64_t>(gt) * I);
  int acc = 0;
  for (int j = lane; j < I / 4; j += 32) acc = __dp4a(expand4(wr[j]), xr[j], acc);
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[static_cast<int64_t>(gt) * O + row] = static_cast<float>(acc) * sw[bank] / sx[gt];
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor sx, torch::Tensor w, torch::Tensor sw, torch::Tensor ids) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "cuda tensors required");
  x = x.contiguous(); sx = sx.contiguous().to(torch::kFloat32); ids = ids.contiguous().to(torch::kInt64);
  TORCH_CHECK(w.is_contiguous() && x.scalar_type() == torch::kInt8, "bad layout");
  const int G = x.size(0), T = x.size(1), I = x.size(2), O = w.size(1);
  TORCH_CHECK(I % 64 == 0 && w.size(2) == I / 4, "bad shape");
  auto y = torch::empty({G, T, O}, x.options().dtype(torch::kFloat32));
  dim3 grid((O + 3) / 4, G * T);
  ternary_gemv_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<int8_t>(), sx.data_ptr<float>(), w.data_ptr<uint8_t>(), sw.data_ptr<float>(),
      ids.data_ptr<int64_t>(), y.data_ptr<float>(), T, O, I);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv, "packed ternary GEMV"); }
