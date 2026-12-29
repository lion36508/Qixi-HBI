// Optional packed ternary GEMV on CPU. AVX2 path when available, scalar otherwise.
#include <torch/extension.h>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static int32_t dot_row(const uint8_t* w, const int8_t* x, int64_t I, int32_t xsum) {
#if defined(__AVX2__)
  // Weights are kept as unsigned codes {0,1,2} for maddubs; sum(x) is removed at the end.
  const __m256i three = _mm256_set1_epi8(3);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256i sum = _mm256_setzero_si256();
  // Each iteration handles 64 inputs = 16 packed bytes, two groups of 32.
  for (int64_t j = 0; j < I; j += 32) {
    int64_t word;
    std::memcpy(&word, w + j / 4, 8);
    __m128i bytes = _mm_cvtsi64_si128(word);                       // 8 bytes
    __m128i s0 = _mm_and_si128(bytes, _mm_set1_epi8(3));
    __m128i s1 = _mm_and_si128(_mm_srli_epi16(bytes, 2), _mm_set1_epi8(3));
    __m128i s2 = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(3));
    __m128i s3 = _mm_and_si128(_mm_srli_epi16(bytes, 6), _mm_set1_epi8(3));
    __m256i a = _mm256_castsi128_si256(_mm_unpacklo_epi8(s0, s1));  // 0,1, 0,1, ...
    __m256i b = _mm256_castsi128_si256(_mm_unpacklo_epi8(s2, s3));  // 2,3, 2,3, ...
    __m256i lo = _mm256_unpacklo_epi16(a, b);                       // inputs 0..15
    __m256i hi = _mm256_unpackhi_epi16(a, b);                       // inputs 16..31
    __m256i codes = _mm256_and_si256(_mm256_permute2x128_si256(lo, hi, 0x20), three);
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(codes, xv), ones16));
  }
  __m128i r = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
  r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
  r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
  return _mm_cvtsi128_si32(r) - xsum;
#else
  (void)xsum;
  int32_t acc = 0;
  for (int64_t j = 0; j < I / 4; ++j) {
    const uint8_t b = w[j];
    for (int t = 0; t < 4; ++t) acc += (static_cast<int32_t>((b >> (2 * t)) & 3) - 1) * x[4 * j + t];
  }
  return acc;
#endif
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor sx, torch::Tensor w, torch::Tensor sw, torch::Tensor ids) {
  x = x.contiguous();
  sx = sx.contiguous().to(torch::kFloat32);
  ids = ids.contiguous().to(torch::kInt64);
  TORCH_CHECK(w.is_contiguous() && x.scalar_type() == torch::kInt8 && w.scalar_type() == torch::kUInt8, "bad layout");
  const int64_t G = x.size(0), T = x.size(1), I = x.size(2), O = w.size(1);
  TORCH_CHECK(I % 64 == 0 && w.size(2) == I / 4, "bad shape");
  auto y = torch::empty({G, T, O}, torch::kFloat32);
  const int8_t* xp = x.data_ptr<int8_t>();
  const uint8_t* wp = w.data_ptr<uint8_t>();
  const float* sxp = sx.data_ptr<float>();
  const float* swp = sw.data_ptr<float>();
  const int64_t* ip = ids.data_ptr<int64_t>();
  float* yp = y.data_ptr<float>();
  at::parallel_for(0, G * O, 256, [&](int64_t begin, int64_t end) {
    for (int64_t q = begin; q < end; ++q) {
      const int64_t g = q / O, o = q % O, bank = ip[g];
      const uint8_t* wr = wp + (bank * O + o) * (I / 4);
      for (int64_t t = 0; t < T; ++t) {
        const int64_t gt = g * T + t;
        int32_t xsum = 0;
        for (int64_t i = 0; i < I; ++i) xsum += xp[gt * I + i];
        yp[gt * O + o] = static_cast<float>(dot_row(wr, xp + gt * I, I, xsum)) * swp[bank] / sxp[gt];
      }
    }
  });
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv, "packed ternary GEMV (cpu)"); }
