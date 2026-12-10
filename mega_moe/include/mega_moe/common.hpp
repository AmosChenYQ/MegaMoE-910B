#pragma once

// Shared definitions used by both host (csrc/) and device (mega_moe/include/) code.
// Keep this header pure C++ without device-only headers so host translation units can include it.

#include <cstdint>
#include <utility>

#ifndef __CCE__
#define __aicore__
#define __gm__
#endif

namespace mega_moe {

#ifdef __CCE__
template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}
#endif

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b * b;
}

// Ascend 910C (dav-2201) per-die topology and SRAM capacities
inline constexpr uint32_t kNumAICores = 24;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;

inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 128 * 1024;
inline constexpr uint32_t UBSizeBytes = 192 * 1024;
inline constexpr uint64_t kSystemClockHz = 50'000'000ull;  // 50 MHz system counter on 910C
inline constexpr uint32_t kUBAlignBytes = 32;
inline constexpr uint32_t kDCacheLineBytes = 64;
inline constexpr uint32_t kL2SectorBytes = 128;
inline constexpr uint32_t kNumPipeEvents = 8;

inline constexpr uint32_t FRAC_MN = 16;      // NZ fractal M/N rows
inline constexpr uint32_t FRAC_BYTES = 512;  // Bytes per [16, C0] Cube fractal

template <typename T>
__aicore__ constexpr uint32_t get_frac_k() {
    return 32 / sizeof(T);
}

enum class Major : uint8_t { K, MN };

template <typename T, Major kMajor = Major::K>
struct gm_ptr {
    uintptr_t addr;
    uint64_t stride_outer;

    using ptr_t = __gm__ T*;
    using dtype_t = T;
    static constexpr Major major = kMajor;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr): addr(addr), stride_outer(stride_outer) {}

#ifdef __CCE__
    template <typename dst_dtype_t = dtype_t>
    __aicore__ __gm__ dst_dtype_t* ptr() const {
        return reinterpret_cast<__gm__ dst_dtype_t*>(addr);
    }
#endif
};

} // namespace mega_moe
