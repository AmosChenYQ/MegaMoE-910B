#pragma once

// CANN 9.1 compatibility layer for device code.
//
// The kernels are written against the CANN 9.2 interface, where MMAD unit flags and Fixpipe
// quant modes are distinct enum types and the atomic/DCCI intrinsics carry explicit names.
// CANN 9.1.0 -- the toolkit on the 910B4-1 validation image -- exposes the same hardware
// functionality through differently named intrinsics: uint8_t unit flags, a shared QuantMode_t,
// asc_set_atomic_add_int(), asc_set_atomic_none(), and a whole-UB DCCI with no single-line form.
//
// Building with -DMEGA_MOE_CANN_91=1 (passed via MEGA_MOE_JIT_FLAGS so it reaches JIT-compiled
// kernels and becomes part of the JIT cache key) maps the 9.2 spellings onto the 9.1 ones.
// Without that define every alias below is the original 9.2 spelling, so the 910C device code
// compiles to exactly what it did before.

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <mega_moe/common.hpp>

namespace mega_moe {

#if defined(MEGA_MOE_CANN_91)

// MMAD unit flags: 9.1 takes a plain uint8_t, so the 9.2 enum becomes a typed constant.
enum asc_unit_flag_mode : uint8_t { ENABLE_KEEP = 2, ENABLE_UPDATE = 3 };
using asc_quant_mode = QuantMode_t;

// L2 cache hints are not per-instruction on 9.1; only normal-vs-non-allocating GM alias
// selection is meaningful, which is the only distinction apply_l2_hint() relies on.
enum class asc_load_l2_cache_mode : uint8_t { NORMAL_FIRST_VICTIM = 0, NOTALLOC_KEEP = 4 };
enum class asc_store_l2_cache_mode : uint8_t { NORMAL_FIRST_VICTIM = 0 };

// Flush a scalar parked in UB before an MTE3 read. 9.1 offers only the whole-UB form; the
// per-line variant used on 9.2 is unavailable. The whole-UB flush is what the 910B4-1
// validation settled on after scalar-line DCCI faults, at an unmeasured extra cost.
#define mega_moe_dcci_ub(ptr) asc_dcci_entire_ub()

// DMA atomic mode: renamed in 9.1, same semantics.
#define mega_moe_set_atomic_add_int32() asc_set_atomic_add_int()
#define mega_moe_clear_dma_atomic() asc_set_atomic_none()

#else

// CANN 9.2: names come straight from the toolkit headers.
#define mega_moe_dcci_ub(ptr) dcci((ptr), cache_line_t::SINGLE_CACHE_LINE)
#define mega_moe_set_atomic_add_int32() asc_set_atomic_add_int32()
#define mega_moe_clear_dma_atomic() asc_disable_dma_atomic()

#endif

// These must be macros, not inline functions: the pointer arguments carry address-space
// qualifiers (__ubuf__ / __gm__) that would have to be erased to bind to a plain void* parameter.

} // namespace mega_moe
