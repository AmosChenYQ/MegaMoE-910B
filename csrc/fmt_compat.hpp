#pragma once

// Host-side formatting indirection.
//
// The 910C toolchain provides a usable C++20 <format>. The GCC 11.4 toolchain that ships with
// CANN 9.1.0 on Ubuntu 22.04 does not, and there the header-only fmt bundled with Torch is used
// instead. Both are spelled the same way, so host code calls mega_moe::format and selects the
// implementation with -DMEGA_MOE_USE_FMT_FORMAT=1 (set together with -DFMT_HEADER_ONLY).
//
// Only host translation units (csrc/) include this. Device code never formats strings.

#if defined(MEGA_MOE_USE_FMT_FORMAT)
#include <fmt/format.h>
#else
#include <format>
#endif

namespace mega_moe {

#if defined(MEGA_MOE_USE_FMT_FORMAT)
using fmt::format;
#else
using std::format;
#endif

} // namespace mega_moe
