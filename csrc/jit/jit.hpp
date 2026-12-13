#pragma once

#include <filesystem>
#include <memory>
#include <sstream>
#include <string>

#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <mega_moe/common.hpp>

namespace mega_moe {

using AscendJIT = deep_jit::Runtime<deep_jit::Ascend>;

inline deep_jit::LazyInit<AscendJIT> jit(nullptr);

class Runtime {
    int num_sms = 0;
    int arch = 0;
    bool dry_run = false;

public:
    int get_npu_arch() const {
        return arch == 0 ? jit->device.get_npu_arch() : arch;
    }

    void set_npu_arch(const int& new_arch) {
        arch = new_arch;
        jit->default_compiler_options.arch = get_npu_arch();
    }

    int get_num_sms() const {
        return num_sms == 0 ? jit->device.get_num_sms() : num_sms;
    }

    void set_num_sms(const int& n) {
        DJ_HOST_ASSERT(n > 0 and n <= jit->device.get_num_sms());
        num_sms = n;
    }

    void set_dry_run(const bool value) {
        dry_run = value;
    }

    bool get_dry_run() const {
        return dry_run;
    }
};

inline auto runtime = deep_jit::LazyInit<Runtime>([] {
    return std::make_shared<Runtime>();
});

inline void init_jit(const std::string& version, const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path).lexically_normal();
    const auto include_dir = library_root / "include";
    const deep_jit::Config config(library_root, "DG", version, {include_dir}, {"mega_moe/"});

    // Space-separated extra flags for the device compiler. Needed to select the CANN 9.1
    // compatibility path (-DMEGA_MOE_CANN_91=1) without changing the default 910C build.
    // The flags take part in the JIT cache key, so cached kernels are not reused across them.
    const auto extra_flags = deep_jit::get_env<std::string>("MEGA_MOE_JIT_FLAGS");

    jit = deep_jit::LazyInit<AscendJIT>([config, extra_flags] {
        auto jit_runtime = std::make_shared<AscendJIT>(config);
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
        // The core count decides the scheduler stride, the workspace layout and the launch block
        // count, so the device side must see the same value the host was built with. The host gets
        // it from MEGA_MOE_NUM_AIC (default 24); kNumAICores already reflects that choice and is
        // forwarded unconditionally, which keeps the two halves in step even at the default.
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(
            "-DMEGA_MOE_NUM_AIC=" + std::to_string(kNumAICores));
        if (not extra_flags.empty()) {
            std::istringstream stream(extra_flags);
            for (std::string flag; stream >> flag;)
                jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(std::move(flag));
        }
        if (deep_jit::get_env<bool>("DG_JIT_WITH_LINEINFO"))
            jit_runtime->default_compiler_options.debug_info = true;
        return jit_runtime;
    });
}

aclrtStream get_current_npu_stream();

} // namespace mega_moe
