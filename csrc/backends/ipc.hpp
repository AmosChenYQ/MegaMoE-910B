#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/torch.h>
#if __has_include(<torch/version.h>)
#include <torch/version.h>
#endif

#include <deep_jit/backend/ascend/driver.hpp>
#include <mega_moe/layout/sym_buffer.hpp>

#include "../jit/jit.hpp"

// ProcessGroup device-type querying changed in Torch 2.10: hasBackendForDeviceType() was
// replaced by getDeviceTypes(). Handle both so one source tree builds against the 910C
// toolchain and against the CANN 9.1 / Torch 2.10 images used for 910B4-1 validation.
#ifndef TORCH_VERSION_MAJOR
#define MEGA_MOE_TORCH_GE_2_10 0
#elif TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 10)
#define MEGA_MOE_TORCH_GE_2_10 1
#else
#define MEGA_MOE_TORCH_GE_2_10 0
#endif

namespace mega_moe {

inline constexpr size_t kIpcKeyBytes = 128;

// Returns whether the group has a PrivateUse1 (NPU) backend registered.
inline bool group_has_npu_backend(const c10::intrusive_ptr<c10d::ProcessGroup>& group) {
#if MEGA_MOE_TORCH_GE_2_10
    return std::ranges::any_of(group->getDeviceTypes(),
                               [](const auto& d) { return d.type() == c10::DeviceType::PrivateUse1; });
#else
    return group->hasBackendForDeviceType(c10::DeviceType::PrivateUse1);
#endif
}

class IPCSymmetricBuffer {
public:
    void* buffer = nullptr;
    std::vector<uint64_t> peer_ptrs;
    int32_t device_idx = -1;

private:
    bool exported = false;
    std::array<char, kIpcKeyBytes> local_key{};
    std::vector<std::string> imported_keys;

public:
    IPCSymmetricBuffer(const c10::intrusive_ptr<c10d::ProcessGroup>& group, uint64_t num_bytes) {
        DJ_HOST_ASSERT(group != nullptr and num_bytes > 0);
        const auto rank_idx = static_cast<uint32_t>(group->getRank());
        const auto num_ranks = static_cast<uint32_t>(group->getSize());
        DJ_HOST_ASSERT(num_ranks > 0 and num_ranks <= layout::kNumMaxRanks and rank_idx < num_ranks);

        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        DJ_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

        peer_ptrs.assign(num_ranks, 0);
        peer_ptrs[rank_idx] = reinterpret_cast<uint64_t>(buffer);
        if (num_ranks == 1)
            return;

        DJ_ACL_CHECK(aclrtIpcMemGetExportKey(
            buffer, num_bytes, local_key.data(), local_key.size(),
            ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION));
        exported = true;

        const bool use_npu = group_has_npu_backend(group);
        const c10::Device comm_device = use_npu ? c10::Device(c10::DeviceType::PrivateUse1, device_idx)
                                                : c10::Device(c10::DeviceType::CPU);

        auto send_cpu = torch::zeros({static_cast<int64_t>(kIpcKeyBytes)}, torch::kInt8);
        std::memcpy(send_cpu.data_ptr(), local_key.data(), std::strlen(local_key.data()));
        auto send_buf = use_npu ? send_cpu.to(comm_device) : send_cpu;
        auto recv_buf = torch::empty({static_cast<int64_t>(num_ranks * kIpcKeyBytes)}, send_buf.options());
#if MEGA_MOE_TORCH_GE_2_10
        // all_gather_single() was removed from ProcessGroup in Torch 2.10. The buffers here are
        // same-dtype and contiguous, so the flat all-gather produces identical results.
        group->_allgather_base(recv_buf, send_buf)->wait();
#else
        group->all_gather_single(recv_buf, send_buf)->wait();
#endif
        auto recv_cpu = use_npu ? recv_buf.to(torch::kCPU).contiguous() : recv_buf.contiguous();

        const auto* raw_keys = reinterpret_cast<const char*>(recv_cpu.data_ptr<int8_t>());
        imported_keys.reserve(num_ranks - 1);
        for (uint32_t peer_rank_idx = 0; peer_rank_idx < num_ranks; ++ peer_rank_idx) {
            if (peer_rank_idx == rank_idx)
                continue;
            const std::string peer_key(raw_keys + static_cast<size_t>(peer_rank_idx) * kIpcKeyBytes);
            DJ_HOST_ASSERT(not peer_key.empty() and peer_key.size() < kIpcKeyBytes,
                           "Invalid peer IPC key length: {}", peer_key.size());
            void* peer_va = nullptr;
            DJ_ACL_CHECK(aclrtIpcMemImportByKey(
                &peer_va, peer_key.c_str(), ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS));
            DJ_HOST_ASSERT(peer_va != nullptr);
            peer_ptrs[peer_rank_idx] = reinterpret_cast<uint64_t>(peer_va);
            imported_keys.push_back(peer_key);
        }

        c10d::BarrierOptions barrier_opts;
        barrier_opts.device = comm_device;
        if (use_npu)
            barrier_opts.device_ids = {device_idx};
        group->barrier(barrier_opts)->wait();
        if (use_npu)
            DJ_ACL_CHECK(aclrtSynchronizeStream(get_current_npu_stream()));
    }

    ~IPCSymmetricBuffer() {
        int32_t cur_device = -1;
        if (buffer == nullptr or aclrtGetDevice(&cur_device) != ACL_SUCCESS)
            return;
        const c10::DeviceGuard guard(c10::Device(c10::DeviceType::PrivateUse1, device_idx));
        aclrtSynchronizeDevice();
        for (const auto& key : imported_keys)
            aclrtIpcMemClose(key.c_str());
        if (exported)
            aclrtIpcMemClose(local_key.data());
        aclrtFree(buffer);
    }

    IPCSymmetricBuffer(const IPCSymmetricBuffer&) = delete;
    IPCSymmetricBuffer& operator=(const IPCSymmetricBuffer&) = delete;
};

} // namespace mega_moe
