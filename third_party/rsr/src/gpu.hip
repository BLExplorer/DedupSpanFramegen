#include "gpu.h"

#include <cstdio>
#include <cstdlib>

void DevBuf::alloc(size_t b) {
    free();
    if (b == 0) return;
    HIP_OK(hipMalloc(&p, b));
    bytes = b;
}

void DevBuf::free() {
    if (p) {
        hipFree(p);
        p = nullptr;
        bytes = 0;
    }
}

void Arena::reserve(size_t bytes) {
    release();
    HIP_OK(hipMalloc(&base_, bytes));
    cap_ = bytes;
    used_ = 0;
}

void* Arena::push(size_t bytes, size_t align) {
    size_t off = alignUp(used_, align);
    if (off + bytes > cap_) {
        throw std::runtime_error("Arena 空间不足: 需要 " + std::to_string(off + bytes) + " 字节, 只有 " +
                                 std::to_string(cap_));
    }
    used_ = off + bytes;
    return reinterpret_cast<uint8_t*>(base_) + off;
}

void Arena::release() {
    if (base_) {
        hipFree(base_);
        base_ = nullptr;
    }
    cap_ = used_ = 0;
}

void gpuInit(int deviceIndex) {
    int count = 0;
    HIP_OK(hipGetDeviceCount(&count));
    if (count == 0) throw std::runtime_error("没有找到 HIP 设备（请确认已安装 AMD 驱动 + HIP SDK）");
    if (deviceIndex < 0 || deviceIndex >= count) {
        throw std::runtime_error("GPU 序号越界: " + std::to_string(deviceIndex) + " / 共 " + std::to_string(count));
    }
    HIP_OK(hipSetDevice(deviceIndex));
}

void gpuPrintInfo(int deviceIndex) {
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, deviceIndex));

    size_t freeB = 0, totalB = 0;
    hipMemGetInfo(&freeB, &totalB);

    std::printf("GPU  : %s\n", prop.name);
    std::printf("架构 : %s\n", prop.gcnArchName);
    std::printf("CU   : %d, 时钟 %.0f MHz\n", prop.multiProcessorCount, prop.clockRate / 1000.0);
    std::printf("显存 : %.1f GiB 可用 / %.1f GiB\n", freeB / 1073741824.0, totalB / 1073741824.0);
    std::printf("HIP  : %d.%d\n", HIP_VERSION_MAJOR, HIP_VERSION_MINOR);
}

void gpuSync() { HIP_OK(hipDeviceSynchronize()); }
