#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#define HIP_OK(x)                                                                     \
    do {                                                                              \
        hipError_t _e = (x);                                                          \
        if (_e != hipSuccess)                                                         \
            throw std::runtime_error(std::string("HIP 调用失败: ") + hipGetErrorString(_e) + \
                                     " (" __FILE__ ":" + std::to_string(__LINE__) + ")"); \
    } while (0)

inline size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// 设备缓冲区
struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;

    void alloc(size_t b);
    void free();

    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(p);
    }
};

// 一次性的线性 arena：模型所有 scratch 一次 hipMalloc 出来，避免碎片与反复分配
class Arena {
public:
    ~Arena() { release(); }
    void reserve(size_t bytes);
    void* push(size_t bytes, size_t align = 512);
    void release();
    void* data() const { return base_; }
    size_t used() const { return used_; }
    size_t capacity() const { return cap_; }
    void reset() { used_ = 0; }

private:
    void* base_ = nullptr;
    size_t cap_ = 0;
    size_t used_ = 0;
};

void gpuInit(int deviceIndex);
void gpuPrintInfo(int deviceIndex);
void gpuSync();
