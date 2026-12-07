#include "gpu.h"
#include "init.h"
#include "ggml-backend.h"

#include <cstring>
#include <vector>

// GPUs are found through ggml's device registry, so they are whichever
// backends were loaded at runtime (CUDA, Vulkan) or built in (Metal)

namespace {

// The GPUs llama.cpp places a model on, in its order: discrete GPUs once
// each (a GPU seen by both CUDA and Vulkan has one hardware id), then
// integrated GPUs of one backend only when there are no discrete GPUs.
// The index in this list is what ModelParams.MainGPU selects. RPC devices
// are left out
std::vector<ggml_backend_dev_t> gpu_devices() {
    llama_go_load_backends();
    std::vector<ggml_backend_dev_t> gpus, igpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_GPU: {
                if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "RPC") == 0) {
                    break;
                }
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                bool seen = false;
                for (ggml_backend_dev_t other : gpus) {
                    ggml_backend_dev_props other_props;
                    ggml_backend_dev_get_props(other, &other_props);
                    if (props.device_id && other_props.device_id && strcmp(props.device_id, other_props.device_id) == 0) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    gpus.push_back(dev);
                }
                break;
            }
            case GGML_BACKEND_DEVICE_TYPE_IGPU:
                if (igpus.empty() || ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpus.back())) {
                    igpus.push_back(dev);
                }
                break;
            default:
                break;
        }
    }
    return gpus.empty() ? igpus : gpus;
}

// The nth GPU device, or nullptr
ggml_backend_dev_t gpu_device(int32_t n) {
    std::vector<ggml_backend_dev_t> gpus = gpu_devices();
    return n >= 0 && static_cast<size_t>(n) < gpus.size() ? gpus[n] : nullptr;
}

// A registry's name, as the API has always reported it
const char* backend_name(ggml_backend_reg_t reg) {
    const char* name = ggml_backend_reg_name(reg);
    return strcmp(name, "MTL") == 0 ? "Metal" : name;
}

bool has_backend(const char* name) {
    llama_go_load_backends();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name(name);
    return reg != nullptr && ggml_backend_reg_dev_count(reg) > 0;
}

} // namespace

extern "C" {

int32_t llama_go_gpu_count(void) {
    return static_cast<int32_t>(gpu_devices().size());
}

bool llama_go_gpu_get_info(int32_t device_id, llama_go_gpu_info* info) {
    if (!info) {
        return false;
    }
    ggml_backend_dev_t dev = device_id < 0 ? nullptr : gpu_device(device_id);
    if (!dev) {
        return false;
    }

    memset(info, 0, sizeof(llama_go_gpu_info));
    info->device_id = device_id;
    const char* desc = ggml_backend_dev_description(dev);
    strncpy(info->device_name, desc && *desc ? desc : ggml_backend_dev_name(dev), sizeof(info->device_name) - 1);

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    info->free_memory_bytes = total_mem ? static_cast<int64_t>(free_mem) : -1;
    info->total_memory_bytes = total_mem ? static_cast<int64_t>(total_mem) : -1;
    return true;
}

// The backend of the first GPU, which llama.cpp uses by default
const char* llama_go_gpu_backend_name(void) {
    ggml_backend_dev_t dev = gpu_device(0);
    return dev ? backend_name(ggml_backend_dev_backend_reg(dev)) : "CPU";
}

bool llama_go_has_metal(void) {
    return has_backend("MTL");
}

bool llama_go_has_cuda(void) {
    return has_backend("CUDA");
}

bool llama_go_has_vulkan(void) {
    return has_backend("Vulkan");
}

} // extern "C"
