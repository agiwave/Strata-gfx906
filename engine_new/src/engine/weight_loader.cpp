#include "strata/artifact/strata_reader.hpp"
#include <iostream>
#include <vector>

namespace strata::engine {

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;
    size_t offset;
    size_t size;
};

class WeightLoader {
public:
    WeightLoader() : reader_(std::make_unique<strata::artifact::StrataReader>()) {}
    
    bool load_from_gguf(const std::string& path) {
        std::cout << "Loading GGUF file: " << path << std::endl;
        
        if (!reader_->open(path)) {
            std::cerr << "Failed to open GGUF file: " << path << std::endl;
            return false;
        }
        
        // 读取 tensor 信息
        const auto& tensor_infos = reader_->tensor_infos();
        for (const auto& info : tensor_infos) {
            TensorInfo ti;
            ti.name = info.name;
            ti.shape = std::vector<int64_t>(info.dims.begin(), info.dims.end());
            ti.offset = info.offset;
            ti.size = info.size;
            tensors_.push_back(ti);
        }
        
        std::cout << "Loaded " << tensors_.size() << " tensors" << std::endl;
        return true;
    }
    
    bool read_tensor(const std::string& name, void* buffer, size_t size) {
        // TODO: 使用 strata_reader 读取 tensor 数据
        // 实际需要调用 reader_->read_tensor_data()
        return true;
    }
    
    const std::vector<TensorInfo>& tensors() const {
        return tensors_;
    }

private:
    std::unique_ptr<strata::artifact::StrataReader> reader_;
    std::vector<TensorInfo> tensors_;
};

} // namespace strata::engine
