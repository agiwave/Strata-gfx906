#include "model_session.hpp"

#include "prefill/prefill.hpp"
#include "strata/core/native_head.hpp"

#include <cstdio>

namespace strata::qwen4 {

bool ModelSession::bind(const ModelSessionConfig& config, std::string& error) {
    const ModelSessionResources& r = config.resources;
    if (r.weights == nullptr || r.geometry == nullptr || r.state == nullptr || r.prefill == nullptr) {
        error = "qwen4 session: weights/geometry/state/prefill are required";
        return false;
    }
    if (r.geometry->n_embd <= 0 || r.geometry->n_layers <= 0) {
        error = "qwen4 session: invalid model geometry";
        return false;
    }
    if (r.state->max_cells <= 0) {
        error = "qwen4 session: session state is not initialized";
        return false;
    }
    const strata::core::WeightRef* output = r.weights->find("output.weight");
    if (output == nullptr || output->ne1 <= 0) {
        error = "qwen4 session: output.weight is missing or has an invalid vocabulary size";
        return false;
    }
    resources_ = r;
    n_vocab_ = output->ne1;
    if (resources_.stream != nullptr) resources_.prefill->set_compute_stream(resources_.stream);
    return true;
}

void ModelSession::unbind() noexcept {
    resources_ = ModelSessionResources{};
    n_vocab_ = 0;
}

void ModelSession::set_stream(void* stream) noexcept {
    if (!bound() || stream == nullptr || stream == resources_.stream) return;
    resources_.stream = stream;
    resources_.prefill->set_compute_stream(stream);
}

bool ModelSession::prefill(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                           std::string& error) {
    return forward(tokens_device, n_tokens, pos0, logits_device, error);
}

bool ModelSession::decode(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                          std::string& error) {
    return forward(tokens_device, n_tokens, pos0, logits_device, error);
}

bool ModelSession::forward(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                           std::string& error) {
    if (!bound()) {
        error = "qwen4 session: not bound";
        return false;
    }
    if (tokens_device == nullptr || logits_device == nullptr) {
        error = "qwen4 session: tokens and logits buffers are required";
        return false;
    }
    if (n_tokens <= 0) {
        error = "qwen4 session: token count must be positive";
        return false;
    }
    if (pos0 < 0 || pos0 + n_tokens > resources_.state->max_cells) {
        error = "qwen4 session: positions exceed session capacity";
        return false;
    }
    if (!resources_.prefill->run(tokens_device, n_tokens, pos0, error)) return false;
    return run_head(logits_device, error);
}

bool ModelSession::run_head(float* logits_device, std::string& error) {
    if (resources_.native_head != nullptr && resources_.native_head->loaded()) {
        if (!strata::core::lm_head_mix(*resources_.weights, *resources_.geometry, resources_.state->block,
                                       resources_.stream, error))
            return false;
        return resources_.native_head->run(resources_.state->block.mixed, logits_device, resources_.stream,
                                           error);
    }
    return strata::core::lm_head(*resources_.weights, *resources_.geometry, resources_.state->block,
                                 logits_device, resources_.stream, error);
}

}  // namespace strata::qwen4
