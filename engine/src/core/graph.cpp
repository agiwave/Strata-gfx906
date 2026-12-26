// src/core/graph.cpp - GraphRegistry 实现（基于 strata::rt / ACE）。
#include "strata/core/graph.hpp"

#include "strata/platform/cpu_relax.hpp"

#include <chrono>
#include <cstdio>

namespace strata::core {
namespace {

bool fail(std::string& err, const char* what, rt::Error e) {
    err = std::string(what) + ": " + rt::error_string(e);
    return false;
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        done_ = o.done_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
    }
    return *this;
}

void CapturedGraph::reset() {
    if (exec_) {
        rt::graph_exec_destroy(exec_);
        exec_ = nullptr;
    }
    if (graph_) {
        rt::graph_destroy(graph_);
        graph_ = nullptr;
    }
    if (done_) {
        rt::event_destroy(done_);
        done_ = nullptr;
    }
}

bool CapturedGraph::begin(rt::Stream stream, std::string& err) {
    if (graph_ || exec_) {
        err = "begin: this CapturedGraph is already recorded";
        return false;
    }
    const rt::Error e = rt::stream_begin_capture(stream, rt::CaptureMode::ThreadLocal);
    if (e != rt::Ok) return fail(err, "stream_begin_capture", e);
    return true;
}

bool CapturedGraph::end(rt::Stream stream, std::string& err) {
    rt::Error e = rt::stream_end_capture(stream, &graph_);
    if (e != rt::Ok) {
        graph_ = nullptr;
        return fail(err, "stream_end_capture", e);
    }
    e = rt::graph_instantiate(&exec_, graph_);
    if (e != rt::Ok) return fail(err, "graph_instantiate", e);
    e = rt::event_create(&done_, rt::EventDisableTiming);
    if (e != rt::Ok) return fail(err, "event_create", e);
    return true;
}

bool CapturedGraph::launch(rt::Stream stream, std::string& err) const {
    if (!exec_) {
        err = "launch: not recorded";
        return false;
    }
    rt::Error e = rt::graph_launch(exec_, stream);
    if (e != rt::Ok) return fail(err, "graph_launch", e);
    e = rt::event_record(done_, stream);
    if (e != rt::Ok) return fail(err, "event_record", e);
    return true;
}

bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (!done_) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const rt::Error q = rt::event_query(done_);
        if (q == rt::Ok) return true;
        if (q != rt::ErrorNotReady) return false;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        for (int i = 0; i < 64; ++i) strata_cpu_pause();
    }
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body,
                           std::string& err) {
    const Key k{(int)type, n_tokens};
    if (graphs_.count(k)) return true;

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    body();
    const rt::Error body_err = rt::last_error();
    if (body_err != rt::Ok) {
        rt::Graph junk = nullptr;
        (void)rt::stream_end_capture(stream_, &junk);
        if (junk) rt::graph_destroy(junk);
        err = std::string("the capture body failed: ") + rt::error_string(body_err);
        return false;
    }
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int)type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const CapturedGraph* g = find(type, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type),
                      n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) {
        err = "launch: timed out waiting for the graph to complete";
        return false;
    }
    return true;
}

}  // namespace strata::core
