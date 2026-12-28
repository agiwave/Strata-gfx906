// engine/src/engine/runtime/llm/stdin_reader.cpp
#include "strata/engine/runtime/llm/stdin_reader.hpp"
#include <unistd.h>
#include <cstring>
#include <errno.h>

namespace strata::runtime::llm {

StdinReader::StdinReader() = default;

StdinReader::~StdinReader() {
    stop();
    if (reader_thread_.joinable()) {
        reader_thread_.detach();
    }
}

void StdinReader::start(CommandHandler handler) {
    if (started_) return;
    started_ = true;
    reader_thread_ = std::thread([this, handler] { read_loop(handler); });
}

void StdinReader::stop() {
    stop_requested_.store(true);
}

void StdinReader::read_loop(CommandHandler handler) {
    std::string buf;
    char chunk[65536];
    size_t scanned = 0;
    
    auto getline_fd = [&](std::string& out) -> bool {
        for (;;) {
            const size_t nlpos = buf.find('\n', scanned);
            if (nlpos != std::string::npos) {
                out.assign(buf, 0, nlpos);
                buf.erase(0, nlpos + 1);
                scanned = 0;
                return true;
            }
            scanned = buf.size();
            const ssize_t n = ::read(0, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                if (buf.empty()) return false;
                out.swap(buf);
                buf.clear();
                scanned = 0;
                return true;
            }
            buf.append(chunk, static_cast<size_t>(n));
        }
    };
    
    std::string l;
    while (!stop_requested_.load() && getline_fd(l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (!handler(l)) break;
    }
}

} // namespace strata::runtime::llm
