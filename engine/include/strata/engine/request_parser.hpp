// engine/src/engine/request_parser.hpp
// 请求解析器 - 处理 GEN/RESUME/STOP 等命令
#pragma once

#include <string>
#include <vector>
#include <functional>

namespace strata::engine {

/// 请求类型
enum class RequestType {
    Generate,     // GEN <max_new> <id,id,...>
    Resume,       // RESUME <n>
    Stop,         // STOP
    Quit,         // QUIT
    Unknown       // 无法识别的命令
};

/// 解析后的请求
struct ParsedRequest {
    RequestType type = RequestType::Unknown;
    int max_new_tokens = 0;
    std::vector<int> prompt_tokens;
    int resume_from = 0;
    std::string error;  // 解析错误信息
};

/// 请求解析器
class RequestParser {
public:
    /// 解析一行输入
    static ParsedRequest parse(const std::string& line);
    
    /// 检查是否是停止命令
    static bool is_stop_command(const std::string& line);
    
    /// 检查是否是退出命令
    static bool is_quit_command(const std::string& line);
};

} // namespace strata::engine
