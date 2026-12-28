// engine/src/engine/request_parser.cpp
#include "strata/engine/request_parser.hpp"
#include <sstream>
#include <algorithm>

namespace strata::engine {

ParsedRequest RequestParser::parse(const std::string& line) {
    ParsedRequest request;
    
    // 去除首尾空格
    std::istringstream iss(line);
    std::string command;
    iss >> command;
    
    // 转换为大写进行比较
    std::transform(command.begin(), command.end(), command.begin(), ::toupper);
    
    if (command == "GEN") {
        request.type = RequestType::Generate;
        if (!(iss >> request.max_new_tokens)) {
            request.error = "GEN 命令缺少 max_new_tokens 参数";
            return request;
        }
        
        // 解析 token 列表
        std::string tokens_str;
        if (iss >> tokens_str) {
            std::stringstream ss(tokens_str);
            std::string token;
            while (std::getline(ss, token, ',')) {
                try {
                    request.prompt_tokens.push_back(std::stoi(token));
                } catch (...) {
                    request.error = "无效的 token ID: " + token;
                    return request;
                }
            }
        }
        
    } else if (command == "RESUME") {
        request.type = RequestType::Resume;
        if (!(iss >> request.resume_from)) {
            request.error = "RESUME 命令缺少位置参数";
            return request;
        }
        
    } else if (command == "STOP") {
        request.type = RequestType::Stop;
        
    } else if (command == "QUIT") {
        request.type = RequestType::Quit;
        
    } else {
        request.type = RequestType::Unknown;
        request.error = "未知命令: " + command;
    }
    
    return request;
}

bool RequestParser::is_stop_command(const std::string& line) {
    std::istringstream iss(line);
    std::string command;
    iss >> command;
    std::transform(command.begin(), command.end(), command.begin(), ::toupper);
    return command == "STOP";
}

bool RequestParser::is_quit_command(const std::string& line) {
    std::istringstream iss(line);
    std::string command;
    iss >> command;
    std::transform(command.begin(), command.end(), command.begin(), ::toupper);
    return command == "QUIT";
}

} // namespace strata::engine
