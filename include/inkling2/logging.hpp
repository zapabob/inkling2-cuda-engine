#pragma once

#include <chrono>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace inkling2 {

enum class LogLevel : uint8_t {
    Debug = 0,
    Info  = 1,
    Warn  = 2,
    Error = 3,
    Fatal = 4,
};

/// Thread-safe structured logger compliant with MILSPEC SOP-CPP (no raw printf/std::cout).
class Logger {
public:
    static Logger& instance();

    void set_level(LogLevel level) noexcept;
    void set_log_file(const std::string& path);

    void log(LogLevel level, std::string_view component, std::string_view message);

    template <typename... Args>
    void log_fmt(LogLevel level, std::string_view component, Args&&... args) {
        if (static_cast<uint8_t>(level) < static_cast<uint8_t>(min_level_)) {
            return;
        }
        std::ostringstream oss;
        (oss << ... << std::forward<Args>(args));
        log(level, component, oss.str());
    }

private:
    Logger() = default;
    ~Logger() = default;
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    static const char* level_tag(LogLevel level) noexcept;
    static std::string timestamp_utc();

    std::mutex mutex_;
    LogLevel min_level_ = LogLevel::Info;
    std::ofstream file_;
};

#define IK_LOG_DEBUG(comp, ...) ::inkling2::Logger::instance().log_fmt(::inkling2::LogLevel::Debug, comp, __VA_ARGS__)
#define IK_LOG_INFO(comp, ...)  ::inkling2::Logger::instance().log_fmt(::inkling2::LogLevel::Info,  comp, __VA_ARGS__)
#define IK_LOG_WARN(comp, ...)  ::inkling2::Logger::instance().log_fmt(::inkling2::LogLevel::Warn,  comp, __VA_ARGS__)
#define IK_LOG_ERROR(comp, ...) ::inkling2::Logger::instance().log_fmt(::inkling2::LogLevel::Error, comp, __VA_ARGS__)

}  // namespace inkling2
