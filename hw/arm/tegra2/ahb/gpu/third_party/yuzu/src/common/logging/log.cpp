// SPDX-License-Identifier: GPL-2.0-or-later

// Replaces yuzu's logging backend and common/assert.cpp for the vendored shader recompiler.

#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/assert.h"
#include "common/logging/log.h"

namespace Common::Log {
namespace {

const char* LevelName(Level log_level) {
    switch (log_level) {
    case Level::Trace:
        return "Trace";
    case Level::Debug:
        return "Debug";
    case Level::Info:
        return "Info";
    case Level::Warning:
        return "Warning";
    case Level::Error:
        return "Error";
    case Level::Critical:
        return "Critical";
    }
    return "Unknown";
}

const char* ClassName(Class log_class) {
    switch (log_class) {
    case Class::Debug:
        return "Debug";
    case Class::Shader:
        return "Shader";
    case Class::Shader_GLSL:
        return "Shader.GLSL";
    }
    return "Unknown";
}

void DefaultLogCallback(Class log_class, Level log_level, const char* filename,
                        unsigned int line_num, const char* function, const char* message) {
    const std::string line{std::format("[{}] <{}> {}:{}:{}: {}\n", ClassName(log_class),
                                       LevelName(log_level), filename, line_num, function,
                                       message)};
    std::fputs(line.c_str(), stderr);
}

LogCallback log_callback{DefaultLogCallback};

} // Anonymous namespace

void SetLogCallback(LogCallback callback) {
    log_callback = callback ? callback : DefaultLogCallback;
}

void FmtLogMessageImpl(Class log_class, Level log_level, const char* filename,
                       unsigned int line_num, const char* function, std::string_view format,
                       std::format_args args) {
    std::string message;
    try {
        message = std::vformat(format, args);
    } catch (const std::format_error& e) {
        message = std::string{format} + " (format error: " + e.what() + ")";
    }
    log_callback(log_class, log_level, filename, line_num, function, message.c_str());
}

} // namespace Common::Log

// Like yuzu with debug asserts disabled, a failed ASSERT is only logged and execution continues.
void assert_fail_impl() {}

void unreachable_impl() {
    std::abort();
}
