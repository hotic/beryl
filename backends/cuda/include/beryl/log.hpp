#pragma once

#include <cstdarg>
#include <cstdio>
#include <string>

namespace beryl::log {

enum class Level { info, warning, error };

namespace detail {

inline void write_all(const std::string& s) {
    std::fwrite(s.data(), 1, s.size(), stderr);
    std::fflush(stderr);
}

inline std::string format(const char* fmt, std::va_list ap) {
    std::va_list again;
    va_copy(again, ap);
    char stack_buf[512];
    const int n = std::vsnprintf(stack_buf, sizeof stack_buf, fmt, ap);
    std::string out;
    if (n < 0) {
        out = fmt;
    } else if ((size_t) n < sizeof stack_buf) {
        out.assign(stack_buf, (size_t) n);
    } else {
        out.resize((size_t) n + 1);
        std::vsnprintf(&out[0], out.size(), fmt, again);
        out.resize((size_t) n);
    }
    va_end(again);
    return out;
}

inline void emit_v(Level level, const char* tag, const char* fmt, std::va_list ap) {
    std::string out = tag;
    out += (level == Level::warning) ? ": warning: " : (level == Level::error ? ": error: " : ": ");
    out += format(fmt, ap);
    out += '\n';
    write_all(out);
}

}  // namespace detail

#if defined(__GNUC__) || defined(__clang__)
#define BERYL_PRINTF_FORMAT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define BERYL_PRINTF_FORMAT(fmt_idx, arg_idx)
#endif

inline void info(const char* tag, const char* fmt, ...) BERYL_PRINTF_FORMAT(2, 3);
inline void warn(const char* tag, const char* fmt, ...) BERYL_PRINTF_FORMAT(2, 3);
inline void error(const char* tag, const char* fmt, ...) BERYL_PRINTF_FORMAT(2, 3);

inline void info(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    detail::emit_v(Level::info, tag, fmt, ap);
    va_end(ap);
}

inline void warn(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    detail::emit_v(Level::warning, tag, fmt, ap);
    va_end(ap);
}

inline void error(const char* tag, const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    detail::emit_v(Level::error, tag, fmt, ap);
    va_end(ap);
}

}  // namespace beryl::log
