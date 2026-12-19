// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/json_lite.hpp"

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace spule::loader {

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonCursor {
public:
    explicit JsonCursor(std::string_view input)
        : p_(input.data()), end_(input.data() + input.size()), begin_(input.data()) {}

    void skip_ws() noexcept {
        while (p_ < end_) {
            const unsigned char c = static_cast<unsigned char>(*p_);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++p_;
            } else {
                break;
            }
        }
    }

    bool eof() const noexcept { return p_ >= end_; }
    char peek() const noexcept { return p_ < end_ ? *p_ : '\0'; }
    char get() noexcept { return p_ < end_ ? *p_++ : '\0'; }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) {
            ++p_;
            return true;
        }
        return false;
    }

    bool consume_literal(std::string_view lit) noexcept {
        if (static_cast<size_t>(end_ - p_) < lit.size()) {
            return false;
        }
        if (std::memcmp(p_, lit.data(), lit.size()) != 0) {
            return false;
        }
        p_ += lit.size();
        return true;
    }

    bool fail(std::string& err, const char* msg) const {
        const size_t pos = static_cast<size_t>(p_ - begin_);
        err = std::string("JSON parse error at byte ") + std::to_string(pos) + ": " + msg;
        return false;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (end_ - p_ < 4) {
            return false;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        skip_ws();
        if (eof() || *p_ != '"') {
            return fail(err, "expected '\"'");
        }
        ++p_;
        out.clear();
        const char* run_start = p_;
        while (p_ < end_) {
            const unsigned char c = static_cast<unsigned char>(*p_);
            if (c == '"') {
                if (p_ > run_start) {
                    out.append(run_start, static_cast<size_t>(p_ - run_start));
                }
                ++p_;
                return true;
            }
            if (c == '\\') {
                if (p_ > run_start) {
                    out.append(run_start, static_cast<size_t>(p_ - run_start));
                }
                ++p_;
                if (eof()) {
                    return fail(err, "unterminated escape");
                }
                const char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            return fail(err, "invalid \\u escape");
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                                p_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                                    return fail(err, "invalid surrogate pair");
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            } else {
                                return fail(err, "unpaired high surrogate");
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail(err, "unexpected low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return fail(err, "unknown escape sequence");
                }
                run_start = p_;
                continue;
            }
            if (c < 0x20u) {
                return fail(err, "unescaped control character in string");
            }
            ++p_;
        }
        return fail(err, "unterminated string");
    }

    bool parse_uint64(uint64_t& out, std::string& err) {
        skip_ws();
        const char* start = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            ++p_;
        }
        if (p_ == start) {
            return fail(err, "expected unsigned integer");
        }
        auto res = std::from_chars(start, p_, out);
        if (res.ec != std::errc() || res.ptr != p_) {
            return fail(err, "unsigned integer overflow");
        }
        return true;
    }

    bool parse_int64(int64_t& out, std::string& err) {
        skip_ws();
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') {
            ++p_;
        }
        const char* digits = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            ++p_;
        }
        if (p_ == digits) {
            return fail(err, "expected integer");
        }
        auto res = std::from_chars(start, p_, out);
        if (res.ec != std::errc() || res.ptr != p_) {
            return fail(err, "integer overflow");
        }
        return true;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const char* start = p_;
        bool is_float = false;
        if (p_ < end_ && *p_ == '-') {
            ++p_;
        }
        if (eof() || !std::isdigit(static_cast<unsigned char>(*p_))) {
            return fail(err, "invalid number");
        }
        if (*p_ == '0') {
            ++p_;
        } else {
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
                ++p_;
            }
        }
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (eof() || !std::isdigit(static_cast<unsigned char>(*p_))) {
                return fail(err, "invalid fractional part");
            }
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
                ++p_;
            }
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            if (eof() || !std::isdigit(static_cast<unsigned char>(*p_))) {
                return fail(err, "invalid exponent");
            }
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
                ++p_;
            }
        }

        if (!is_float) {
            int64_t val = 0;
            auto res = std::from_chars(start, p_, val);
            if (res.ec == std::errc() && res.ptr == p_) {
                out = JsonValue(val);
                return true;
            }
        }

        double d = 0.0;
        auto res = std::from_chars(start, p_, d);
        if (res.ec != std::errc() || res.ptr != p_ || !std::isfinite(d)) {
            return fail(err, "floating-point parse error");
        }
        out = JsonValue(d);
        return true;
    }

    bool parse_value(JsonValue& out, std::string& err, int depth) {
        if (depth > 128) {
            return fail(err, "maximum nesting depth exceeded");
        }
        skip_ws();
        if (eof()) {
            return fail(err, "unexpected end of input");
        }
        const char c = *p_;
        if (c == '"') {
            std::string s;
            if (!parse_string(s, err)) {
                return false;
            }
            out = JsonValue(std::move(s));
            return true;
        }
        if (c == '{') {
            ++p_;
            JsonValue::Object obj;
            skip_ws();
            if (consume('}')) {
                out = JsonValue(std::move(obj));
                return true;
            }
            for (;;) {
                std::string key;
                if (!parse_string(key, err)) {
                    return false;
                }
                if (!consume(':')) {
                    return fail(err, "expected ':'");
                }
                JsonValue val;
                if (!parse_value(val, err, depth + 1)) {
                    return false;
                }
                obj.insert_or_assign(std::move(key), std::move(val));
                if (consume('}')) {
                    out = JsonValue(std::move(obj));
                    return true;
                }
                if (!consume(',')) {
                    return fail(err, "expected ',' or '}'");
                }
            }
        }
        if (c == '[') {
            ++p_;
            JsonValue::Array arr;
            skip_ws();
            if (consume(']')) {
                out = JsonValue(std::move(arr));
                return true;
            }
            for (;;) {
                JsonValue val;
                if (!parse_value(val, err, depth + 1)) {
                    return false;
                }
                arr.push_back(std::move(val));
                if (consume(']')) {
                    out = JsonValue(std::move(arr));
                    return true;
                }
                if (!consume(',')) {
                    return fail(err, "expected ',' or ']'");
                }
            }
        }
        if (c == 't') {
            if (!consume_literal("true")) {
                return fail(err, "expected 'true'");
            }
            out = JsonValue(true);
            return true;
        }
        if (c == 'f') {
            if (!consume_literal("false")) {
                return fail(err, "expected 'false'");
            }
            out = JsonValue(false);
            return true;
        }
        if (c == 'n') {
            if (!consume_literal("null")) {
                return fail(err, "expected 'null'");
            }
            out = JsonValue();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        return fail(err, "unexpected token");
    }

    bool skip_value(std::string& err, int depth) {
        if (depth > 128) {
            return fail(err, "maximum nesting depth exceeded");
        }
        skip_ws();
        if (eof()) {
            return fail(err, "unexpected end of input");
        }
        const char c = *p_;
        if (c == '"') {
            std::string scratch;
            return parse_string(scratch, err);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) {
                return true;
            }
            std::string scratch;
            for (;;) {
                if (!parse_string(scratch, err) || !consume(':') || !skip_value(err, depth + 1)) {
                    return false;
                }
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    return fail(err, "expected ',' or '}'");
                }
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) {
                return true;
            }
            for (;;) {
                if (!skip_value(err, depth + 1)) {
                    return false;
                }
                if (consume(']')) {
                    return true;
                }
                if (!consume(',')) {
                    return fail(err, "expected ',' or ']'");
                }
            }
        }
        if (c == 't') {
            return consume_literal("true") || fail(err, "expected 'true'");
        }
        if (c == 'f') {
            return consume_literal("false") || fail(err, "expected 'false'");
        }
        if (c == 'n') {
            return consume_literal("null") || fail(err, "expected 'null'");
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            JsonValue dummy;
            return parse_number(dummy, err);
        }
        return fail(err, "unexpected token while skipping value");
    }

    bool parse_header_entry(SafetensorsHeaderEntry& entry, std::string& err) {
        if (!consume('{')) {
            return fail(err, "expected '{' for tensor descriptor");
        }
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        std::string field;

        if (consume('}')) {
            return fail(err, "empty tensor descriptor");
        }
        for (;;) {
            if (!parse_string(field, err)) {
                return false;
            }
            if (!consume(':')) {
                return fail(err, "expected ':'");
            }
            if (field == "dtype") {
                if (!parse_string(entry.dtype, err)) {
                    return false;
                }
                has_dtype = true;
            } else if (field == "shape") {
                if (!consume('[')) {
                    return fail(err, "expected '[' for shape");
                }
                entry.shape.clear();
                if (!consume(']')) {
                    for (;;) {
                        int64_t dim = 0;
                        if (!parse_int64(dim, err) || dim < 0) {
                            return fail(err, "invalid tensor dimension");
                        }
                        entry.shape.push_back(dim);
                        if (consume(']')) {
                            break;
                        }
                        if (!consume(',')) {
                            return fail(err, "expected ',' or ']' in shape");
                        }
                    }
                }
                has_shape = true;
            } else if (field == "data_offsets") {
                if (!consume('[')) {
                    return fail(err, "expected '[' for data_offsets");
                }
                if (!parse_uint64(entry.offset_begin, err) || !consume(',') ||
                    !parse_uint64(entry.offset_end, err) || !consume(']')) {
                    return fail(err, "invalid data_offsets pair");
                }
                has_offsets = true;
            } else {
                if (!skip_value(err, 1)) {
                    return false;
                }
            }
            if (consume('}')) {
                break;
            }
            if (!consume(',')) {
                return fail(err, "expected ',' or '}' in tensor descriptor");
            }
        }
        if (!has_dtype || !has_shape || !has_offsets) {
            return fail(err, "tensor descriptor missing dtype/shape/data_offsets");
        }
        return true;
    }

private:
    const char* p_;
    const char* end_;
    const char* begin_;
};

}  // namespace

bool parse_json(std::string_view input, JsonValue& out, std::string& err) {
    JsonCursor cur(input);
    if (!cur.parse_value(out, err, 0)) {
        return false;
    }
    cur.skip_ws();
    if (!cur.eof()) {
        return cur.fail(err, "trailing characters after JSON value");
    }
    return true;
}

bool parse_json_file(const std::string& path, JsonValue& out, std::string& err) {
    constexpr size_t kMaxJsonFileBytes = 256u * 1024u * 1024u;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "failed to open JSON file: " + path;
        return false;
    }
    std::string text;
    char buf[65536];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            if (text.size() + static_cast<size_t>(got) > kMaxJsonFileBytes) {
                err = "JSON file exceeds maximum size limit (256 MiB): " + path;
                return false;
            }
            text.append(buf, static_cast<size_t>(got));
        }
    }
    if (!ifs.eof()) {
        err = "failed to read JSON file: " + path;
        return false;
    }
    return parse_json(text, out, err);
}

bool parse_safetensors_header(
    std::string_view header_json,
    std::vector<SafetensorsHeaderEntry>& out,
    std::string& err) {
    out.clear();
    // Reserve roughly 1 entry per 110 bytes to avoid repeated reallocations on large shards.
    out.reserve(header_json.size() / 110 + 16);

    JsonCursor cur(header_json);
    if (!cur.consume('{')) {
        return cur.fail(err, "expected '{' at start of safetensors header");
    }
    if (cur.consume('}')) {
        return true;
    }

    std::string key;
    for (;;) {
        if (!cur.parse_string(key, err)) {
            return false;
        }
        if (!cur.consume(':')) {
            return cur.fail(err, "expected ':' after tensor name");
        }
        if (key == "__metadata__") {
            if (!cur.skip_value(err, 1)) {
                return false;
            }
        } else {
            SafetensorsHeaderEntry entry;
            entry.name = std::move(key);
            if (!cur.parse_header_entry(entry, err)) {
                return false;
            }
            out.push_back(std::move(entry));
        }
        if (cur.consume('}')) {
            cur.skip_ws();
            if (!cur.eof()) {
                return cur.fail(err, "trailing characters after safetensors header");
            }
            return true;
        }
        if (!cur.consume(',')) {
            return cur.fail(err, "expected ',' or '}' in safetensors header");
        }
    }
}

}  // namespace spule::loader
