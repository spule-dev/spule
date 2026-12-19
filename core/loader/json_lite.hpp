// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_JSON_LITE_HPP
#define SPULE_LOADER_JSON_LITE_HPP

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace spule::loader {

class JsonValue {
public:
    enum class Kind : uint8_t {
        Null,
        Bool,
        Int,
        Double,
        String,
        Array,
        Object,
    };

    using Array = std::vector<JsonValue>;
    using Object = std::unordered_map<std::string, JsonValue>;

    JsonValue() = default;
    explicit JsonValue(bool b) : kind_(Kind::Bool), bool_val_(b) {}
    explicit JsonValue(int64_t i) : kind_(Kind::Int), int_val_(i), double_val_(static_cast<double>(i)) {}
    explicit JsonValue(double d) : kind_(Kind::Double), double_val_(d) {}
    explicit JsonValue(std::string s) : kind_(Kind::String), str_val_(std::move(s)) {}
    explicit JsonValue(Array a) : kind_(Kind::Array), arr_val_(std::move(a)) {}
    explicit JsonValue(Object o) : kind_(Kind::Object), obj_val_(std::move(o)) {}

    Kind kind() const noexcept { return kind_; }
    bool is_null() const noexcept { return kind_ == Kind::Null; }
    bool is_bool() const noexcept { return kind_ == Kind::Bool; }
    bool is_int() const noexcept { return kind_ == Kind::Int; }
    bool is_number() const noexcept { return kind_ == Kind::Int || kind_ == Kind::Double; }
    bool is_string() const noexcept { return kind_ == Kind::String; }
    bool is_array() const noexcept { return kind_ == Kind::Array; }
    bool is_object() const noexcept { return kind_ == Kind::Object; }

    bool as_bool(bool fallback = false) const noexcept {
        return kind_ == Kind::Bool ? bool_val_ : fallback;
    }
    int64_t as_int(int64_t fallback = 0) const noexcept {
        if (kind_ == Kind::Int) {
            return int_val_;
        }
        if (kind_ == Kind::Double) {
            if (std::isfinite(double_val_) &&
                double_val_ >= -9223372036854775808.0 &&
                double_val_ < 9223372036854775808.0) {
                return static_cast<int64_t>(double_val_);
            }
            return fallback;
        }
        return fallback;
    }
    double as_double(double fallback = 0.0) const noexcept {
        return is_number() ? double_val_ : fallback;
    }
    const std::string& as_string() const noexcept { return str_val_; }
    const Array& as_array() const noexcept { return arr_val_; }
    const Object& as_object() const noexcept { return obj_val_; }

    const JsonValue* get(std::string_view key) const noexcept {
        if (kind_ != Kind::Object) {
            return nullptr;
        }
        auto it = obj_val_.find(std::string(key));
        return it == obj_val_.end() ? nullptr : &it->second;
    }

    std::string get_string(std::string_view key, std::string fallback = {}) const {
        if (const JsonValue* v = get(key); v && v->is_string()) {
            return v->str_val_;
        }
        return fallback;
    }
    int64_t get_int(std::string_view key, int64_t fallback = 0) const noexcept {
        if (const JsonValue* v = get(key); v && v->is_number()) {
            return v->as_int(fallback);
        }
        return fallback;
    }
    double get_double(std::string_view key, double fallback = 0.0) const noexcept {
        if (const JsonValue* v = get(key); v && v->is_number()) {
            return v->as_double(fallback);
        }
        return fallback;
    }
    bool get_bool(std::string_view key, bool fallback = false) const noexcept {
        if (const JsonValue* v = get(key); v && v->is_bool()) {
            return v->bool_val_;
        }
        return fallback;
    }

private:
    Kind kind_ = Kind::Null;
    bool bool_val_ = false;
    int64_t int_val_ = 0;
    double double_val_ = 0.0;
    std::string str_val_;
    Array arr_val_;
    Object obj_val_;
};

bool parse_json(std::string_view input, JsonValue& out, std::string& err);
bool parse_json_file(const std::string& path, JsonValue& out, std::string& err);

struct SafetensorsHeaderEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

// Streaming fast-path parser for safetensors JSON headers (skips __metadata__).
bool parse_safetensors_header(
    std::string_view header_json,
    std::vector<SafetensorsHeaderEntry>& out,
    std::string& err);

}  // namespace spule::loader

#endif  // SPULE_LOADER_JSON_LITE_HPP
