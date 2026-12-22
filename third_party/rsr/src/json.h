// 极简 JSON 解析器（header-only）：只用于解析 safetensors header 与 ffprobe 输出。
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mnjson {

struct Value {
    enum Type { Null, Bool, Number, Str, Array, Object } type = Null;

    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    const Value* get(std::string_view key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }

    const Value& at(std::string_view key) const {
        const Value* v = get(key);
        if (!v) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
        return *v;
    }

    bool isNull() const { return type == Null; }

    double asNum() const {
        if (type == Number) return num;
        if (type == Str) return std::atof(str.c_str());
        if (type == Bool) return b ? 1.0 : 0.0;
        throw std::runtime_error("json: not a number");
    }

    long long asInt() const { return (long long)std::llround(asNum()); }

    std::string asStr() const {
        if (type == Str) return str;
        if (type == Number) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", num);
            return buf;
        }
        return {};
    }
};

class Parser {
public:
    static Value parse(std::string_view s) {
        Parser p(s);
        p.skipWs();
        Value v = p.parseValue();
        return v;
    }

private:
    explicit Parser(std::string_view s) : s_(s) {}

    std::string_view s_;
    size_t i_ = 0;

    void skipWs() {
        while (i_ < s_.size()) {
            char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { ++i_; continue; }
            break;
        }
    }

    char peek() {
        skipWs();
        if (i_ >= s_.size()) throw std::runtime_error("json: unexpected end");
        return s_[i_];
    }

    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("json: expected '") + c + "'");
        ++i_;
    }

    bool consumeLiteral(std::string_view lit) {
        skipWs();
        if (s_.size() - i_ < lit.size()) return false;
        if (s_.compare(i_, lit.size(), lit) != 0) return false;
        i_ += lit.size();
        return true;
    }

    Value parseValue() {
        char c = peek();
        switch (c) {
            case '{': return parseObject();
            case '[': return parseArray();
            case '"': {
                Value v; v.type = Value::Str; v.str = parseString(); return v;
            }
            case 't': { if (!consumeLiteral("true")) throw std::runtime_error("json: bad literal"); Value v; v.type = Value::Bool; v.b = true; return v; }
            case 'f': { if (!consumeLiteral("false")) throw std::runtime_error("json: bad literal"); Value v; v.type = Value::Bool; v.b = false; return v; }
            case 'n': { if (!consumeLiteral("null")) throw std::runtime_error("json: bad literal"); return Value{}; }
            default: return parseNumber();
        }
    }

    Value parseObject() {
        Value v; v.type = Value::Object;
        expect('{');
        if (peek() == '}') { ++i_; return v; }
        for (;;) {
            std::string key = parseString();
            expect(':');
            v.obj.emplace_back(std::move(key), parseValue());
            char c = peek();
            if (c == ',') { ++i_; continue; }
            if (c == '}') { ++i_; break; }
            throw std::runtime_error("json: bad object");
        }
        return v;
    }

    Value parseArray() {
        Value v; v.type = Value::Array;
        expect('[');
        if (peek() == ']') { ++i_; return v; }
        for (;;) {
            v.arr.push_back(parseValue());
            char c = peek();
            if (c == ',') { ++i_; continue; }
            if (c == ']') { ++i_; break; }
            throw std::runtime_error("json: bad array");
        }
        return v;
    }

    std::string parseString() {
        expect('"');
        std::string out;
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (i_ >= s_.size()) break;
            char e = s_[i_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i_ + 4 > s_.size()) throw std::runtime_error("json: bad \\u");
                    unsigned cp = (unsigned)std::strtoul(std::string(s_.substr(i_, 4)).c_str(), nullptr, 16);
                    i_ += 4;
                    // 只处理 BMP（safetensors 的键名都是 ASCII）
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: throw std::runtime_error("json: bad escape");
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    Value parseNumber() {
        skipWs();
        size_t start = i_;
        if (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+')) ++i_;
        while (i_ < s_.size()) {
            char c = s_[i_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') { ++i_; continue; }
            break;
        }
        if (start == i_) throw std::runtime_error("json: bad number");
        Value v; v.type = Value::Number;
        v.num = std::atof(std::string(s_.substr(start, i_ - start)).c_str());
        return v;
    }
};

inline Value parse(std::string_view s) { return Parser::parse(s); }

}  // namespace mnjson
