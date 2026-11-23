/*
 * QEMU SDL3 display: QMP access for the imgui windows.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#include "sdl3-qmp.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>

#include "sdl3-gui.h"

namespace sdl3 {

namespace {

struct Parser {
    const std::string &s;
    size_t pos;

    explicit Parser(const std::string &in) : s(in), pos(0) {}

    void skip()
    {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' ||
                                  s[pos] == '\t')) {
            pos++;
        }
    }

    bool literal(const char *word)
    {
        size_t n = std::string(word).size();
        if (s.compare(pos, n, word) != 0) {
            return false;
        }
        pos += n;
        return true;
    }

    static void utf8(std::string *out, unsigned cp)
    {
        if (cp < 0x80) {
            *out += (char)cp;
        } else if (cp < 0x800) {
            *out += (char)(0xc0 | cp >> 6);
            *out += (char)(0x80 | (cp & 0x3f));
        } else {
            *out += (char)(0xe0 | cp >> 12);
            *out += (char)(0x80 | ((cp >> 6) & 0x3f));
            *out += (char)(0x80 | (cp & 0x3f));
        }
    }

    bool string(std::string *out)
    {
        if (s[pos] != '"') {
            return false;
        }
        pos++;
        while (pos < s.size() && s[pos] != '"') {
            char c = s[pos++];
            if (c != '\\') {
                *out += c;
                continue;
            }
            if (pos >= s.size()) {
                return false;
            }
            c = s[pos++];
            switch (c) {
            case 'n': *out += '\n'; break;
            case 't': *out += '\t'; break;
            case 'r': *out += '\r'; break;
            case 'b': *out += '\b'; break;
            case 'f': *out += '\f'; break;
            case 'u':
                if (pos + 4 > s.size()) {
                    return false;
                }
                utf8(out, std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16));
                pos += 4;
                break;
            default: *out += c; break;
            }
        }
        if (pos >= s.size()) {
            return false;
        }
        pos++;
        return true;
    }

    bool value(Json *out)
    {
        skip();
        if (pos >= s.size()) {
            return false;
        }
        char c = s[pos];
        if (c == '{') {
            out->type = Json::Object;
            pos++;
            skip();
            if (s[pos] == '}') {
                pos++;
                return true;
            }
            for (;;) {
                std::string key;
                Json member;
                skip();
                if (!string(&key)) {
                    return false;
                }
                skip();
                if (s[pos++] != ':' || !value(&member)) {
                    return false;
                }
                out->members.emplace_back(key, member);
                skip();
                if (s[pos] == ',') {
                    pos++;
                } else if (s[pos] == '}') {
                    pos++;
                    return true;
                } else {
                    return false;
                }
            }
        }
        if (c == '[') {
            out->type = Json::Array;
            pos++;
            skip();
            if (s[pos] == ']') {
                pos++;
                return true;
            }
            for (;;) {
                Json item;
                if (!value(&item)) {
                    return false;
                }
                out->items.push_back(item);
                skip();
                if (s[pos] == ',') {
                    pos++;
                } else if (s[pos] == ']') {
                    pos++;
                    return true;
                } else {
                    return false;
                }
            }
        }
        if (c == '"') {
            out->type = Json::String;
            return string(&out->text);
        }
        if (literal("true") || literal("false")) {
            out->type = Json::Bool;
            out->boolean = c == 't';
            return true;
        }
        if (literal("null")) {
            out->type = Json::Null;
            return true;
        }
        size_t start = pos;
        while (pos < s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos] == '-' ||
                                  s[pos] == '+' || s[pos] == '.' || s[pos] == 'e' ||
                                  s[pos] == 'E')) {
            pos++;
        }
        if (pos == start) {
            return false;
        }
        out->type = Json::Number;
        out->text = s.substr(start, pos - start);
        return true;
    }
};

} // namespace

const Json *Json::get(const char *key) const
{
    for (const auto &m : members) {
        if (m.first == key) {
            return &m.second;
        }
    }
    return nullptr;
}

std::string Json::dump() const
{
    std::string out;

    switch (type) {
    case Null:
        return "null";
    case Bool:
        return boolean ? "true" : "false";
    case Number:
        return text;
    case String:
        return json_quote(text);
    case Array:
        out = "[";
        for (size_t i = 0; i < items.size(); i++) {
            out += (i ? ", " : "") + items[i].dump();
        }
        return out + "]";
    case Object:
        out = "{";
        for (size_t i = 0; i < members.size(); i++) {
            out += (i ? ", " : "") + json_quote(members[i].first) + ": " +
                   members[i].second.dump();
        }
        return out + "}";
    }
    return out;
}

bool json_parse(const std::string &in, Json *out)
{
    Parser p(in);
    return p.value(out);
}

std::string json_quote(const std::string &s)
{
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if ((unsigned char)c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

bool qmp(const std::string &command, const std::string &arguments, Json *ret,
         std::string *error)
{
    std::string req = "{\"execute\": " + json_quote(command);
    if (!arguments.empty()) {
        req += ", \"arguments\": " + arguments;
    }
    req += "}";

    char *raw = sdl3_qmp(req.c_str());
    Json rsp;
    bool parsed = json_parse(raw, &rsp);
    sdl3_qmp_free(raw);

    const Json *r = parsed ? rsp.get("return") : nullptr;
    if (r) {
        if (ret) {
            *ret = *r;
        }
        return true;
    }
    if (error) {
        const Json *e = parsed ? rsp.get("error") : nullptr;
        const Json *desc = e ? e->get("desc") : nullptr;
        *error = desc ? desc->text : "invalid QMP response";
    }
    return false;
}

bool qom_get(const std::string &path, const std::string &property, Json *value,
             std::string *error)
{
    return qmp("qom-get", "{\"path\": " + json_quote(path) + ", \"property\": " +
               json_quote(property) + "}", value, error);
}

bool qom_set(const std::string &path, const std::string &property,
             const std::string &json_value, std::string *error)
{
    return qmp("qom-set", "{\"path\": " + json_quote(path) + ", \"property\": " +
               json_quote(property) + ", \"value\": " + json_value + "}", nullptr, error);
}

} // namespace sdl3
