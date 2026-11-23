/*
 * QEMU SDL3 display: QMP access for the imgui windows.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#ifndef UI_SDL3_QMP_H
#define UI_SDL3_QMP_H

#include <string>
#include <utility>
#include <vector>

namespace sdl3 {

/* A parsed JSON value. Numbers keep their text so 64-bit values survive. */
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type;
    bool boolean;
    std::string text; /* String and Number */
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    Json() : type(Null), boolean(false) {}
    const Json *get(const char *key) const;
    std::string dump() const;
};

bool json_parse(const std::string &in, Json *out);
std::string json_quote(const std::string &s);

/*
 * Run QMP command @command with @arguments (a JSON object, or empty).
 * On success returns true and the "return" value in @ret; otherwise
 * false and the error description in @error.
 */
bool qmp(const std::string &command, const std::string &arguments, Json *ret,
         std::string *error = nullptr);

bool qom_get(const std::string &path, const std::string &property, Json *value,
             std::string *error = nullptr);
bool qom_set(const std::string &path, const std::string &property,
             const std::string &json_value, std::string *error = nullptr);

} // namespace sdl3

#endif
