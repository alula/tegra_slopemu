// The settings (settings.def), read once from the environment before main: SWVM_<NAME>.
#ifndef SWVM_SETTINGS_H
#define SWVM_SETTINGS_H
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FLAG(name, value, text) SET_##name,
#define NUMBER(name, value, text) SET_##name,
#define TEXT(name, takes, text) SET_##name,
enum setting {
#include "settings.def"
    SETTING_COUNT
};
#undef FLAG
#undef NUMBER
#undef TEXT

struct setting_value {
    bool on;            // FLAG
    double number;      // NUMBER
    const char *text;   // TEXT: NULL if not given, or empty
};
extern struct setting_value setting_values[SETTING_COUNT];

static inline bool setting_on(enum setting s) { return setting_values[s].on; }
static inline double setting_number(enum setting s) { return setting_values[s].number; }
static inline int setting_level(enum setting s) { return (int)setting_values[s].number; }
static inline const char *setting_text(enum setting s) { return setting_values[s].text; }

#ifdef __cplusplus
}
#endif
#endif
