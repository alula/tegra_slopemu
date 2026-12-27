#include "settings.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum kind { K_FLAG, K_NUMBER, K_TEXT };
static const struct entry {
    enum kind kind;
    const char *name;
    double value;           // the default
} entries[] = {
#define FLAG(name, value, text) { K_FLAG, #name, value },
#define NUMBER(name, value, text) { K_NUMBER, #name, value },
#define TEXT(name, takes, text) { K_TEXT, #name, 0 },
#include "settings.def"
};

struct setting_value setting_values[SETTING_COUNT];

__attribute__((constructor(101))) static void settings_read(void) {
    for (size_t i = 0; i < SETTING_COUNT; i++) {
        const struct entry *e = &entries[i];
        struct setting_value *v = &setting_values[i];
        char name[64];
        snprintf(name, sizeof name, "SWVM_%s", e->name);
        const char *given = getenv(name);
        if (given && !*given) given = NULL;
        switch (e->kind) {
        case K_FLAG: v->on = given ? strcmp(given, "0") != 0 : e->value != 0; break;
        case K_NUMBER: v->number = given ? strtod(given, NULL) : e->value; break;
        default: v->text = given; break;
        }
    }
}
