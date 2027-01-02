#include "app.h"

typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} JType;

typedef struct JVal {
    JType type;
    int bool_v;
    double num_v;
    char *str_v;
    struct JVal **items;
    char **keys;
    size_t len;
    size_t cap;
} JVal;

static JVal *j_new(JType t) {
    JVal *v = (JVal *)calloc(1, sizeof(JVal));
    if (v) {
        v->type = t;
    }
    return v;
}

static void j_free(JVal *v) {
    if (!v) {
        return;
    }
    if (v->type == J_STR) {
        free(v->str_v);
    } else if (v->type == J_ARR) {
        for (size_t i = 0; i < v->len; i++) {
            j_free(v->items[i]);
        }
        free(v->items);
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->len; i++) {
            free(v->keys[i]);
            j_free(v->items[i]);
        }
        free(v->keys);
        free(v->items);
    }
    free(v);
}

static void j_arr_push(JVal *arr, JVal *item) {
    if (arr->len == arr->cap) {
        size_t ncap = arr->cap ? arr->cap * 2 : 4;
        arr->items = (JVal **)realloc(arr->items, ncap * sizeof(JVal *));
        arr->cap = ncap;
    }
    arr->items[arr->len++] = item;
}

static void j_obj_set(JVal *obj, char *key, JVal *val) {
    if (obj->len == obj->cap) {
        size_t ncap = obj->cap ? obj->cap * 2 : 4;
        obj->keys = (char **)realloc(obj->keys, ncap * sizeof(char *));
        obj->items = (JVal **)realloc(obj->items, ncap * sizeof(JVal *));
        obj->cap = ncap;
    }
    obj->keys[obj->len] = key;
    obj->items[obj->len] = val;
    obj->len++;
}

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
        p++;
    }
    return p;
}

static char *parse_str_raw(const char **pp) {
    const char *p = *pp;
    if (*p != '"') {
        return NULL;
    }
    p++;
    size_t cap = 32;
    size_t len = 0;
    char *out = (char *)malloc(cap);
    while (*p && *p != '"') {
        char ch = *p++;
        if (ch == '\\' && *p) {
            char e = *p++;
            switch (e) {
                case 'n': ch = '\n'; break;
                case 't': ch = '\t'; break;
                case 'r': ch = '\r'; break;
                case '\\': ch = '\\'; break;
                case '"': ch = '"'; break;
                default: ch = e; break;
            }
        }
        if (len + 2 > cap) {
            cap *= 2;
            out = (char *)realloc(out, cap);
        }
        out[len++] = ch;
    }
    out[len] = '\0';
    if (*p == '"') {
        p++;
    }
    *pp = p;
    return out;
}

static JVal *j_parse(const char **pp) {
    const char *p = skip_ws(*pp);
    JVal *v = NULL;
    if (*p == '{') {
        p++;
        v = j_new(J_OBJ);
        p = skip_ws(p);
        if (*p == '}') {
            *pp = p + 1;
            return v;
        }
        while (*p) {
            p = skip_ws(p);
            char *k = parse_str_raw(&p);
            if (!k) {
                break;
            }
            p = skip_ws(p);
            if (*p == ':') {
                p++;
            }
            JVal *child = j_parse(&p);
            j_obj_set(v, k, child);
            p = skip_ws(p);
            if (*p == ',') {
                p++;
                continue;
            }
            if (*p == '}') {
                p++;
                break;
            }
        }
    } else if (*p == '[') {
        p++;
        v = j_new(J_ARR);
        p = skip_ws(p);
        if (*p == ']') {
            *pp = p + 1;
            return v;
        }
        while (*p) {
            JVal *child = j_parse(&p);
            j_arr_push(v, child);
            p = skip_ws(p);
            if (*p == ',') {
                p++;
                continue;
            }
            if (*p == ']') {
                p++;
                break;
            }
        }
    } else if (*p == '"') {
        v = j_new(J_STR);
        v->str_v = parse_str_raw(&p);
    } else if (strncmp(p, "true", 4) == 0) {
        v = j_new(J_BOOL);
        v->bool_v = 1;
        p += 4;
    } else if (strncmp(p, "false", 5) == 0) {
        v = j_new(J_BOOL);
        v->bool_v = 0;
        p += 5;
    } else if (strncmp(p, "null", 4) == 0) {
        v = j_new(J_NULL);
        p += 4;
    } else {
        char *endp = NULL;
        v = j_new(J_NUM);
        v->num_v = strtod(p, &endp);
        p = (endp && endp != p) ? endp : p + 1;
    }
    *pp = p;
    return v;
}

static JVal *j_clone(const JVal *src) {
    if (!src) {
        return NULL;
    }
    JVal *dst = j_new(src->type);
    if (src->type == J_BOOL) {
        dst->bool_v = src->bool_v;
    } else if (src->type == J_NUM) {
        dst->num_v = src->num_v;
    } else if (src->type == J_STR) {
        dst->str_v = strdup(src->str_v ? src->str_v : "");
    } else if (src->type == J_ARR) {
        for (size_t i = 0; i < src->len; i++) {
            j_arr_push(dst, j_clone(src->items[i]));
        }
    } else if (src->type == J_OBJ) {
        for (size_t i = 0; i < src->len; i++) {
            j_obj_set(dst, strdup(src->keys[i]), j_clone(src->items[i]));
        }
    }
    return dst;
}

static JVal *j_get(const JVal *obj, const char *key) {
    if (!obj || obj->type != J_OBJ) {
        return NULL;
    }
    for (size_t i = 0; i < obj->len; i++) {
        if (strcmp(obj->keys[i], key) == 0) {
            return obj->items[i];
        }
    }
    return NULL;
}

typedef struct StrBuf {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_append(StrBuf *sb, const char *s, size_t n) {
    if (sb->len + n + 1 > sb->cap) {
        size_t ncap = sb->cap ? sb->cap * 2 : 128;
        while (ncap < sb->len + n + 1) {
            ncap *= 2;
        }
        sb->data = (char *)realloc(sb->data, ncap);
        sb->cap = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void j_dump(const JVal *v, StrBuf *sb) {
    char tmp[64];
    if (!v || v->type == J_NULL) {
        sb_append(sb, "null", 4);
    } else if (v->type == J_BOOL) {
        if (v->bool_v) {
            sb_append(sb, "true", 4);
        } else {
            sb_append(sb, "false", 5);
        }
    } else if (v->type == J_NUM) {
        int64_t q = (int64_t)(v->num_v);
        int n = snprintf(tmp, sizeof(tmp), "%ld", (long)q);
        sb_append(sb, tmp, (size_t)n);
    } else if (v->type == J_STR) {
        sb_append(sb, "\"", 1);
        const char *s = v->str_v ? v->str_v : "";
        sb_append(sb, s, strlen(s));
        sb_append(sb, "\"", 1);
    } else if (v->type == J_ARR) {
        sb_append(sb, "[", 1);
        for (size_t i = 0; i < v->len; i++) {
            if (i > 0) {
                sb_append(sb, ",", 1);
            }
            j_dump(v->items[i], sb);
        }
        sb_append(sb, "]", 1);
    } else if (v->type == J_OBJ) {
        sb_append(sb, "{", 1);
        for (size_t i = 0; i < v->len; i++) {
            if (i > 0) {
                sb_append(sb, ",", 1);
            }
            sb_append(sb, "\"", 1);
            sb_append(sb, v->keys[i], strlen(v->keys[i]));
            sb_append(sb, "\":", 2);
            j_dump(v->items[i], sb);
        }
        sb_append(sb, "}", 1);
    }
}

static uint64_t j_hash(const JVal *v, uint64_t h) {
    if (!v) {
        return h;
    }
    h = (h ^ (uint64_t)v->type) * 0x100000001B3ULL;
    if (v->type == J_BOOL) {
        h = (h ^ (uint64_t)v->bool_v) * 0x100000001B3ULL;
    } else if (v->type == J_NUM) {
        int64_t q = (int64_t)(v->num_v * 100.0);
        h = (h ^ (uint64_t)q) * 0x100000001B3ULL;
    } else if (v->type == J_STR && v->str_v) {
        for (const char *p = v->str_v; *p; p++) {
            h = (h ^ (uint8_t)*p) * 0x100000001B3ULL;
        }
    } else if (v->type == J_ARR) {
        for (size_t i = 0; i < v->len; i++) {
            h = j_hash(v->items[i], h);
        }
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->len; i++) {
            for (const char *p = v->keys[i]; *p; p++) {
                h = (h ^ (uint8_t)*p) * 0x100000001B3ULL;
            }
            h = j_hash(v->items[i], h);
        }
    }
    return h;
}

uint32_t bench_json_dom(void) {
    static const char *SAMPLE =
        "{\"cluster\":\"prod-usw2\",\"healthy\":true,\"nodes\":["
        "{\"id\":\"n1\",\"lat\":12,\"ok\":true,\"tags\":[\"edge\",\"tls\",\"v2\"]},"
        "{\"id\":\"n2\",\"lat\":18,\"ok\":false,\"tags\":[\"core\",\"db\"]},"
        "{\"id\":\"n3\",\"lat\":7,\"ok\":true,\"tags\":[\"cache\",\"arm64\",\"fast\"]},"
        "{\"id\":\"n4\",\"lat\":23,\"ok\":true,\"tags\":[\"worker\",null]}"
        "],\"meta\":{\"ver\":42,\"region\":\"west\"}}";

    uint64_t acc = 0xCBF29CE484222325ULL;
    for (int iter = 0; iter < 160; iter++) {
        const char *p = SAMPLE;
        JVal *root = j_parse(&p);
        JVal *dup = j_clone(root);
        JVal *meta = j_get(dup, "meta");
        JVal *ver = j_get(meta, "ver");
        if (ver && ver->type == J_NUM) {
            ver->num_v += (double)(iter & 7);
        }
        StrBuf sb = {NULL, 0, 0};
        j_dump(dup, &sb);
        const char *p2 = sb.data;
        JVal *reparsed = j_parse(&p2);
        acc = j_hash(reparsed, acc);
        acc ^= (uint64_t)sb.len;
        acc *= 0x100000001B3ULL;
        free(sb.data);
        j_free(reparsed);
        j_free(dup);
        j_free(root);
    }
    return (uint32_t)(acc ^ (acc >> 32));
}
