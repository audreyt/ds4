#ifdef DS4_SYSTEMONE_IMPLEMENTATION

/* Native /v1/systemone, /v1/clairic, and /v1/extract handlers matching the
 * pi-kami v0.9.0 / Splash scoring.py & clairic.py contracts. Included by
 * ds4_server.c and compiled in both GPU and DS4_NO_GPU builds. */

#define SYS1_MAX_SLOTS 255
#define SYS1_MAX_QUESTIONS 64
#define SYS1_MAX_IMAGES 4
#define SYS1_QUANT_BUCKETS 12
#define SYS1_PREFIX_SNAP_MAX_BYTES ((uint64_t)512u * 1024u * 1024u)

static const char *const SYS1_SYSTEM_PROMPT =
    "Apply the supplied criterion to the supplied evidence. Choose exactly one "
    "listed option. Respond with only its uppercase slot, with no explanation "
    "or reasoning.";

static const char *const CLAIRIC_SYSTEM_PROMPT =
    "You are a precise structured value extractor. Respond with ONLY a valid "
    "JSON object (no markdown fences, no commentary). Extract ONLY values "
    "explicitly present in or directly computable from the provided evidence. "
    "For text fields (including list of text), copy exact verbatim substrings "
    "character-for-character from evidence without paraphrasing or translating. "
    "For number fields, normalize written or formatted numbers to JSON numbers. "
    "For date fields, normalize to ISO YYYY-MM-DD using reference_date if "
    "provided; time to HH:MM or HH:MM:SS; datetime to ISO-8601. Use null for "
    "any field not supported by the evidence.";

static const char *const CLAIRIC_IMAGE_SYSTEM_PROMPT =
    "You are a precise structured value extractor for images and evidence. "
    "Respond with ONLY a valid JSON object (no markdown fences, no commentary). "
    "Examine BOTH the attached image(s) AND any text in evidence. Visual values "
    "visible in the image(s) DO NOT need to appear in text. "
    "For each scalar or list field output an object with keys "
    "present (boolean), value (extracted value matching field type or null), "
    "present_probability (number 0.0..1.0), and guess (best-effort candidate or null). "
    "For estimate or forecast fields output an object with keys "
    "median, p10, p90, p_below, p_above, confidence (all numbers). "
    "When a text value comes from evidence text, copy an exact verbatim substring.";

typedef struct {
    buf items;
    int count;
} sys1_validation_list;

static void sys1_val_init(sys1_validation_list *v) {
    memset(v, 0, sizeof(*v));
}

static void sys1_val_free(sys1_validation_list *v) {
    buf_free(&v->items);
    v->count = 0;
}

static void sys1_val_add(sys1_validation_list *v, const char *loc0,
                         const char *loc1, const char *loc2,
                         const char *msg, const char *err_type) {
    if (v->count > 0) buf_putc(&v->items, ',');
    buf_puts(&v->items, "{\"loc\":[");
    const char *locs[3] = { loc0, loc1, loc2 };
    int nloc = 0;
    for (int i = 0; i < 3; i++) {
        if (!locs[i]) break;
        if (nloc++ > 0) buf_putc(&v->items, ',');
        json_escape(&v->items, locs[i]);
    }
    buf_puts(&v->items, "],\"msg\":");
    json_escape(&v->items, msg ? msg : "invalid value");
    buf_puts(&v->items, ",\"type\":");
    json_escape(&v->items, err_type ? err_type : "value_error");
    buf_putc(&v->items, '}');
    v->count++;
}

static void sys1_make_request_id(char *out, size_t cap) {
    unsigned char bytes[16];
    if (!random_bytes(bytes, sizeof(bytes))) {
        static uint64_t ctr = 0;
        uint64_t a = ((uint64_t)time(NULL) << 32) ^ (uint64_t)getpid();
        uint64_t b = (++ctr) ^ (uint64_t)(uintptr_t)out;
        memcpy(bytes, &a, 8);
        memcpy(bytes + 8, &b, 8);
    }
    static const char hex[] = "0123456789abcdef";
    size_t pos = (size_t)snprintf(out, cap, "req_");
    for (size_t i = 0; i < sizeof(bytes) && pos + 2 < cap; i++) {
        out[pos++] = hex[bytes[i] >> 4];
        out[pos++] = hex[bytes[i] & 15];
    }
    if (pos < cap) out[pos] = '\0';
}

static bool sys1_send_json(int fd, bool enable_cors, int code,
                           const char *request_id, const char *body) {
    char hdr[160] = {0};
    if (request_id && request_id[0]) {
        snprintf(hdr, sizeof(hdr), "x-typesafe-request-id: %s\r\n", request_id);
    }
    return http_response_with_headers(fd, enable_cors, code, "application/json",
                                      hdr[0] ? hdr : NULL, body);
}

static bool sys1_send_422(int fd, bool enable_cors, const char *request_id,
                          const sys1_validation_list *v) {
    buf b = {0};
    buf_puts(&b, "{\"detail\":[");
    if (v->items.ptr) buf_puts(&b, v->items.ptr);
    buf_puts(&b, "]}\n");
    bool ok = sys1_send_json(fd, enable_cors, 422, request_id, b.ptr);
    buf_free(&b);
    return ok;
}

static bool sys1_send_api_error(int fd, bool enable_cors, const char *request_id,
                                int code, const char *msg, const char *err_type,
                                const char *err_code) {
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":");
    json_escape(&b, msg ? msg : "error");
    buf_puts(&b, ",\"type\":");
    json_escape(&b, err_type ? err_type : "invalid_request_error");
    if (err_code && err_code[0]) {
        buf_puts(&b, ",\"code\":");
        json_escape(&b, err_code);
    }
    buf_puts(&b, "}}\n");
    bool ok = sys1_send_json(fd, enable_cors, code, request_id, b.ptr);
    buf_free(&b);
    return ok;
}

static bool sys1_model_accepted(const server *s, const char *model, bool is_clairic) {
    if (!model || !model[0]) return true;
    if (is_clairic && !strcmp(model, "clairic")) return true;
    if (!s || !s->engine) return false;
    const char *primary = server_model_id_from_engine(s->engine);
    if (primary && !strcmp(model, primary)) return true;
    if (!server_model_alias_known(model)) return false;
    if (ds4_engine_is_qwen4_35b(s->engine)) return qwen4_35b_alias_suffix(model) != NULL;
    if (ds4_engine_is_qwen4(s->engine)) return strstr(model, "qwen3.8") != NULL;
    if (ds4_engine_is_glm53(s->engine)) return strstr(model, "glm-5.3") != NULL;
    if (ds4_engine_is_glm_dsa(s->engine)) return strstr(model, "glm-5.2") != NULL;
    if (ds4_engine_is_deepseek41(s->engine)) return !strcmp(model, "deepseek-v4.1-flash");
    return !strncmp(model, "deepseek-v4", 11) || !strcmp(model, "deepseek-chat") ||
           !strcmp(model, "deepseek-reasoner");
}

static const char *sys1_response_model_name(const server *s) {
    if (s && s->engine) return server_model_id_from_engine(s->engine);
    return "qwen4-35b-a3b";
}

/* Recursively canonicalize any valid JSON value: strings decoded to UTF-8 via
 * json_string() and re-encoded via json_escape(), extra whitespace removed.
 * When sort_obj_keys is true, object keys are sorted lexicographically. */
typedef struct {
    char *k;
    char *v;
} sys1_kv_pair;

static int sys1_kv_cmp(const void *a, const void *b) {
    const sys1_kv_pair *pa = (const sys1_kv_pair *)a;
    const sys1_kv_pair *pb = (const sys1_kv_pair *)b;
    return strcmp(pa->k, pb->k);
}

static bool sys1_json_canonical_depth(const char **p, buf *out, bool sort_keys, int depth) {
    if (depth > JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p == '"') {
        char *s = NULL;
        if (!json_string(p, &s)) return false;
        json_escape(out, s);
        free(s);
        return true;
    }
    if (**p == '{') {
        (*p)++;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            buf_puts(out, "{}");
            return true;
        }
        if (!sort_keys) {
            buf_putc(out, '{');
            bool first = true;
            for (;;) {
                char *k = NULL;
                if (!json_string(p, &k)) return false;
                json_ws(p);
                if (**p != ':') {
                    free(k);
                    return false;
                }
                (*p)++;
                if (!first) buf_putc(out, ',');
                first = false;
                json_escape(out, k);
                free(k);
                buf_putc(out, ':');
                if (!sys1_json_canonical_depth(p, out, false, depth + 1)) return false;
                json_ws(p);
                if (**p == '}') {
                    (*p)++;
                    buf_putc(out, '}');
                    return true;
                }
                if (**p != ',') return false;
                (*p)++;
            }
        }
        sys1_kv_pair *pairs = NULL;
        int len = 0, cap = 0;
        for (;;) {
            char *k = NULL;
            if (!json_string(p, &k)) {
                for (int i = 0; i < len; i++) {
                    free(pairs[i].k);
                    free(pairs[i].v);
                }
                free(pairs);
                return false;
            }
            json_ws(p);
            if (**p != ':') {
                free(k);
                for (int i = 0; i < len; i++) {
                    free(pairs[i].k);
                    free(pairs[i].v);
                }
                free(pairs);
                return false;
            }
            (*p)++;
            buf vb = {0};
            if (!sys1_json_canonical_depth(p, &vb, true, depth + 1)) {
                buf_free(&vb);
                free(k);
                for (int i = 0; i < len; i++) {
                    free(pairs[i].k);
                    free(pairs[i].v);
                }
                free(pairs);
                return false;
            }
            if (len == cap) {
                cap = cap ? cap * 2 : 8;
                pairs = xrealloc(pairs, (size_t)cap * sizeof(pairs[0]));
            }
            pairs[len].k = k;
            pairs[len].v = buf_take(&vb);
            len++;
            json_ws(p);
            if (**p == '}') {
                (*p)++;
                break;
            }
            if (**p != ',') {
                for (int i = 0; i < len; i++) {
                    free(pairs[i].k);
                    free(pairs[i].v);
                }
                free(pairs);
                return false;
            }
            (*p)++;
        }
        qsort(pairs, (size_t)len, sizeof(pairs[0]), sys1_kv_cmp);
        buf_putc(out, '{');
        for (int i = 0; i < len; i++) {
            if (i > 0) buf_putc(out, ',');
            json_escape(out, pairs[i].k);
            buf_putc(out, ':');
            buf_puts(out, pairs[i].v);
            free(pairs[i].k);
            free(pairs[i].v);
        }
        free(pairs);
        buf_putc(out, '}');
        return true;
    }
    if (**p == '[') {
        (*p)++;
        json_ws(p);
        buf_putc(out, '[');
        if (**p == ']') {
            (*p)++;
            buf_putc(out, ']');
            return true;
        }
        bool first = true;
        for (;;) {
            if (!first) buf_putc(out, ',');
            first = false;
            if (!sys1_json_canonical_depth(p, out, sort_keys, depth + 1)) return false;
            json_ws(p);
            if (**p == ']') {
                (*p)++;
                buf_putc(out, ']');
                return true;
            }
            if (**p != ',') return false;
            (*p)++;
        }
    }
    const char *start = *p;
    if (!json_skip_value(p)) return false;
    buf_append(out, start, (size_t)(*p - start));
    return true;
}

static char *sys1_json_canonical(const char *raw, bool sort_keys) {
    if (!raw) return xstrdup("null");
    const char *p = raw;
    buf b = {0};
    if (!sys1_json_canonical_depth(&p, &b, sort_keys, 0)) {
        buf_free(&b);
        return json_minify_raw_value(raw);
    }
    return buf_take(&b);
}

typedef enum {
    SYS1_Q_NOUL = 0,
    SYS1_Q_CHOICE = 1,
    SYS1_Q_SCORE = 2,
} sys1_qkind;

typedef enum {
    SYS1_DEBIAS_NONE = 0,
    SYS1_DEBIAS_REVERSE = 1,
    SYS1_DEBIAS_INDEPENDENT = 2,
} sys1_debias;

typedef struct {
    char *id;
    sys1_qkind kind;
    char *instructions_json; /* NULL when omitted/null */
    char **labels;
    char **desc_json;
    char **desc_sorted_json;
    int n_options;
    bool deterministic;
} sys1_question;

typedef struct {
    char *model_requested;
    char *state_json;
    sys1_debias debias;
    sys1_question *questions;
    int n_questions;
    server_image_inputs images;
    char (*image_markers)[SERVER_IMAGE_MARKER_BYTES];
    char *images_error;
} sys1_request;

static void sys1_request_free(sys1_request *r) {
    if (!r) return;
    free(r->model_requested);
    free(r->state_json);
    for (int i = 0; i < r->n_questions; i++) {
        free(r->questions[i].id);
        free(r->questions[i].instructions_json);
        for (int j = 0; j < r->questions[i].n_options; j++) {
            free(r->questions[i].labels[j]);
            free(r->questions[i].desc_json[j]);
            if (r->questions[i].desc_sorted_json) {
                free(r->questions[i].desc_sorted_json[j]);
            }
        }
        free(r->questions[i].labels);
        free(r->questions[i].desc_json);
        free(r->questions[i].desc_sorted_json);
    }
    free(r->questions);
    server_image_inputs_free(&r->images);
    free(r->image_markers);
    free(r->images_error);
    memset(r, 0, sizeof(*r));
}

static bool sys1_is_json_desc_type(const char *raw) {
    if (!raw) return false;
    const char *p = raw;
    json_ws(&p);
    return *p == '"' || *p == '{' || *p == '[' || !strncmp(p, "null", 4);
}

static bool sys1_parse_images_array(const char **p, server_image_inputs *images,
                                    char (**markers_out)[SERVER_IMAGE_MARKER_BYTES],
                                    char **err_out, bool allow_objects) {
    json_ws(p);
    if (json_lit(p, "null")) return true;
    if (**p != '[') {
        if (!json_skip_value(p)) return false;
        *err_out = xstrdup(allow_objects ?
            "images must be an array of {mediaType, base64} or data URLs" :
            "images must be a list of data URL strings");
        return true;
    }
    (*p)++;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        return true;
    }
    int cap = 4;
    char (*markers)[SERVER_IMAGE_MARKER_BYTES] = xmalloc((size_t)cap * sizeof(*markers));
    int count = 0;
    for (;;) {
        json_ws(p);
        if (**p == '"') {
            char *uri = NULL;
            if (!json_string(p, &uri)) {
                free(markers);
                return false;
            }
            if (count < SYS1_MAX_IMAGES) {
                if (!server_image_inputs_push_data_uri(images, uri, markers[count])) {
                    if (!*err_out) *err_out = xstrdup("invalid or unsupported image data URL");
                }
            }
            free(uri);
            count++;
        } else if (allow_objects && **p == '{') {
            (*p)++;
            json_ws(p);
            char *mt = NULL;
            char *b64 = NULL;
            if (**p != '}') {
                for (;;) {
                    char *k = NULL;
                    if (!json_string(p, &k)) {
                        free(mt);
                        free(b64);
                        free(markers);
                        return false;
                    }
                    json_ws(p);
                    if (**p != ':') {
                        free(k);
                        free(mt);
                        free(b64);
                        free(markers);
                        return false;
                    }
                    (*p)++;
                    if (!strcmp(k, "mediaType") || !strcmp(k, "media_type")) {
                        if (!json_string_replace(p, &mt)) {
                            free(k);
                            free(mt);
                            free(b64);
                            free(markers);
                            return false;
                        }
                    } else if (!strcmp(k, "base64") || !strcmp(k, "data")) {
                        if (!json_string_replace(p, &b64)) {
                            free(k);
                            free(mt);
                            free(b64);
                            free(markers);
                            return false;
                        }
                    } else if (!strcmp(k, "url")) {
                        char *u = NULL;
                        if (!json_string(p, &u)) {
                            free(k);
                            free(mt);
                            free(b64);
                            free(markers);
                            return false;
                        }
                        if (count < SYS1_MAX_IMAGES &&
                            !server_image_inputs_push_data_uri(images, u, markers[count])) {
                            if (!*err_out) *err_out = xstrdup("invalid image url");
                        }
                        free(u);
                    } else if (!json_skip_value(p)) {
                        free(k);
                        free(mt);
                        free(b64);
                        free(markers);
                        return false;
                    }
                    free(k);
                    json_ws(p);
                    if (**p == '}') {
                        (*p)++;
                        break;
                    }
                    if (**p != ',') {
                        free(mt);
                        free(b64);
                        free(markers);
                        return false;
                    }
                    (*p)++;
                }
            } else {
                (*p)++;
            }
            if (count < SYS1_MAX_IMAGES && (mt || b64)) {
                if (!mt || !b64 || !server_image_inputs_push_base64(images, mt, b64, markers[count])) {
                    if (!*err_out) *err_out = xstrdup("image requires supported mediaType and valid base64");
                }
            }
            free(mt);
            free(b64);
            count++;
        } else {
            if (!json_skip_value(p)) {
                free(markers);
                return false;
            }
            if (!*err_out) {
                *err_out = xstrdup(allow_objects ?
                    "each image must be a data URL string or {mediaType, base64}" :
                    "images must be a list of data URL strings");
            }
            count++;
        }
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            break;
        }
        if (**p != ',') {
            free(markers);
            return false;
        }
        (*p)++;
    }
    if (count > SYS1_MAX_IMAGES) {
        free(*err_out);
        *err_out = xstrdup("at most 4 images are allowed");
    }
    *markers_out = markers;
    return true;
}

static void sys1_parse_one_question_cleanup(sys1_question *out) {
    free(out->id);
    free(out->instructions_json);
    for (int j = 0; j < out->n_options; j++) {
        free(out->labels[j]);
        free(out->desc_json[j]);
        if (out->desc_sorted_json) free(out->desc_sorted_json[j]);
    }
    free(out->labels);
    free(out->desc_json);
    free(out->desc_sorted_json);
    memset(out, 0, sizeof(*out));
}

static bool sys1_parse_one_question(const char *qid, const char **p,
                                    sys1_question *out, sys1_validation_list *val) {
    memset(out, 0, sizeof(*out));
    out->id = xstrdup(qid);
    json_ws(p);
    if (**p != '{') {
        if (!json_skip_value(p)) {
            sys1_parse_one_question_cleanup(out);
            return false;
        }
        sys1_val_add(val, "questions", qid, NULL, "question must be an object", "model_type");
        return true;
    }
    (*p)++;
    json_ws(p);
    bool has_type = false;
    char *type_str = NULL;
    char *instr_raw = NULL;
    bool instr_bad = false;
    char *criteria_raw = NULL;
    if (**p != '}') {
        for (;;) {
            char *k = NULL;
            if (!json_string(p, &k)) goto q_fail;
            json_ws(p);
            if (**p != ':') {
                free(k);
                goto q_fail;
            }
            (*p)++;
            json_ws(p);
            if (!strcmp(k, "type")) {
                has_type = true;
                if (**p == '"') {
                    if (!json_string_replace(p, &type_str)) {
                        free(k);
                        goto q_fail;
                    }
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto q_fail;
                    }
                    free(type_str);
                    type_str = xstrdup("__invalid__");
                }
            } else if (!strcmp(k, "instructions")) {
                free(instr_raw);
                instr_raw = NULL;
                if (**p == 'n' && json_lit(p, "null")) {
                    instr_bad = false;
                } else if (**p == '"' || **p == '{' || **p == '[') {
                    if (!json_raw_value(p, &instr_raw)) {
                        free(k);
                        goto q_fail;
                    }
                    instr_bad = false;
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto q_fail;
                    }
                    instr_bad = true;
                }
            } else if (!strcmp(k, "criteria")) {
                free(criteria_raw);
                criteria_raw = NULL;
                if (!json_raw_value(p, &criteria_raw)) {
                    free(k);
                    goto q_fail;
                }
            } else if (!json_skip_value(p)) {
                free(k);
                goto q_fail;
            }
            free(k);
            json_ws(p);
            if (**p == '}') {
                (*p)++;
                break;
            }
            if (**p != ',') goto q_fail;
            (*p)++;
        }
    } else {
        (*p)++;
    }

    if (!has_type || !type_str ||
        (strcmp(type_str, "noul") && strcmp(type_str, "choice") && strcmp(type_str, "score"))) {
        sys1_val_add(val, "questions", qid, "type", "type must be noul, choice, or score", NULL);
        free(type_str);
        free(instr_raw);
        free(criteria_raw);
        return true;
    }
    if (strcmp(type_str, "noul") == 0) out->kind = SYS1_Q_NOUL;
    else if (strcmp(type_str, "choice") == 0) out->kind = SYS1_Q_CHOICE;
    else out->kind = SYS1_Q_SCORE;
    free(type_str);

    if (instr_bad) {
        sys1_val_add(val, "questions", qid, "instructions",
                     "instructions must be a string, object, or array", NULL);
    }
    if (instr_raw) out->instructions_json = sys1_json_canonical(instr_raw, false);
    free(instr_raw);

    if (out->kind == SYS1_Q_NOUL) {
        char *t_desc = NULL, *f_desc = NULL;
        bool bad_crit = false;
        if (criteria_raw) {
            const char *cp = criteria_raw;
            json_ws(&cp);
            if (!json_lit(&cp, "null")) {
                if (*cp != '{') {
                    bad_crit = true;
                } else {
                    cp++;
                    json_ws(&cp);
                    if (*cp != '}') {
                        for (;;) {
                            char *k = NULL;
                            char *v = NULL;
                            if (!json_string(&cp, &k)) {
                                bad_crit = true;
                                break;
                            }
                            json_ws(&cp);
                            if (*cp != ':') {
                                free(k);
                                bad_crit = true;
                                break;
                            }
                            cp++;
                            if (!json_raw_value(&cp, &v)) {
                                free(k);
                                bad_crit = true;
                                break;
                            }
                            if (!strcmp(k, "true") || !strcmp(k, "false")) {
                                if (!sys1_is_json_desc_type(v)) bad_crit = true;
                                else {
                                    const char *vp = v;
                                    json_ws(&vp);
                                    if (strcmp(vp, "null") != 0) {
                                        char *can = sys1_json_canonical(v, false);
                                        if (!strcmp(k, "true")) {
                                            free(t_desc);
                                            t_desc = can;
                                        } else {
                                            free(f_desc);
                                            f_desc = can;
                                        }
                                    }
                                }
                            }
                            free(k);
                            free(v);
                            json_ws(&cp);
                            if (*cp == '}') {
                                cp++;
                                break;
                            }
                            if (*cp != ',') {
                                bad_crit = true;
                                break;
                            }
                            cp++;
                        }
                    }
                }
            }
        }
        if (bad_crit) {
            sys1_val_add(val, "questions", qid, "criteria",
                         "noul criteria must map true/false to a string, object, array, or null", NULL);
        } else {
            out->n_options = 2;
            out->labels = xmalloc(2 * sizeof(char *));
            out->desc_json = xmalloc(2 * sizeof(char *));
            out->labels[0] = xstrdup("true");
            out->labels[1] = xstrdup("false");
            out->desc_json[0] = t_desc ? t_desc : xstrdup("\"true\"");
            out->desc_json[1] = f_desc ? f_desc : xstrdup("\"false\"");
            t_desc = NULL;
            f_desc = NULL;
        }
        free(t_desc);
        free(f_desc);
    } else if (out->kind == SYS1_Q_CHOICE) {
        const char *cp = criteria_raw ? criteria_raw : "";
        json_ws(&cp);
        if (!criteria_raw || *cp != '{') {
            sys1_val_add(val, "questions", qid, "criteria",
                         "choice criteria must be a nonempty object mapping labels to descriptions", NULL);
        } else {
            cp++;
            json_ws(&cp);
            if (*cp == '}') {
                sys1_val_add(val, "questions", qid, "criteria",
                             "choice criteria must be a nonempty object mapping labels to descriptions", NULL);
            } else {
                int cap = 8;
                out->labels = xmalloc((size_t)cap * sizeof(char *));
                out->desc_json = xmalloc((size_t)cap * sizeof(char *));
                out->desc_sorted_json = xmalloc((size_t)cap * sizeof(char *));
                bool bad_val = false;
                for (;;) {
                    char *k = NULL, *v = NULL;
                    if (!json_string(&cp, &k)) {
                        bad_val = true;
                        break;
                    }
                    json_ws(&cp);
                    if (*cp != ':') {
                        free(k);
                        bad_val = true;
                        break;
                    }
                    cp++;
                    if (!json_raw_value(&cp, &v) || !sys1_is_json_desc_type(v)) {
                        free(k);
                        free(v);
                        bad_val = true;
                        break;
                    }
                    const char *vp = v;
                    json_ws(&vp);
                    char *desc = NULL;
                    char *sorted = NULL;
                    if (!strncmp(vp, "null", 4)) {
                        buf jb = {0};
                        json_escape(&jb, k);
                        desc = buf_take(&jb);
                        sorted = xstrdup(desc);
                    } else {
                        desc = sys1_json_canonical(v, false);
                        sorted = sys1_json_canonical(v, true);
                    }
                    free(v);
                    /* Duplicate key replacement if repeated */
                    int repl = -1;
                    for (int i = 0; i < out->n_options; i++) {
                        if (!strcmp(out->labels[i], k)) {
                            repl = i;
                            break;
                        }
                    }
                    if (repl >= 0) {
                        free(k);
                        free(out->desc_json[repl]);
                        free(out->desc_sorted_json[repl]);
                        out->desc_json[repl] = desc;
                        out->desc_sorted_json[repl] = sorted;
                    } else {
                        if (out->n_options == cap) {
                            cap *= 2;
                            out->labels = xrealloc(out->labels, (size_t)cap * sizeof(char *));
                            out->desc_json = xrealloc(out->desc_json, (size_t)cap * sizeof(char *));
                            out->desc_sorted_json = xrealloc(out->desc_sorted_json, (size_t)cap * sizeof(char *));
                        }
                        out->labels[out->n_options] = k;
                        out->desc_json[out->n_options] = desc;
                        out->desc_sorted_json[out->n_options] = sorted;
                        out->n_options++;
                    }
                    json_ws(&cp);
                    if (*cp == '}') break;
                    if (*cp != ',') {
                        bad_val = true;
                        break;
                    }
                    cp++;
                }
                if (bad_val) {
                    sys1_val_add(val, "questions", qid, "criteria",
                                 "choice descriptions must be strings, objects, arrays, or null", NULL);
                } else if (out->n_options > SYS1_MAX_SLOTS) {
                    sys1_val_add(val, "questions", qid, "criteria",
                                 "choice supports at most 255 options", NULL);
                } else {
                    out->deterministic = (out->n_options == 1);
                }
            }
        }
    } else { /* SYS1_Q_SCORE */
        const char *cp = criteria_raw ? criteria_raw : "";
        json_ws(&cp);
        if (!criteria_raw || *cp != '[') {
            sys1_val_add(val, "questions", qid, "criteria",
                         "score criteria must be a nonempty array of level descriptions", NULL);
        } else {
            cp++;
            json_ws(&cp);
            if (*cp == ']') {
                sys1_val_add(val, "questions", qid, "criteria",
                             "score criteria must be a nonempty array of level descriptions", NULL);
            } else {
                int cap = 8;
                out->labels = xmalloc((size_t)cap * sizeof(char *));
                out->desc_json = xmalloc((size_t)cap * sizeof(char *));
                bool bad_val = false;
                for (;;) {
                    char *v = NULL;
                    if (!json_raw_value(&cp, &v)) {
                        bad_val = true;
                        break;
                    }
                    const char *vp = v;
                    json_ws(&vp);
                    if (*vp != '"' && *vp != '{' && *vp != '[') {
                        free(v);
                        bad_val = true;
                        break;
                    }
                    char *desc = sys1_json_canonical(v, false);
                    free(v);
                    char lbuf[16];
                    snprintf(lbuf, sizeof(lbuf), "%d", out->n_options);
                    if (out->n_options == cap) {
                        cap *= 2;
                        out->labels = xrealloc(out->labels, (size_t)cap * sizeof(char *));
                        out->desc_json = xrealloc(out->desc_json, (size_t)cap * sizeof(char *));
                    }
                    out->labels[out->n_options] = xstrdup(lbuf);
                    out->desc_json[out->n_options] = desc;
                    out->n_options++;
                    json_ws(&cp);
                    if (*cp == ']') break;
                    if (*cp != ',') {
                        bad_val = true;
                        break;
                    }
                    cp++;
                }
                if (bad_val) {
                    sys1_val_add(val, "questions", qid, "criteria",
                                 "score descriptions must be strings, objects, or arrays", NULL);
                } else if (out->n_options > SYS1_MAX_SLOTS) {
                    sys1_val_add(val, "questions", qid, "criteria",
                                 "score supports at most 255 levels", NULL);
                } else {
                    out->deterministic = (out->n_options == 1);
                }
            }
        }
    }

    free(criteria_raw);
    return true;
q_fail:
    free(type_str);
    free(instr_raw);
    free(criteria_raw);
    sys1_parse_one_question_cleanup(out);
    return false;
}

/* Parse & validate POST /v1/systemone JSON body. Returns false ONLY on malformed JSON (400);
 * validation errors fill `val` (422). */
static bool sys1_parse_request(const char *body, sys1_request *out, sys1_validation_list *val) {
    memset(out, 0, sizeof(*out));
    sys1_val_init(val);
    if (!body) return false;
    const char *p = body;
    json_ws(&p);
    if (*p != '{') {
        if (!json_skip_value(&p)) return false;
        json_ws(&p);
        if (*p != '\0') return false;
        sys1_val_add(val, NULL, NULL, NULL, "body must be a JSON object", "model_type");
        return true;
    }
    p++;
    json_ws(&p);

    bool has_state = false, bad_state = false;
    bool has_questions = false, bad_questions_type = false, questions_empty = false;
    char *state_raw = NULL;
    char *debias_str = NULL;
    bool bad_debias = false;
    bool bad_model = false;

    if (*p != '}') {
        for (;;) {
            char *k = NULL;
            if (!json_string(&p, &k)) goto parse_fail;
            json_ws(&p);
            if (*p != ':') {
                free(k);
                goto parse_fail;
            }
            p++;
            json_ws(&p);
            if (!strcmp(k, "model")) {
                if (*p == 'n' && json_lit(&p, "null")) {
                    free(out->model_requested);
                    out->model_requested = NULL;
                    bad_model = false;
                } else if (*p == '"') {
                    if (!json_string_replace(&p, &out->model_requested)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_model = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_model = true;
                }
            } else if (!strcmp(k, "debias")) {
                if (*p == 'n' && json_lit(&p, "null")) {
                    free(debias_str);
                    debias_str = NULL;
                    bad_debias = false;
                } else if (*p == '"') {
                    if (!json_string_replace(&p, &debias_str)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_debias = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_debias = true;
                }
            } else if (!strcmp(k, "state")) {
                has_state = true;
                free(state_raw);
                state_raw = NULL;
                if (*p == '"' || *p == '{' || *p == '[') {
                    if (!json_raw_value(&p, &state_raw)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_state = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_state = true;
                }
            } else if (!strcmp(k, "questions")) {
                has_questions = true;
                for (int i = 0; i < out->n_questions; i++) {
                    free(out->questions[i].id);
                    free(out->questions[i].instructions_json);
                    for (int j = 0; j < out->questions[i].n_options; j++) {
                        free(out->questions[i].labels[j]);
                        free(out->questions[i].desc_json[j]);
                        if (out->questions[i].desc_sorted_json)
                            free(out->questions[i].desc_sorted_json[j]);
                    }
                    free(out->questions[i].labels);
                    free(out->questions[i].desc_json);
                    free(out->questions[i].desc_sorted_json);
                }
                free(out->questions);
                out->questions = NULL;
                out->n_questions = 0;
                bad_questions_type = false;
                questions_empty = false;
                if (*p != '{') {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_questions_type = true;
                } else {
                    p++;
                    json_ws(&p);
                    if (*p == '}') {
                        p++;
                        questions_empty = true;
                    } else {
                        int qcap = 4;
                        out->questions = xmalloc((size_t)qcap * sizeof(out->questions[0]));
                        for (;;) {
                            char *qid = NULL;
                            if (!json_string(&p, &qid)) {
                                free(k);
                                goto parse_fail;
                            }
                            json_ws(&p);
                            if (*p != ':') {
                                free(qid);
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                            sys1_question q = {0};
                            if (!sys1_parse_one_question(qid, &p, &q, val)) {
                                free(qid);
                                free(k);
                                goto parse_fail;
                            }
                            free(qid);
                            if (out->n_questions == qcap) {
                                qcap *= 2;
                                out->questions = xrealloc(out->questions,
                                    (size_t)qcap * sizeof(out->questions[0]));
                            }
                            out->questions[out->n_questions++] = q;
                            json_ws(&p);
                            if (*p == '}') {
                                p++;
                                break;
                            }
                            if (*p != ',') {
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                        }
                    }
                }
            } else if (!strcmp(k, "images")) {
                server_image_inputs_free(&out->images);
                free(out->image_markers);
                out->image_markers = NULL;
                free(out->images_error);
                out->images_error = NULL;
                if (!sys1_parse_images_array(&p, &out->images, &out->image_markers,
                                             &out->images_error, true)) {
                    free(k);
                    goto parse_fail;
                }
            } else if (!json_skip_value(&p)) {
                free(k);
                goto parse_fail;
            }
            free(k);
            json_ws(&p);
            if (*p == '}') {
                p++;
                break;
            }
            if (*p != ',') goto parse_fail;
            p++;
        }
    } else {
        p++;
    }
    json_ws(&p);
    if (*p != '\0') goto parse_fail;

    if (bad_model) sys1_val_add(val, "model", NULL, NULL, "model must be a string", NULL);
    if (bad_debias || (debias_str && strcmp(debias_str, "none") &&
                       strcmp(debias_str, "reverse") && strcmp(debias_str, "independent"))) {
        sys1_val_add(val, "debias", NULL, NULL, "debias must be none, reverse, or independent", NULL);
    } else if (debias_str) {
        if (!strcmp(debias_str, "reverse")) out->debias = SYS1_DEBIAS_REVERSE;
        else if (!strcmp(debias_str, "independent")) out->debias = SYS1_DEBIAS_INDEPENDENT;
    }
    if (!has_state) {
        sys1_val_add(val, "state", NULL, NULL, "field required", "missing");
    } else if (bad_state) {
        sys1_val_add(val, "state", NULL, NULL, "state must be a string, object, or array", NULL);
    } else {
        out->state_json = sys1_json_canonical(state_raw, false);
    }
    if (!has_questions) {
        sys1_val_add(val, "questions", NULL, NULL, "field required", "missing");
    } else if (bad_questions_type || questions_empty) {
        sys1_val_add(val, "questions", NULL, NULL, "questions must be a nonempty object", NULL);
    } else if (out->n_questions > SYS1_MAX_QUESTIONS) {
        sys1_val_add(val, "questions", NULL, NULL, "questions must contain at most 64 entries", NULL);
    }
    if (out->images_error) {
        sys1_val_add(val, "images", NULL, NULL, out->images_error, NULL);
    }

    free(state_raw);
    free(debias_str);
    return true;

parse_fail:
    free(state_raw);
    free(debias_str);
    sys1_request_free(out);
    sys1_val_free(val);
    return false;
}

/* Pure mathematical helpers (shared by runtime and unit tests). */
static bool sys1_softmax_double(const double *logits, int n, double *probs_out) {
    if (n < 2) return false;
    double max_v = logits[0];
    for (int i = 0; i < n; i++) {
        if (!isfinite(logits[i])) return false;
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        probs_out[i] = exp(logits[i] - max_v);
        sum += probs_out[i];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return false;
    for (int i = 0; i < n; i++) probs_out[i] /= sum;
    return true;
}

typedef struct {
    const char *label;
    double weight;
} sys1_labeled_w;

static int sys1_labeled_w_cmp(const void *a, const void *b) {
    const sys1_labeled_w *pa = (const sys1_labeled_w *)a;
    const sys1_labeled_w *pb = (const sys1_labeled_w *)b;
    return strcmp(pa->label, pb->label);
}

/* Order-invariant softmax matching scoring.py::order_invariant_softmax:
 * sorts weights by option label and uses math.fsum-style Kahan summation so
 * floating-point normalization is bitwise identical under any criteria permutation. */
static bool sys1_order_invariant_softmax(const char *const *labels,
                                         const double *scores, int n,
                                         double *probs_out) {
    if (n < 2) return false;
    double max_v = scores[0];
    for (int i = 0; i < n; i++) {
        if (!isfinite(scores[i])) return false;
        if (scores[i] > max_v) max_v = scores[i];
    }
    sys1_labeled_w *sorted = xmalloc((size_t)n * sizeof(sorted[0]));
    for (int i = 0; i < n; i++) {
        sorted[i].label = labels[i];
        sorted[i].weight = exp(scores[i] - max_v);
    }
    qsort(sorted, (size_t)n, sizeof(sorted[0]), sys1_labeled_w_cmp);
    double sum = 0.0, c = 0.0;
    for (int i = 0; i < n; i++) {
        double y = sorted[i].weight - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    free(sorted);
    if (!(sum > 0.0) || !isfinite(sum)) return false;
    for (int i = 0; i < n; i++) {
        probs_out[i] = exp(scores[i] - max_v) / sum;
    }
    return true;
}

static double sys1_concentration(const double *probs, int n) {
    if (n < 2) return 1.0;
    double ent = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 0.0) ent -= probs[i] * log(probs[i]);
    }
    double val = 1.0 - ent / log((double)n);
    return val > 0.0 ? val : 0.0;
}

static void sys1_append_json_answer(buf *out, const sys1_question *q,
                                    const double *probs, bool has_order_delta,
                                    double order_delta) {
    if (q->kind == SYS1_Q_NOUL) {
        buf_printf(out, "{\"type\":\"noul\",\"noul\":%.17g", probs[0]);
        if (has_order_delta) buf_printf(out, ",\"order_delta\":%.17g", order_delta);
        buf_putc(out, '}');
        return;
    }
    if (q->kind == SYS1_Q_CHOICE) {
        int best = 0;
        for (int i = 1; i < q->n_options; i++) {
            if (probs[i] > probs[best]) best = i;
        }
        buf_puts(out, "{\"type\":\"choice\",\"choice\":");
        json_escape(out, q->labels[best]);
        buf_puts(out, ",\"probabilities\":{");
        for (int i = 0; i < q->n_options; i++) {
            if (i > 0) buf_putc(out, ',');
            json_escape(out, q->labels[i]);
            buf_printf(out, ":%.17g", probs[i]);
        }
        buf_printf(out, "},\"confidence\":%.17g", sys1_concentration(probs, q->n_options));
        if (has_order_delta) buf_printf(out, ",\"order_delta\":%.17g", order_delta);
        buf_putc(out, '}');
        return;
    }
    double expected_score = 0.0;
    for (int i = 0; i < q->n_options; i++) expected_score += (double)i * probs[i];
    buf_printf(out, "{\"type\":\"score\",\"score\":%.17g,\"legend\":{", expected_score);
    for (int i = 0; i < q->n_options; i++) {
        if (i > 0) buf_putc(out, ',');
        buf_printf(out, "\"%d\":%s", i, q->desc_json[i]);
    }
    buf_puts(out, "},\"probabilities\":{");
    for (int i = 0; i < q->n_options; i++) {
        if (i > 0) buf_putc(out, ',');
        buf_printf(out, "\"%d\":%.17g", i, probs[i]);
    }
    buf_printf(out, "},\"confidence\":%.17g", sys1_concentration(probs, q->n_options));
    if (has_order_delta) buf_printf(out, ",\"order_delta\":%.17g", order_delta);
    buf_putc(out, '}');
}

/* Slot label derivation matching scoring.py::slot_labels + encode_prompt boundary check. */
static bool sys1_ensure_slots(server *s, char *err, size_t errlen) {
    if (!s || !s->engine) {
        if (err && errlen) snprintf(err, errlen, "engine not initialized");
        return false;
    }
    if (s->sys1_slots_ready) return s->sys1_slot_count >= 2;

    ds4_tokens apfx = {0};
    ds4_chat_append_assistant_prefix(s->engine, &apfx, DS4_THINK_NONE);
    int tail_start = apfx.len;
    buf tail_buf = {0};
    for (int i = apfx.len - 1; i >= 0; i--) {
        if (ds4_token_is_thinking_control(s->engine, apfx.v[i]) ||
            ds4_token_is_stop(s->engine, apfx.v[i])) {
            break;
        }
        size_t tlen = 0;
        char *txt = ds4_token_text(s->engine, apfx.v[i], &tlen);
        bool looks_special = txt && tlen >= 3 && txt[0] == '<' && txt[tlen - 1] == '>';
        free(txt);
        if (looks_special) break;
        tail_start = i;
    }
    ds4_tokens tail_toks = {0};
    for (int i = tail_start; i < apfx.len; i++) {
        size_t tlen = 0;
        char *txt = ds4_token_text(s->engine, apfx.v[i], &tlen);
        if (txt && tlen) buf_append(&tail_buf, txt, tlen);
        free(txt);
        ds4_tokens_push(&tail_toks, apfx.v[i]);
    }
    ds4_tokens_free(&apfx);
    const char *tail_str = tail_buf.ptr ? tail_buf.ptr : "";

    int found = 0;
    for (int len = 1; len <= 3 && found < SYS1_MAX_SLOTS; len++) {
        int max_combo = len == 1 ? 26 : (len == 2 ? 26 * 26 : 26 * 26 * 26);
        for (int idx = 0; idx < max_combo && found < SYS1_MAX_SLOTS; idx++) {
            char label[4];
            int tmp = idx;
            for (int pos = len - 1; pos >= 0; pos--) {
                label[pos] = (char)('A' + (tmp % 26));
                tmp /= 26;
            }
            label[len] = '\0';

            ds4_tokens toks = {0};
            ds4_tokenize_text(s->engine, label, &toks);
            if (toks.len != 1) {
                ds4_tokens_free(&toks);
                continue;
            }
            int tid = toks.v[0];
            ds4_tokens_free(&toks);

            size_t dlen = 0;
            char *dec = ds4_token_text(s->engine, tid, &dlen);
            bool exact = dec && dlen == (size_t)len && memcmp(dec, label, (size_t)len) == 0;
            free(dec);
            if (!exact) continue;

            bool dup = false;
            for (int k = 0; k < found; k++) {
                if (s->sys1_slot_ids[k] == tid) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            /* Verify boundary extension if assistant prefix has trailing plain text. */
            if (tail_toks.len > 0) {
                buf merged_str = {0};
                buf_puts(&merged_str, tail_str);
                buf_puts(&merged_str, label);
                ds4_tokens merged = {0};
                ds4_tokenize_text(s->engine, merged_str.ptr, &merged);
                buf_free(&merged_str);
                bool bnd_ok = merged.len == tail_toks.len + 1 &&
                              merged.v[tail_toks.len] == tid &&
                              memcmp(merged.v, tail_toks.v,
                                     (size_t)tail_toks.len * sizeof(int)) == 0;
                ds4_tokens_free(&merged);
                if (!bnd_ok) continue;
            }

            s->sys1_slot_ids[found] = tid;
            memcpy(s->sys1_slot_labels[found], label, (size_t)len + 1u);
            found++;
        }
    }

    ds4_tokens_free(&tail_toks);
    buf_free(&tail_buf);
    s->sys1_slot_count = found;
    s->sys1_slots_ready = true;
    if (found < 2) {
        if (err && errlen) snprintf(err, errlen, "tokenizer cannot express answer slots");
        return false;
    }
    return true;
}

typedef struct {
    int qidx;
    int subidx; /* independent: sorted option index; reverse: 0=fwd, 1=rev */
    char *user_json;
    int *slot_token_ids;
    int n_slots;
    ds4_tokens prompt;
    double *logits;
} sys1_subpass;

typedef struct {
    int orig_idx;
    const char *label;
    const char *desc_sorted;
} sys1_sorted_opt;

static int sys1_sorted_opt_cmp(const void *a, const void *b) {
    const sys1_sorted_opt *pa = (const sys1_sorted_opt *)a;
    const sys1_sorted_opt *pb = (const sys1_sorted_opt *)b;
    int c = strcmp(pa->label, pb->label);
    if (c != 0) return c;
    return strcmp(pa->desc_sorted, pb->desc_sorted);
}

static bool sys1_build_chat_prompt(server *s, const char *system_prompt,
                                   const char *user_text,
                                   const ds4_vision_embedding *embeddings,
                                   size_t image_count,
                                   ds4_vision_span *spans_out,
                                   ds4_tokens *out,
                                   char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    memset(out, 0, sizeof(*out));
    ds4_chat_begin(e, out);
    ds4_chat_append_think_prefix(e, out, DS4_THINK_NONE);
    if (system_prompt && system_prompt[0]) {
        ds4_chat_append_message(e, out, "system", system_prompt);
    }
    if (image_count == 0) {
        ds4_chat_append_message(e, out, "user", user_text);
    } else {
        const char *text_parts[SYS1_MAX_IMAGES + 1];
        ds4_vision_embedding emb_copy[SYS1_MAX_IMAGES];
        for (size_t i = 0; i < image_count; i++) {
            emb_copy[i] = embeddings[i];
            size_t b = (size_t)embeddings[i].token_count *
                       (size_t)ds4_engine_embd_dim(e) * sizeof(float);
            emb_copy[i].data = xmalloc(b ? b : 1);
            memcpy(emb_copy[i].data, embeddings[i].data, b);
            text_parts[i] = "";
        }
        text_parts[image_count] = user_text;
        memset(spans_out, 0, image_count * sizeof(spans_out[0]));
        if (!ds4_chat_append_multimodal_message(e, out, "user", text_parts,
                                                emb_copy, image_count,
                                                spans_out, err, errlen)) {
            for (size_t i = 0; i < image_count; i++) ds4_vision_embedding_free(&emb_copy[i]);
            ds4_tokens_free(out);
            return false;
        }
    }
    ds4_chat_append_assistant_prefix(e, out, DS4_THINK_NONE);
    return true;
}

static bool sys1_snapshot_cache_matches(const server *s, const ds4_tokens *prefix,
                                        int prefix_len) {
    if (!s || !s->sys1_prefix_valid || prefix_len <= 0) return false;
    if (s->sys1_prefix_tokens.len != prefix_len) return false;
    return memcmp(s->sys1_prefix_tokens.v, prefix->v,
                  (size_t)prefix_len * sizeof(int)) == 0;
}

static void sys1_snapshot_cache_clear(server *s) {
    if (!s) return;
    ds4_session_snapshot_free(&s->sys1_prefix_snap);
    ds4_tokens_free(&s->sys1_prefix_tokens);
    s->sys1_prefix_valid = false;
}

/* Synchronize `slot->session` to `prompt` using the 1-entry shared prefix snapshot
 * when beneficial and supported, then read `n_slot_ids` target logits. */
static bool sys1_sync_and_read_logits(server *s, server_slot *slot,
                                      const ds4_tokens *prompt,
                                      const ds4_vision_span *spans,
                                      size_t image_count,
                                      const ds4_tokens *shared_prefix,
                                      int shared_prefix_len,
                                      bool use_shared_snap,
                                      const int *slot_ids, int n_slot_ids,
                                      double *logits_out,
                                      char *err, size_t errlen) {
    const bool multimodal = image_count > 0;
    if (use_shared_snap && !multimodal && shared_prefix_len >= 16) {
        if (!sys1_snapshot_cache_matches(s, shared_prefix, shared_prefix_len)) {
            ds4_tokens pfx = { .v = shared_prefix->v, .len = shared_prefix_len, .cap = shared_prefix_len };
            if (server_session_sync(s, slot, &pfx, err, errlen) != 0) return false;
            pthread_mutex_lock(&s->inference_mu);
            uint64_t pbytes = ds4_session_payload_bytes(slot->session);
            if (pbytes > 0 && pbytes <= SYS1_PREFIX_SNAP_MAX_BYTES) {
                char snap_err[128];
                if (ds4_session_save_snapshot(slot->session, &s->sys1_prefix_snap,
                                              snap_err, sizeof(snap_err)) == 0) {
                    ds4_tokens_free(&s->sys1_prefix_tokens);
                    for (int k = 0; k < shared_prefix_len; k++) {
                        ds4_tokens_push(&s->sys1_prefix_tokens, shared_prefix->v[k]);
                    }
                    s->sys1_prefix_valid = true;
                } else {
                    sys1_snapshot_cache_clear(s);
                }
            } else {
                sys1_snapshot_cache_clear(s);
            }
            pthread_mutex_unlock(&s->inference_mu);
        }
        if (sys1_snapshot_cache_matches(s, prompt, shared_prefix_len)) {
            pthread_mutex_lock(&s->inference_mu);
            const int cur_pos = ds4_session_pos(slot->session);
            const int cur_common = ds4_session_common_prefix(slot->session, prompt);
            /* Always restore from sys1_prefix_snap when session drifted past shared_prefix
             * so sibling sub-passes see bitwise identical KV/GDN state. */
            if (!(ds4_session_checkpoint_valid(slot->session) &&
                  cur_pos == shared_prefix_len &&
                  cur_common == shared_prefix_len)) {
                char lerr[128];
                if (ds4_session_load_snapshot(slot->session, &s->sys1_prefix_snap,
                                              lerr, sizeof(lerr)) != 0) {
                    sys1_snapshot_cache_clear(s);
                }
            }
            pthread_mutex_unlock(&s->inference_mu);
        }
    } else if (!multimodal && s->sys1_prefix_valid &&
               prompt->len >= s->sys1_prefix_tokens.len &&
               ds4_tokens_starts_with(prompt, &s->sys1_prefix_tokens)) {
        pthread_mutex_lock(&s->inference_mu);
        const int cur_common = ds4_session_common_prefix(slot->session, prompt);
        if (cur_common < s->sys1_prefix_tokens.len) {
            char lerr[128];
            if (ds4_session_load_snapshot(slot->session, &s->sys1_prefix_snap,
                                          lerr, sizeof(lerr)) != 0) {
                sys1_snapshot_cache_clear(s);
            }
        }
        pthread_mutex_unlock(&s->inference_mu);
    }

    int rc = multimodal ?
        server_session_sync_multimodal(s, slot, prompt, spans, image_count, err, errlen) :
        server_session_sync(s, slot, prompt, err, errlen);
    if (rc != 0) return false;

    float fbuf[SYS1_MAX_SLOTS];
    pthread_mutex_lock(&s->inference_mu);
    int got = ds4_session_read_logits_at(slot->session, slot_ids, n_slot_ids, fbuf);
    pthread_mutex_unlock(&s->inference_mu);
    if (got != n_slot_ids) {
        if (err && errlen) snprintf(err, errlen, "failed to read logits from session");
        return false;
    }
    for (int i = 0; i < n_slot_ids; i++) logits_out[i] = (double)fbuf[i];
    return true;
}

typedef struct {
    const sys1_request *req;
    int http_code;
    char *response_body;
    char err[256];
} sys1_job_ctx;

/* Execute validated /v1/systemone request on `slot`, building exact `answers` JSON. */
static bool sys1_execute_on_slot(server *s, server_slot *slot,
                                 const sys1_request *req,
                                 buf *answers_json_out,
                                 int *input_tokens_out,
                                 int *http_code_out,
                                 char *err, size_t errlen) {
    *http_code_out = 500;
    *input_tokens_out = 0;
    memset(answers_json_out, 0, sizeof(*answers_json_out));

    if (!sys1_ensure_slots(s, err, errlen)) return false;

    for (int qi = 0; qi < req->n_questions; qi++) {
        if (req->questions[qi].n_options > s->sys1_slot_count) {
            *http_code_out = 422;
            snprintf(err, errlen, "the served tokenizer supports %d answer slots; %d were requested",
                     s->sys1_slot_count, req->questions[qi].n_options);
            return false;
        }
    }

    ds4_vision_embedding embeddings[SYS1_MAX_IMAGES];
    memset(embeddings, 0, sizeof(embeddings));
    size_t image_count = req->images.len;
    if (image_count > 0) {
        server_inference_lock(s);
        for (size_t i = 0; i < image_count; i++) {
            if (!server_encode_image(s, &req->images.v[i], &embeddings[i], err, errlen)) {
                server_inference_unlock(s);
                for (size_t k = 0; k < image_count; k++) ds4_vision_embedding_free(&embeddings[k]);
                *http_code_out = 400;
                return false;
            }
        }
        server_inference_unlock(s);
    }

    /* Plan subpasses across all questions. */
    int pass_cap = req->n_questions * 4;
    sys1_subpass *passes = xmalloc((size_t)pass_cap * sizeof(passes[0]));
    int n_passes = 0;
    int **indep_perm = xmalloc((size_t)req->n_questions * sizeof(int *));
    memset(indep_perm, 0, (size_t)req->n_questions * sizeof(int *));

    for (int qi = 0; qi < req->n_questions; qi++) {
        const sys1_question *q = &req->questions[qi];
        if (q->deterministic) continue;

        if (req->debias == SYS1_DEBIAS_INDEPENDENT &&
            q->kind == SYS1_Q_CHOICE && q->n_options >= 2) {
            sys1_sorted_opt *sopts = xmalloc((size_t)q->n_options * sizeof(sopts[0]));
            indep_perm[qi] = xmalloc((size_t)q->n_options * sizeof(int));
            for (int oi = 0; oi < q->n_options; oi++) {
                sopts[oi].orig_idx = oi;
                sopts[oi].label = q->labels[oi];
                sopts[oi].desc_sorted = q->desc_sorted_json ? q->desc_sorted_json[oi] : q->desc_json[oi];
            }
            qsort(sopts, (size_t)q->n_options, sizeof(sopts[0]), sys1_sorted_opt_cmp);
            for (int si = 0; si < q->n_options; si++) {
                int oi = sopts[si].orig_idx;
                indep_perm[qi][si] = oi;
                buf ub = {0};
                buf_puts(&ub, "{\"evidence\":");
                buf_puts(&ub, req->state_json);
                if (q->instructions_json) {
                    buf_puts(&ub, ",\"criterion\":");
                    buf_puts(&ub, q->instructions_json);
                }
                buf_puts(&ub, ",\"candidate_option\":{\"label\":");
                json_escape(&ub, q->labels[oi]);
                buf_puts(&ub, ",\"description\":");
                buf_puts(&ub, q->desc_json[oi]);
                buf_puts(&ub, "},\"options\":[{\"slot\":");
                json_escape(&ub, s->sys1_slot_labels[0]);
                buf_puts(&ub, ",\"label\":\"true\",\"description\":\"Match: this candidate option best satisfies the criterion.\"},{\"slot\":");
                json_escape(&ub, s->sys1_slot_labels[1]);
                buf_puts(&ub, ",\"label\":\"false\",\"description\":\"No match: this candidate option does not best satisfy the criterion.\"}]}");

                if (n_passes == pass_cap) {
                    pass_cap *= 2;
                    passes = xrealloc(passes, (size_t)pass_cap * sizeof(passes[0]));
                }
                sys1_subpass *sp = &passes[n_passes++];
                memset(sp, 0, sizeof(*sp));
                sp->qidx = qi;
                sp->subidx = si;
                sp->user_json = buf_take(&ub);
                sp->n_slots = 2;
                sp->slot_token_ids = xmalloc(2 * sizeof(int));
                sp->slot_token_ids[0] = s->sys1_slot_ids[0];
                sp->slot_token_ids[1] = s->sys1_slot_ids[1];
                sp->logits = xmalloc(2 * sizeof(double));
            }
            free(sopts);
            continue;
        }

        const int dirs = (req->debias != SYS1_DEBIAS_NONE && q->n_options >= 2) ? 2 : 1;
        for (int dir = 0; dir < dirs; dir++) {
            buf ub = {0};
            buf_puts(&ub, "{\"evidence\":");
            buf_puts(&ub, req->state_json);
            if (q->instructions_json) {
                buf_puts(&ub, ",\"criterion\":");
                buf_puts(&ub, q->instructions_json);
            }
            buf_puts(&ub, ",\"options\":[");
            for (int si = 0; si < q->n_options; si++) {
                int oi = (dir == 0) ? si : (q->n_options - 1 - si);
                if (si > 0) buf_putc(&ub, ',');
                buf_puts(&ub, "{\"slot\":");
                json_escape(&ub, s->sys1_slot_labels[si]);
                buf_puts(&ub, ",\"label\":");
                json_escape(&ub, q->labels[oi]);
                buf_puts(&ub, ",\"description\":");
                buf_puts(&ub, q->desc_json[oi]);
                buf_putc(&ub, '}');
            }
            buf_puts(&ub, "]}");

            if (n_passes == pass_cap) {
                pass_cap *= 2;
                passes = xrealloc(passes, (size_t)pass_cap * sizeof(passes[0]));
            }
            sys1_subpass *sp = &passes[n_passes++];
            memset(sp, 0, sizeof(*sp));
            sp->qidx = qi;
            sp->subidx = dir;
            sp->user_json = buf_take(&ub);
            sp->n_slots = q->n_options;
            sp->slot_token_ids = xmalloc((size_t)q->n_options * sizeof(int));
            for (int si = 0; si < q->n_options; si++) {
                sp->slot_token_ids[si] = s->sys1_slot_ids[si];
            }
            sp->logits = xmalloc((size_t)q->n_options * sizeof(double));
        }
    }

    /* Tokenize all prompts upfront, checking context size limit. */
    const int ctx_size = ds4_session_ctx(slot->session);
    ds4_vision_span **pass_spans = image_count ?
        xmalloc((size_t)(n_passes ? n_passes : 1) * sizeof(ds4_vision_span *)) : NULL;
    if (pass_spans) memset(pass_spans, 0, (size_t)(n_passes ? n_passes : 1) * sizeof(ds4_vision_span *));

    for (int pi = 0; pi < n_passes; pi++) {
        ds4_vision_span *spans = image_count ?
            xmalloc(image_count * sizeof(ds4_vision_span)) : NULL;
        if (pass_spans) pass_spans[pi] = spans;
        if (!sys1_build_chat_prompt(s, SYS1_SYSTEM_PROMPT, passes[pi].user_json,
                                    embeddings, image_count,
                                    spans, &passes[pi].prompt, err, errlen)) {
            *http_code_out = 400;
            goto cleanup;
        }
        if (passes[pi].prompt.len >= ctx_size) {
            *http_code_out = 400;
            snprintf(err, errlen,
                     "Prompt has %d tokens, but the configured context size is %d tokens",
                     passes[pi].prompt.len, ctx_size);
            goto cleanup;
        }
    }

    /* Longest common token prefix across all passes for snapshot reuse. */
    int common_len = n_passes > 0 ? passes[0].prompt.len : 0;
    for (int pi = 1; pi < n_passes; pi++) {
        int lim = passes[pi].prompt.len < common_len ? passes[pi].prompt.len : common_len;
        int j = 0;
        while (j < lim && passes[pi].prompt.v[j] == passes[0].prompt.v[j]) j++;
        common_len = j;
    }
    const bool use_snap = !ds4_engine_has_dflash2(s->engine) &&
                          image_count == 0 && n_passes >= 2 && common_len >= 16;

    for (int pi = 0; pi < n_passes; pi++) {
        if (!sys1_sync_and_read_logits(s, slot, &passes[pi].prompt,
                                       pass_spans ? pass_spans[pi] : NULL,
                                       image_count,
                                       &passes[0].prompt, common_len, use_snap,
                                       passes[pi].slot_token_ids, passes[pi].n_slots,
                                       passes[pi].logits, err, errlen)) {
            *http_code_out = 500;
            goto cleanup;
        }
        *input_tokens_out += passes[pi].prompt.len;
    }

    /* Reduce logits per question in exact scoring.py semantics. */
    buf_putc(answers_json_out, '{');
    int pass_cursor = 0;
    for (int qi = 0; qi < req->n_questions; qi++) {
        if (qi > 0) buf_putc(answers_json_out, ',');
        const sys1_question *q = &req->questions[qi];
        json_escape(answers_json_out, q->id);
        buf_putc(answers_json_out, ':');

        if (q->deterministic) {
            double one = 1.0;
            sys1_append_json_answer(answers_json_out, q, &one, false, 0.0);
            continue;
        }

        if (req->debias == SYS1_DEBIAS_INDEPENDENT &&
            q->kind == SYS1_Q_CHOICE && q->n_options >= 2) {
            double *scores = xmalloc((size_t)q->n_options * sizeof(double));
            double *probs = xmalloc((size_t)q->n_options * sizeof(double));
            for (int si = 0; si < q->n_options; si++) {
                const sys1_subpass *sp = &passes[pass_cursor + si];
                int oi = indep_perm[qi][si];
                scores[oi] = sp->logits[0] - sp->logits[1];
            }
            pass_cursor += q->n_options;
            if (!sys1_order_invariant_softmax((const char *const *)q->labels,
                                              scores, q->n_options, probs)) {
                free(scores);
                free(probs);
                *http_code_out = 500;
                snprintf(err, errlen, "non-finite option logits");
                goto cleanup;
            }
            sys1_append_json_answer(answers_json_out, q, probs, true, 0.0);
            free(scores);
            free(probs);
            continue;
        }

        if (req->debias != SYS1_DEBIAS_NONE && q->n_options >= 2) {
            const sys1_subpass *fwd = &passes[pass_cursor];
            const sys1_subpass *rev = &passes[pass_cursor + 1];
            pass_cursor += 2;
            double *pf = xmalloc((size_t)q->n_options * sizeof(double));
            double *pr_raw = xmalloc((size_t)q->n_options * sizeof(double));
            double *probs = xmalloc((size_t)q->n_options * sizeof(double));
            if (!sys1_softmax_double(fwd->logits, q->n_options, pf) ||
                !sys1_softmax_double(rev->logits, q->n_options, pr_raw)) {
                free(pf);
                free(pr_raw);
                free(probs);
                *http_code_out = 500;
                snprintf(err, errlen, "non-finite option logits");
                goto cleanup;
            }
            double delta = 0.0;
            for (int i = 0; i < q->n_options; i++) {
                double p_r = pr_raw[q->n_options - 1 - i];
                probs[i] = 0.5 * (pf[i] + p_r);
                double d = fabs(pf[i] - p_r);
                if (d > delta) delta = d;
            }
            sys1_append_json_answer(answers_json_out, q, probs, true, delta);
            free(pf);
            free(pr_raw);
            free(probs);
            continue;
        }

        const sys1_subpass *sp = &passes[pass_cursor++];
        double *probs = xmalloc((size_t)q->n_options * sizeof(double));
        if (!sys1_softmax_double(sp->logits, q->n_options, probs)) {
            free(probs);
            *http_code_out = 500;
            snprintf(err, errlen, "non-finite option logits");
            goto cleanup;
        }
        sys1_append_json_answer(answers_json_out, q, probs, false, 0.0);
        free(probs);
    }
    buf_putc(answers_json_out, '}');
    *http_code_out = 200;

cleanup:
    request_live_state_clear(s, slot);
    if (pass_spans) {
        for (int pi = 0; pi < n_passes; pi++) {
            if (pass_spans[pi]) {
                for (size_t i = 0; i < image_count; i++) {
                    ds4_vision_embedding_free(&pass_spans[pi][i].embedding);
                }
                free(pass_spans[pi]);
            }
        }
        free(pass_spans);
    }
    for (size_t i = 0; i < image_count; i++) ds4_vision_embedding_free(&embeddings[i]);
    for (int qi = 0; qi < req->n_questions; qi++) free(indep_perm[qi]);
    free(indep_perm);
    for (int pi = 0; pi < n_passes; pi++) {
        free(passes[pi].user_json);
        free(passes[pi].slot_token_ids);
        ds4_tokens_free(&passes[pi].prompt);
        free(passes[pi].logits);
    }
    free(passes);
    return *http_code_out == 200;
}

static void sys1_custom_job_fn(server *s, server_slot *slot, job *j) {
    sys1_job_ctx *ctx = (sys1_job_ctx *)j->custom_ud;
    buf answers = {0};
    int input_tokens = 0;
    if (sys1_execute_on_slot(s, slot, ctx->req, &answers, &input_tokens,
                             &ctx->http_code, ctx->err, sizeof(ctx->err))) {
        buf resp = {0};
        buf_puts(&resp, "{\"model\":");
        json_escape(&resp, sys1_response_model_name(s));
        buf_puts(&resp, ",\"answers\":");
        buf_puts(&resp, answers.ptr);
        buf_printf(&resp, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}\n",
                   input_tokens);
        ctx->response_body = buf_take(&resp);
    } else {
        buf_free(&answers);
    }
}

static void sys1_handle_post_systemone(server *s, int fd, const http_request *hr) {
    char req_id[48];
    sys1_make_request_id(req_id, sizeof(req_id));
    bool cors = s ? s->enable_cors : false;

    sys1_request req;
    sys1_validation_list val;
    if (!sys1_parse_request(hr->body, &req, &val)) {
        sys1_send_api_error(fd, cors, req_id, 400, "invalid JSON request",
                            "invalid_request_error", NULL);
        return;
    }
    if (req.model_requested && req.model_requested[0] &&
        !sys1_model_accepted(s, req.model_requested, false)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Model '%s' not found", req.model_requested);
        sys1_request_free(&req);
        sys1_val_free(&val);
        sys1_send_api_error(fd, cors, req_id, 404, msg,
                            "invalid_request_error", "model_not_found");
        return;
    }
    if (val.count > 0) {
        sys1_send_422(fd, cors, req_id, &val);
        sys1_request_free(&req);
        sys1_val_free(&val);
        return;
    }
    sys1_val_free(&val);

    if (req.images.len > 0 && (!s || !s->engine || !ds4_engine_has_vision(s->engine))) {
        sys1_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 400,
                            "images are not supported by this model",
                            "invalid_request_error", NULL);
        return;
    }

    /* Fast path when every question has 1 option (singleton deterministic domain):
     * works even without an attached engine or slot inference. */
    bool all_det = true;
    for (int i = 0; i < req.n_questions; i++) {
        if (!req.questions[i].deterministic) {
            all_det = false;
            break;
        }
    }
    if (all_det && (!s || !s->engine)) {
        buf resp = {0};
        buf_puts(&resp, "{\"model\":");
        json_escape(&resp, sys1_response_model_name(s));
        buf_puts(&resp, ",\"answers\":{");
        for (int i = 0; i < req.n_questions; i++) {
            if (i > 0) buf_putc(&resp, ',');
            json_escape(&resp, req.questions[i].id);
            buf_putc(&resp, ':');
            double one = 1.0;
            sys1_append_json_answer(&resp, &req.questions[i], &one, false, 0.0);
        }
        buf_puts(&resp, "},\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}\n");
        sys1_send_json(fd, cors, 200, req_id, resp.ptr);
        buf_free(&resp);
        sys1_request_free(&req);
        return;
    }

    if (!s || !s->engine || s->slot_count <= 0) {
        sys1_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 529, "server is not ready",
                            "service_unavailable", NULL);
        return;
    }

    sys1_job_ctx ctx = {0};
    ctx.req = &req;
    job j;
    memset(&j, 0, sizeof(j));
    j.fd = fd;
    request_init(&j.req, REQ_CHAT, 1);
    j.custom_fn = sys1_custom_job_fn;
    j.custom_ud = &ctx;
    pthread_mutex_init(&j.mu, NULL);
    pthread_cond_init(&j.cv, NULL);

    set_client_socket_nonblocking(fd);
    if (!enqueue(s, &j)) {
        pthread_cond_destroy(&j.cv);
        pthread_mutex_destroy(&j.mu);
        request_free(&j.req);
        sys1_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 529, "server shutting down",
                            "service_unavailable", NULL);
        return;
    }
    wait_for_job_or_disconnect(s, &j);
    pthread_cond_destroy(&j.cv);
    pthread_mutex_destroy(&j.mu);
    request_free(&j.req);

    if (!job_cancelled(&j)) {
        if (ctx.http_code == 200 && ctx.response_body) {
            sys1_send_json(fd, cors, 200, req_id, ctx.response_body);
        } else {
            int code = ctx.http_code >= 400 ? ctx.http_code : 500;
            if (code == 503) code = 529;
            sys1_send_api_error(fd, cors, req_id, code,
                                ctx.err[0] ? ctx.err : "systemone inference failed",
                                code >= 500 ? "server_error" : "invalid_request_error",
                                NULL);
        }
    }
    free(ctx.response_body);
    sys1_request_free(&req);
}

/* =========================================================================
 * Clairic Typed Value Extraction (/v1/clairic & /v1/extract)
 * ========================================================================= */

typedef enum {
    CLAIRIC_TEXT = 0,
    CLAIRIC_NUMBER,
    CLAIRIC_DATE,
    CLAIRIC_TIME,
    CLAIRIC_DATETIME,
    CLAIRIC_DURATION,
    CLAIRIC_LIST,
    CLAIRIC_ESTIMATE,
    CLAIRIC_FORECAST,
} clairic_ftype;

typedef struct {
    char *name;
    clairic_ftype type;
    char *instructions;
    clairic_ftype list_items;
    bool integer;
    int decimals; /* -1 = unspecified */
    char *unit;
    double null_threshold;
    double est_min;
    double est_max;
    bool est_log_scale;
    int horizon;
} clairic_field;

typedef struct {
    char *model_requested;
    char *state;
    char *reference_date;
    bool include_quantiles;
    bool return_state_text;
    clairic_field *fields;
    int n_fields;
    server_image_inputs images;
    char (*image_markers)[SERVER_IMAGE_MARKER_BYTES];
    char *images_error;
} clairic_request;

static void clairic_request_free(clairic_request *r) {
    if (!r) return;
    free(r->model_requested);
    free(r->state);
    free(r->reference_date);
    for (int i = 0; i < r->n_fields; i++) {
        free(r->fields[i].name);
        free(r->fields[i].instructions);
        free(r->fields[i].unit);
    }
    free(r->fields);
    server_image_inputs_free(&r->images);
    free(r->image_markers);
    free(r->images_error);
    memset(r, 0, sizeof(*r));
}

static bool clairic_valid_field_name(const char *s) {
    if (!s || !s[0]) return false;
    size_t n = strlen(s);
    if (n > 64) return false;
    unsigned char c0 = (unsigned char)s[0];
    if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
        return false;
    }
    for (size_t i = 1; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-')) {
            return false;
        }
    }
    return true;
}

static bool clairic_parse_ftype(const char *s, clairic_ftype *out) {
    if (!s) return false;
    if (!strcmp(s, "text")) { *out = CLAIRIC_TEXT; return true; }
    if (!strcmp(s, "number")) { *out = CLAIRIC_NUMBER; return true; }
    if (!strcmp(s, "date")) { *out = CLAIRIC_DATE; return true; }
    if (!strcmp(s, "time")) { *out = CLAIRIC_TIME; return true; }
    if (!strcmp(s, "datetime")) { *out = CLAIRIC_DATETIME; return true; }
    if (!strcmp(s, "duration")) { *out = CLAIRIC_DURATION; return true; }
    if (!strcmp(s, "list")) { *out = CLAIRIC_LIST; return true; }
    if (!strcmp(s, "estimate")) { *out = CLAIRIC_ESTIMATE; return true; }
    if (!strcmp(s, "forecast")) { *out = CLAIRIC_FORECAST; return true; }
    return false;
}

static const char *clairic_ftype_name(clairic_ftype t) {
    switch (t) {
    case CLAIRIC_TEXT: return "text";
    case CLAIRIC_NUMBER: return "number";
    case CLAIRIC_DATE: return "date";
    case CLAIRIC_TIME: return "time";
    case CLAIRIC_DATETIME: return "datetime";
    case CLAIRIC_DURATION: return "duration";
    case CLAIRIC_LIST: return "list";
    case CLAIRIC_ESTIMATE: return "estimate";
    case CLAIRIC_FORECAST: return "forecast";
    }
    return "text";
}

/* UTF-8 Unicode code-point span & occurrence search helpers matching
 * systemone.ts::sliceCodePoints ([...state].slice(start, end)) and clairic.py. */
static size_t clairic_utf8_char_bytes(const char *s, size_t byte_off, size_t len) {
    if (byte_off >= len) return 0;
    unsigned char b = (unsigned char)s[byte_off];
    if (b < 0x80u) return 1;
    if ((b & 0xe0u) == 0xc0u && byte_off + 1 < len) return 2;
    if ((b & 0xf0u) == 0xe0u && byte_off + 2 < len) return 3;
    if ((b & 0xf8u) == 0xf0u && byte_off + 3 < len) return 4;
    return 1;
}

static int clairic_byte_to_cp(const char *s, size_t byte_off) {
    int cp = 0;
    size_t i = 0;
    while (i < byte_off && s[i]) {
        size_t adv = clairic_utf8_char_bytes(s, i, byte_off);
        i += adv ? adv : 1;
        cp++;
    }
    return cp;
}

/* Decode one UTF-8 codepoint starting at s[*pos], advancing *pos. */
static uint32_t clairic_utf8_next(const char *s, size_t len, size_t *pos) {
    if (*pos >= len) return 0;
    unsigned char b0 = (unsigned char)s[*pos];
    if (b0 < 0x80u) {
        (*pos)++;
        return b0;
    }
    if ((b0 & 0xe0u) == 0xc0u && *pos + 1 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x1fu) << 6) |
                      ((uint32_t)((unsigned char)s[*pos + 1] & 0x3fu));
        *pos += 2;
        return cp;
    }
    if ((b0 & 0xf0u) == 0xe0u && *pos + 2 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x0fu) << 12) |
                      ((uint32_t)((unsigned char)s[*pos + 1] & 0x3fu) << 6) |
                      ((uint32_t)((unsigned char)s[*pos + 2] & 0x3fu));
        *pos += 3;
        return cp;
    }
    if ((b0 & 0xf8u) == 0xf0u && *pos + 3 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                      ((uint32_t)((unsigned char)s[*pos + 1] & 0x3fu) << 12) |
                      ((uint32_t)((unsigned char)s[*pos + 2] & 0x3fu) << 6) |
                      ((uint32_t)((unsigned char)s[*pos + 3] & 0x3fu));
        *pos += 4;
        return cp;
    }
    (*pos)++;
    return b0;
}

typedef struct {
    size_t byte_lo;
    size_t byte_hi;
    int cp_lo;
    int cp_hi;
} clairic_span;

static bool clairic_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* Match `needle` inside `haystack` with optional whitespace normalization and ASCII case folding. */
static int clairic_find_all_occurrences(const char *haystack, const char *needle,
                                        clairic_span **out_spans) {
    *out_spans = NULL;
    if (!haystack || !haystack[0] || !needle || !needle[0]) return 0;
    size_t hlen = strlen(haystack);
    size_t nlen = strlen(needle);
    int cap = 8, count = 0;
    clairic_span *spans = xmalloc((size_t)cap * sizeof(spans[0]));

    /* 1. Exact substring pass. */
    size_t pos = 0;
    while (pos + nlen <= hlen) {
        const char *hit = strstr(haystack + pos, needle);
        if (!hit) break;
        size_t lo = (size_t)(hit - haystack);
        size_t hi = lo + nlen;
        if (count == cap) {
            cap *= 2;
            spans = xrealloc(spans, (size_t)cap * sizeof(spans[0]));
        }
        spans[count].byte_lo = lo;
        spans[count].byte_hi = hi;
        spans[count].cp_lo = clairic_byte_to_cp(haystack, lo);
        spans[count].cp_hi = clairic_byte_to_cp(haystack, hi);
        count++;
        pos = hi;
    }
    if (count > 0) {
        *out_spans = spans;
        return count;
    }

    /* 2. Whitespace-collapsed (mode 0 = exact case, mode 1 = ASCII case-insensitive). */
    for (int mode = 0; mode < 2 && count == 0; mode++) {
        size_t start_pos = 0;
        while (start_pos < nlen && clairic_ascii_ws(needle[start_pos])) start_pos++;
        size_t end_pos = nlen;
        while (end_pos > start_pos && clairic_ascii_ws(needle[end_pos - 1])) end_pos--;
        if (start_pos >= end_pos) break;

        for (size_t hi_start = 0; hi_start < hlen; ) {
            if (clairic_ascii_ws(haystack[hi_start])) {
                hi_start++;
                continue;
            }
            size_t hp = hi_start;
            size_t np = start_pos;
            bool ok = true;
            while (np < end_pos) {
                if (clairic_ascii_ws(needle[np])) {
                    while (np < end_pos && clairic_ascii_ws(needle[np])) np++;
                    if (hp >= hlen || !clairic_ascii_ws(haystack[hp])) {
                        ok = false;
                        break;
                    }
                    while (hp < hlen && clairic_ascii_ws(haystack[hp])) hp++;
                } else {
                    if (hp >= hlen) {
                        ok = false;
                        break;
                    }
                    unsigned char a = (unsigned char)haystack[hp];
                    unsigned char b = (unsigned char)needle[np];
                    if (mode == 1 && a < 128 && b < 128) {
                        a = (unsigned char)tolower(a);
                        b = (unsigned char)tolower(b);
                    }
                    if (a != b) {
                        ok = false;
                        break;
                    }
                    hp++;
                    np++;
                }
            }
            if (ok && np == end_pos) {
                if (count == cap) {
                    cap *= 2;
                    spans = xrealloc(spans, (size_t)cap * sizeof(spans[0]));
                }
                spans[count].byte_lo = hi_start;
                spans[count].byte_hi = hp;
                spans[count].cp_lo = clairic_byte_to_cp(haystack, hi_start);
                spans[count].cp_hi = clairic_byte_to_cp(haystack, hp);
                count++;
                hi_start = hp;
            } else {
                size_t adv = clairic_utf8_char_bytes(haystack, hi_start, hlen);
                hi_start += adv ? adv : 1;
            }
        }
    }

    if (count == 0) {
        free(spans);
        spans = NULL;
    }
    *out_spans = spans;
    return count;
}

static char *clairic_snippet(const char *state, size_t lo, size_t hi, int window_cps) {
    size_t slen = strlen(state);
    /* Back up window_cps codepoints from lo safely on UTF-8 boundaries. */
    size_t left = lo;
    int taken = 0;
    while (left > 0 && taken < window_cps) {
        left--;
        while (left > 0 && ((unsigned char)state[left] & 0xc0u) == 0x80u) left--;
        taken++;
    }
    size_t right = hi;
    taken = 0;
    while (right < slen && taken < window_cps) {
        (void)clairic_utf8_next(state, slen, &right);
        taken++;
    }
    buf b = {0};
    if (left > 0) buf_puts(&b, "...");
    buf_append(&b, state + left, lo - left);
    buf_puts(&b, ">>>");
    buf_append(&b, state + lo, hi - lo);
    buf_puts(&b, "<<<");
    buf_append(&b, state + hi, right - hi);
    if (right < slen) buf_puts(&b, "...");
    return buf_take(&b);
}

/* Parse numeric strings including commas and currency symbols ("$1,250.50" -> 1250.5). */
static bool clairic_normalize_number(const char *raw_json, const clairic_field *f,
                                     double *num_out, bool *is_null_out) {
    *is_null_out = false;
    *num_out = 0.0;
    if (!raw_json) {
        *is_null_out = true;
        return true;
    }
    const char *p = raw_json;
    json_ws(&p);
    if (!strcmp(p, "null")) {
        *is_null_out = true;
        return true;
    }
    if (!strcmp(p, "true") || !strcmp(p, "false")) return false;
    double val = 0.0;
    if (*p == '"') {
        char *s = NULL;
        if (!json_string(&p, &s)) return false;
        buf cleaned = {0};
        for (size_t i = 0; s[i];) {
            size_t prev = i;
            uint32_t cp = clairic_utf8_next(s, strlen(s), &i);
            /* Strip whitespace, commas, and common currency signs ($ € £ ¥). */
            if (cp == ',' || cp == '$' || cp == 0x20ACu || cp == 0x00A3u ||
                cp == 0x00A5u || cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
                continue;
            }
            buf_append(&cleaned, s + prev, i - prev);
        }
        free(s);
        if (!cleaned.ptr || !cleaned.ptr[0]) {
            buf_free(&cleaned);
            return false;
        }
        char *end = NULL;
        val = strtod(cleaned.ptr, &end);
        bool ok = end != cleaned.ptr && *end == '\0' && isfinite(val);
        buf_free(&cleaned);
        if (!ok) return false;
    } else {
        if (!json_number(&p, &val) || !isfinite(val)) return false;
    }

    if (f->integer || f->decimals == 0) {
        val = round(val);
    } else if (f->decimals > 0 && f->decimals <= 12) {
        double scale = pow(10.0, (double)f->decimals);
        val = round(val * scale) / scale;
    }
    if (val == -0.0) val = 0.0;
    *num_out = val;
    return true;
}

static void clairic_append_number_json(buf *out, double v, const clairic_field *f) {
    if ((f->integer || f->decimals == 0) &&
        fabs(v) <= 9007199254740991.0 && floor(v) == v) {
        buf_printf(out, "%.0f", v == 0.0 ? 0.0 : v);
    } else if (floor(v) == v && fabs(v) < 1e15) {
        buf_printf(out, "%.0f", v == 0.0 ? 0.0 : v);
    } else {
        buf_printf(out, "%.15g", v);
    }
}

static void clairic_bucket_edges(double lo, double hi, bool log_scale,
                                 int count, double *edges_out) {
    if (log_scale) {
        double a = log(lo), b = log(hi);
        for (int i = 0; i <= count; i++) {
            edges_out[i] = exp(a + (b - a) * (double)i / (double)count);
        }
    } else {
        for (int i = 0; i <= count; i++) {
            edges_out[i] = lo + (hi - lo) * (double)i / (double)count;
        }
    }
}

static double clairic_cdf_quantile(const double *edges, const double *probs,
                                   int n_buckets, bool log_scale, double q) {
    double p_below = probs[0];
    double p_above = probs[n_buckets + 1];
    if (q <= p_below) return edges[0];
    if (q >= 1.0 - p_above) return edges[n_buckets];
    double cdf = p_below;
    for (int i = 0; i < n_buckets; i++) {
        double p = probs[i + 1];
        if (cdf + p >= q && p > 0.0) {
            double frac = (q - cdf) / p;
            double a = edges[i], b = edges[i + 1];
            if (log_scale) return exp(log(a) + frac * (log(b) - log(a)));
            return a + frac * (b - a);
        }
        cdf += p;
    }
    return edges[n_buckets];
}

/* Extract outermost balanced `{...}` object from model output, ignoring
 * any surrounding markdown fences or whitespace. */
static char *clairic_extract_json_object(const char *text) {
    if (!text) return NULL;
    const char *p = text;
    while (*p && *p != '{') p++;
    if (*p != '{') return NULL;
    const char *start = p;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') depth++;
            else if (c == '}') {
                depth--;
                if (depth == 0) {
                    p++;
                    size_t len = (size_t)(p - start);
                    return xstrndup(start, len);
                }
            }
        }
        p++;
    }
    return NULL;
}

static bool clairic_json_complete(const char *text) {
    if (!text) return false;
    const char *p = text;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!strncmp(p, "```", 3)) {
        while (*p && *p != '{') p++;
    }
    if (*p != '{') return false;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') depth++;
            else if (c == '}') {
                depth--;
                if (depth == 0) return true;
            }
        }
        p++;
    }
    return false;
}

/* Parse key->raw_json top-level map from a JSON object string. */
static bool clairic_parse_kv_map(const char *json_obj, sys1_kv_pair **out_pairs, int *out_n) {
    *out_pairs = NULL;
    *out_n = 0;
    if (!json_obj) return false;
    const char *p = json_obj;
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    json_ws(&p);
    if (*p == '}') return true;
    int cap = 8, len = 0;
    sys1_kv_pair *pairs = xmalloc((size_t)cap * sizeof(pairs[0]));
    for (;;) {
        char *k = NULL, *v = NULL;
        if (!json_string(&p, &k)) goto fail;
        json_ws(&p);
        if (*p != ':') {
            free(k);
            goto fail;
        }
        p++;
        if (!json_raw_value(&p, &v)) {
            free(k);
            goto fail;
        }
        int idx = -1;
        for (int i = 0; i < len; i++) {
            if (!strcmp(pairs[i].k, k)) {
                idx = i;
                break;
            }
        }
        if (idx >= 0) {
            free(k);
            free(pairs[idx].v);
            pairs[idx].v = v;
        } else {
            if (len == cap) {
                cap *= 2;
                pairs = xrealloc(pairs, (size_t)cap * sizeof(pairs[0]));
            }
            pairs[len].k = k;
            pairs[len].v = v;
            len++;
        }
        json_ws(&p);
        if (*p == '}') break;
        if (*p != ',') goto fail;
        p++;
    }
    *out_pairs = pairs;
    *out_n = len;
    return true;
fail:
    for (int i = 0; i < len; i++) {
        free(pairs[i].k);
        free(pairs[i].v);
    }
    free(pairs);
    return false;
}

static const char *clairic_find_kv(const sys1_kv_pair *pairs, int n, const char *k) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(pairs[i].k, k)) return pairs[i].v;
    }
    return NULL;
}

static void clairic_free_kv(sys1_kv_pair *pairs, int n) {
    for (int i = 0; i < n; i++) {
        free(pairs[i].k);
        free(pairs[i].v);
    }
    free(pairs);
}

static bool clairic_parse_one_field(const char *fname, const char **p,
                                    clairic_field *out, sys1_validation_list *val) {
    memset(out, 0, sizeof(*out));
    out->name = xstrdup(fname);
    out->decimals = -1;
    out->null_threshold = 0.5;
    out->list_items = CLAIRIC_TEXT;
    out->horizon = 1;

    json_ws(p);
    if (**p != '{') {
        if (!json_skip_value(p)) return false;
        sys1_val_add(val, "fields", fname, NULL, "field spec must be an object", "model_type");
        return true;
    }
    (*p)++;
    json_ws(p);

    char *type_str = NULL;
    char *items_str = NULL;
    char *scale_str = NULL;
    bool has_type = false, bad_type = false;
    bool bad_instr = false;
    bool has_min = false, bad_min = false;
    bool has_max = false, bad_max = false;
    bool bad_thresh = false;
    bool bad_items = false;
    bool bad_scale = false;
    bool bad_horizon = false;
    double est_min = 0.0, est_max = 0.0, horizon_d = 1.0;

    if (**p != '}') {
        for (;;) {
            char *k = NULL;
            if (!json_string(p, &k)) goto fail;
            json_ws(p);
            if (**p != ':') {
                free(k);
                goto fail;
            }
            (*p)++;
            json_ws(p);
            if (!strcmp(k, "type")) {
                has_type = true;
                if (**p == '"') {
                    if (!json_string_replace(p, &type_str)) {
                        free(k);
                        goto fail;
                    }
                    bad_type = false;
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                    bad_type = true;
                }
            } else if (!strcmp(k, "instructions") || !strcmp(k, "description")) {
                if (**p == 'n' && json_lit(p, "null")) {
                    /* keep existing instructions if set by instructions over description */
                } else if (**p == '"') {
                    char *s = NULL;
                    if (!json_string(p, &s)) {
                        free(k);
                        goto fail;
                    }
                    if (!strcmp(k, "instructions") || !out->instructions) {
                        free(out->instructions);
                        out->instructions = s;
                    } else {
                        free(s);
                    }
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                    bad_instr = true;
                }
            } else if (!strcmp(k, "null_threshold")) {
                if (**p == 't' || **p == 'f' ||
                    !json_number(p, &out->null_threshold) ||
                    !isfinite(out->null_threshold) ||
                    out->null_threshold < 0.0 || out->null_threshold > 1.0) {
                    if (**p == 't' || **p == 'f' || **p == '"' || **p == '{' || **p == '[') {
                        if (!json_skip_value(p)) {
                            free(k);
                            goto fail;
                        }
                    }
                    bad_thresh = true;
                } else {
                    bad_thresh = false;
                }
            } else if (!strcmp(k, "items")) {
                if (**p == '"') {
                    if (!json_string_replace(p, &items_str)) {
                        free(k);
                        goto fail;
                    }
                    bad_items = false;
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                    bad_items = true;
                }
            } else if (!strcmp(k, "integer")) {
                if (!json_bool(p, &out->integer)) {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                }
            } else if (!strcmp(k, "decimals")) {
                if (!json_int(p, &out->decimals)) {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                }
            } else if (!strcmp(k, "unit")) {
                if (**p == '"') {
                    if (!json_string_replace(p, &out->unit)) {
                        free(k);
                        goto fail;
                    }
                } else if (!json_skip_value(p)) {
                    free(k);
                    goto fail;
                }
            } else if (!strcmp(k, "min")) {
                has_min = true;
                if (**p == 't' || **p == 'f' || !json_number(p, &est_min) || !isfinite(est_min)) {
                    if (**p == 't' || **p == 'f' || **p == '"' || **p == '{' || **p == '[') {
                        if (!json_skip_value(p)) {
                            free(k);
                            goto fail;
                        }
                    }
                    bad_min = true;
                } else {
                    bad_min = false;
                }
            } else if (!strcmp(k, "max")) {
                has_max = true;
                if (**p == 't' || **p == 'f' || !json_number(p, &est_max) || !isfinite(est_max)) {
                    if (**p == 't' || **p == 'f' || **p == '"' || **p == '{' || **p == '[') {
                        if (!json_skip_value(p)) {
                            free(k);
                            goto fail;
                        }
                    }
                    bad_max = true;
                } else {
                    bad_max = false;
                }
            } else if (!strcmp(k, "scale")) {
                if (**p == '"') {
                    if (!json_string_replace(p, &scale_str)) {
                        free(k);
                        goto fail;
                    }
                    bad_scale = false;
                } else {
                    if (!json_skip_value(p)) {
                        free(k);
                        goto fail;
                    }
                    bad_scale = true;
                }
            } else if (!strcmp(k, "horizon")) {
                if (**p == 't' || **p == 'f' || !json_number(p, &horizon_d) ||
                    !isfinite(horizon_d) || floor(horizon_d) != horizon_d ||
                    horizon_d < 1.0 || horizon_d > 64.0) {
                    if (**p == 't' || **p == 'f' || **p == '"' || **p == '{' || **p == '[') {
                        if (!json_skip_value(p)) {
                            free(k);
                            goto fail;
                        }
                    }
                    bad_horizon = true;
                } else {
                    bad_horizon = false;
                    out->horizon = (int)horizon_d;
                }
            } else if (!json_skip_value(p)) {
                free(k);
                goto fail;
            }
            free(k);
            json_ws(p);
            if (**p == '}') {
                (*p)++;
                break;
            }
            if (**p != ',') goto fail;
            (*p)++;
        }
    } else {
        (*p)++;
    }

    if (bad_instr) {
        sys1_val_add(val, "fields", fname, "instructions", "instructions must be a string", NULL);
    }
    clairic_ftype ftype = CLAIRIC_TEXT;
    if (!has_type || bad_type || !clairic_parse_ftype(type_str, &ftype)) {
        sys1_val_add(val, "fields", fname, "type",
                     "type must be text|number|date|time|datetime|duration|list|estimate|forecast", NULL);
        free(type_str);
        free(items_str);
        free(scale_str);
        return true;
    }
    out->type = ftype;
    if (bad_thresh) {
        sys1_val_add(val, "fields", fname, "null_threshold",
                     "null_threshold must be a number in [0, 1]", NULL);
    }
    if (ftype == CLAIRIC_LIST && (bad_items || (items_str && strcmp(items_str, "text") &&
                                                strcmp(items_str, "number") &&
                                                strcmp(items_str, "date")))) {
        sys1_val_add(val, "fields", fname, "items", "list items must be text, number, or date", NULL);
    } else if (ftype == CLAIRIC_LIST && items_str) {
        (void)clairic_parse_ftype(items_str, &out->list_items);
    }
    if (ftype == CLAIRIC_ESTIMATE || ftype == CLAIRIC_FORECAST) {
        if (!has_min || !has_max || bad_min || bad_max || est_min >= est_max) {
            sys1_val_add(val, "fields", fname, NULL,
                         "estimate/forecast requires finite min < max bounds", NULL);
        } else {
            out->est_min = est_min;
            out->est_max = est_max;
        }
        if (bad_scale || (scale_str && strcmp(scale_str, "linear") && strcmp(scale_str, "log"))) {
            sys1_val_add(val, "fields", fname, "scale", "scale must be linear or log", NULL);
        } else if (scale_str && !strcmp(scale_str, "log")) {
            out->est_log_scale = true;
            if (has_min && !bad_min && est_min <= 0.0) {
                sys1_val_add(val, "fields", fname, "min", "log scale requires min > 0", NULL);
            }
        }
        if (ftype == CLAIRIC_FORECAST && bad_horizon) {
            sys1_val_add(val, "fields", fname, "horizon",
                         "forecast horizon must be an integer in [1, 64]", NULL);
        }
    }

    free(type_str);
    free(items_str);
    free(scale_str);
    return true;
fail:
    free(type_str);
    free(items_str);
    free(scale_str);
    free(out->name);
    free(out->instructions);
    free(out->unit);
    memset(out, 0, sizeof(*out));
    return false;
}

static bool clairic_parse_request(const char *body, clairic_request *out,
                                  sys1_validation_list *val) {
    memset(out, 0, sizeof(*out));
    sys1_val_init(val);
    if (!body) return false;
    const char *p = body;
    json_ws(&p);
    if (*p != '{') {
        if (!json_skip_value(&p)) return false;
        json_ws(&p);
        if (*p != '\0') return false;
        sys1_val_add(val, NULL, NULL, NULL, "body must be a JSON object", "model_type");
        return true;
    }
    p++;
    json_ws(&p);

    bool has_state = false, bad_state = false;
    bool has_fields = false, bad_fields = false, fields_empty = false;
    bool bad_model = false, bad_ref = false, bad_options = false;

    if (*p != '}') {
        for (;;) {
            char *k = NULL;
            if (!json_string(&p, &k)) goto parse_fail;
            json_ws(&p);
            if (*p != ':') {
                free(k);
                goto parse_fail;
            }
            p++;
            json_ws(&p);
            if (!strcmp(k, "model")) {
                if (*p == 'n' && json_lit(&p, "null")) {
                    free(out->model_requested);
                    out->model_requested = NULL;
                } else if (*p == '"') {
                    if (!json_string_replace(&p, &out->model_requested)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_model = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_model = true;
                }
            } else if (!strcmp(k, "state")) {
                has_state = true;
                if (*p == '"') {
                    if (!json_string_replace(&p, &out->state)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_state = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_state = true;
                }
            } else if (!strcmp(k, "reference_date")) {
                if (*p == 'n' && json_lit(&p, "null")) {
                    free(out->reference_date);
                    out->reference_date = NULL;
                } else if (*p == '"') {
                    if (!json_string_replace(&p, &out->reference_date)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_ref = false;
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_ref = true;
                }
            } else if (!strcmp(k, "options")) {
                if (*p == 'n' && json_lit(&p, "null")) {
                    out->include_quantiles = false;
                    out->return_state_text = false;
                } else if (*p == '{') {
                    p++;
                    json_ws(&p);
                    if (*p != '}') {
                        for (;;) {
                            char *ok_k = NULL;
                            if (!json_string(&p, &ok_k)) {
                                free(k);
                                goto parse_fail;
                            }
                            json_ws(&p);
                            if (*p != ':') {
                                free(ok_k);
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                            if (!strcmp(ok_k, "include_quantiles")) {
                                bool b = false;
                                if (json_bool(&p, &b)) out->include_quantiles = b;
                                else if (!json_skip_value(&p)) {
                                    free(ok_k);
                                    free(k);
                                    goto parse_fail;
                                }
                            } else if (!strcmp(ok_k, "return_state_text")) {
                                bool b = false;
                                if (json_bool(&p, &b)) out->return_state_text = b;
                                else if (!json_skip_value(&p)) {
                                    free(ok_k);
                                    free(k);
                                    goto parse_fail;
                                }
                            } else if (!json_skip_value(&p)) {
                                free(ok_k);
                                free(k);
                                goto parse_fail;
                            }
                            free(ok_k);
                            json_ws(&p);
                            if (*p == '}') {
                                p++;
                                break;
                            }
                            if (*p != ',') {
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                        }
                    } else {
                        p++;
                    }
                } else {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_options = true;
                }
            } else if (!strcmp(k, "images")) {
                server_image_inputs_free(&out->images);
                free(out->image_markers);
                out->image_markers = NULL;
                free(out->images_error);
                out->images_error = NULL;
                if (!sys1_parse_images_array(&p, &out->images, &out->image_markers,
                                             &out->images_error, false)) {
                    free(k);
                    goto parse_fail;
                }
            } else if (!strcmp(k, "fields")) {
                has_fields = true;
                for (int i = 0; i < out->n_fields; i++) {
                    free(out->fields[i].name);
                    free(out->fields[i].instructions);
                    free(out->fields[i].unit);
                }
                free(out->fields);
                out->fields = NULL;
                out->n_fields = 0;
                bad_fields = false;
                fields_empty = false;
                if (*p != '{') {
                    if (!json_skip_value(&p)) {
                        free(k);
                        goto parse_fail;
                    }
                    bad_fields = true;
                } else {
                    p++;
                    json_ws(&p);
                    if (*p == '}') {
                        p++;
                        fields_empty = true;
                    } else {
                        int fcap = 4;
                        out->fields = xmalloc((size_t)fcap * sizeof(out->fields[0]));
                        for (;;) {
                            char *fname = NULL;
                            if (!json_string(&p, &fname)) {
                                free(k);
                                goto parse_fail;
                            }
                            json_ws(&p);
                            if (*p != ':') {
                                free(fname);
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                            if (!clairic_valid_field_name(fname)) {
                                sys1_val_add(val, "fields", fname, NULL,
                                             "field name must match ^[A-Za-z_][A-Za-z0-9_.-]{0,63}$", NULL);
                                if (!json_skip_value(&p)) {
                                    free(fname);
                                    free(k);
                                    goto parse_fail;
                                }
                            } else {
                                clairic_field cf;
                                if (!clairic_parse_one_field(fname, &p, &cf, val)) {
                                    free(fname);
                                    free(k);
                                    goto parse_fail;
                                }
                                if (out->n_fields == fcap) {
                                    fcap *= 2;
                                    out->fields = xrealloc(out->fields,
                                        (size_t)fcap * sizeof(out->fields[0]));
                                }
                                out->fields[out->n_fields++] = cf;
                            }
                            free(fname);
                            json_ws(&p);
                            if (*p == '}') {
                                p++;
                                break;
                            }
                            if (*p != ',') {
                                free(k);
                                goto parse_fail;
                            }
                            p++;
                        }
                    }
                }
            } else if (!json_skip_value(&p)) {
                free(k);
                goto parse_fail;
            }
            free(k);
            json_ws(&p);
            if (*p == '}') {
                p++;
                break;
            }
            if (*p != ',') goto parse_fail;
            p++;
        }
    } else {
        p++;
    }
    json_ws(&p);
    if (*p != '\0') goto parse_fail;

    if (bad_model) sys1_val_add(val, "model", NULL, NULL, "model must be a string", NULL);
    if (bad_ref) sys1_val_add(val, "reference_date", NULL, NULL, "reference_date must be a string", NULL);
    if (bad_options) sys1_val_add(val, "options", NULL, NULL, "options must be an object", NULL);
    if (out->images_error) sys1_val_add(val, "images", NULL, NULL, out->images_error, NULL);

    if (!has_state) {
        if (out->images.len > 0) out->state = xstrdup("");
        else sys1_val_add(val, "state", NULL, NULL, "field required", "missing");
    } else if (bad_state) {
        sys1_val_add(val, "state", NULL, NULL, "state must be a string", NULL);
    } else if ((!out->state || !out->state[0]) && out->images.len == 0) {
        sys1_val_add(val, "state", NULL, NULL, "state must be non-empty when images are absent", NULL);
    }

    if (!has_fields) {
        sys1_val_add(val, "fields", NULL, NULL, "field required", "missing");
    } else if (bad_fields || fields_empty) {
        sys1_val_add(val, "fields", NULL, NULL, "fields must be a nonempty object", NULL);
    }

    return true;
parse_fail:
    clairic_request_free(out);
    sys1_val_free(val);
    return false;
}

static bool clairic_run_greedy_json(server *s, server_slot *slot, job *j,
                                    const char *sys_prompt, const char *user_prompt,
                                    const ds4_vision_embedding *embeddings,
                                    size_t image_count,
                                    int max_tokens,
                                    char **json_obj_out,
                                    int *in_tok_out, int *out_tok_out,
                                    char *err, size_t errlen) {
    *json_obj_out = NULL;
    *in_tok_out = 0;
    *out_tok_out = 0;

    ds4_vision_span *spans = image_count ?
        xmalloc(image_count * sizeof(ds4_vision_span)) : NULL;
    ds4_tokens prompt = {0};
    if (!sys1_build_chat_prompt(s, sys_prompt, user_prompt,
                                embeddings, image_count,
                                spans, &prompt, err, errlen)) {
        free(spans);
        return false;
    }

    if (prompt.len >= ds4_session_ctx(slot->session)) {
        snprintf(err, errlen, "Prompt has %d tokens, exceeding context size %d",
                 prompt.len, ds4_session_ctx(slot->session));
        if (spans) {
            for (size_t i = 0; i < image_count; i++) ds4_vision_embedding_free(&spans[i].embedding);
            free(spans);
        }
        ds4_tokens_free(&prompt);
        return false;
    }

    int rc = image_count > 0 ?
        server_session_sync_multimodal(s, slot, &prompt, spans, image_count, err, errlen) :
        server_session_sync(s, slot, &prompt, err, errlen);
    *in_tok_out = prompt.len;
    if (spans) {
        for (size_t i = 0; i < image_count; i++) ds4_vision_embedding_free(&spans[i].embedding);
        free(spans);
    }
    ds4_tokens_free(&prompt);
    if (rc != 0) return false;

    buf text = {0};
    int completion = 0;
    const int eos_token = ds4_token_eos(s->engine);
    ds4_session_begin_sampling(slot->session, 0.0f);
    server_generation_enter(s);
    while (!g_stop_requested && !job_cancelled(j) && completion < max_tokens &&
           ds4_session_pos(slot->session) < ds4_session_ctx(slot->session)) {
        int token = ds4_session_argmax(slot->session);
        if (token < 0 || token == eos_token ||
            ds4_token_is_stop_for_think_mode(s->engine, token, DS4_THINK_NONE)) {
            break;
        }
        if (server_eval_token(s, slot, token, err, errlen) != 0) {
            server_generation_leave(s);
            buf_free(&text);
            return false;
        }
        ds4_session_note_output(slot->session, token);
        completion++;
        size_t plen = 0;
        char *piece = ds4_token_text(s->engine, token, &plen);
        if (piece && plen) buf_append(&text, piece, plen);
        free(piece);
        if (clairic_json_complete(text.ptr)) break;
    }
    server_generation_leave(s);
    *out_tok_out = completion;
    request_live_state_clear(s, slot);

    *json_obj_out = clairic_extract_json_object(text.ptr);
    buf_free(&text);
    if (!*json_obj_out) {
        snprintf(err, errlen, "extractor produced invalid or incomplete JSON");
        return false;
    }
    return true;
}

typedef struct {
    const clairic_request *req;
    int http_code;
    char *response_body;
    char err[256];
} clairic_job_ctx;

/* Parse a JSON string field in SystemOne response `answers` by calling sys1_execute_on_slot. */
static bool clairic_run_sys1_helper(server *s, server_slot *slot,
                                    const char *req_json,
                                    sys1_kv_pair **pairs_out, int *npairs_out,
                                    int *in_tok_accum,
                                    char *err, size_t errlen) {
    *pairs_out = NULL;
    *npairs_out = 0;
    sys1_request sreq;
    sys1_validation_list val;
    if (!sys1_parse_request(req_json, &sreq, &val) || val.count > 0) {
        sys1_request_free(&sreq);
        sys1_val_free(&val);
        snprintf(err, errlen, "internal clairic->systemone request error");
        return false;
    }
    sys1_val_free(&val);
    buf ans_buf = {0};
    int in_tok = 0, code = 500;
    bool ok = sys1_execute_on_slot(s, slot, &sreq, &ans_buf, &in_tok, &code, err, errlen);
    sys1_request_free(&sreq);
    if (!ok) {
        buf_free(&ans_buf);
        return false;
    }
    *in_tok_accum += in_tok;
    bool parsed = clairic_parse_kv_map(ans_buf.ptr, pairs_out, npairs_out);
    buf_free(&ans_buf);
    if (!parsed) snprintf(err, errlen, "failed to parse internal systemone answers");
    return parsed;
}

/* Decode `field->n` scalar value and probabilities from a JSON sub-object string. */
static double clairic_read_prob_key(const char *obj_json, const char *key, double fallback) {
    sys1_kv_pair *kv = NULL;
    int n = 0;
    double res = fallback;
    if (clairic_parse_kv_map(obj_json, &kv, &n)) {
        const char *v = clairic_find_kv(kv, n, key);
        if (v) {
            const char *vp = v;
            double d = 0.0;
            if (json_number(&vp, &d) && isfinite(d)) res = d;
        }
        clairic_free_kv(kv, n);
    }
    return res;
}

static char *clairic_read_string_key(const char *obj_json, const char *key) {
    sys1_kv_pair *kv = NULL;
    int n = 0;
    char *res = NULL;
    if (clairic_parse_kv_map(obj_json, &kv, &n)) {
        const char *v = clairic_find_kv(kv, n, key);
        if (v) {
            const char *vp = v;
            json_ws(&vp);
            if (*vp == '"') (void)json_string(&vp, &res);
        }
        clairic_free_kv(kv, n);
    }
    return res;
}

static void clairic_append_hint_name(const clairic_field *f, buf *out) {
    if (f->instructions && f->instructions[0]) {
        buf_puts(out, f->instructions);
        return;
    }
    for (const char *p = f->name; *p; p++) buf_putc(out, *p == '_' ? ' ' : *p);
}

static void clairic_append_quantile_stats(buf *out, const clairic_field *f,
                                          double med, double p10, double p90,
                                          double p_below, double p_above, double conf,
                                          bool include_quantiles, const double *edges,
                                          const double *probs) {
    if (f->type == CLAIRIC_FORECAST && f->horizon > 1) {
        buf_puts(out, "{\"type\":\"forecast\",\"value\":[");
        for (int i = 0; i < f->horizon; i++) buf_printf(out, "%s%.15g", i ? "," : "", med);
        buf_puts(out, "],\"median\":[");
        for (int i = 0; i < f->horizon; i++) buf_printf(out, "%s%.15g", i ? "," : "", med);
        buf_puts(out, "],\"p10\":[");
        for (int i = 0; i < f->horizon; i++) buf_printf(out, "%s%.15g", i ? "," : "", p10);
        buf_puts(out, "],\"p90\":[");
        for (int i = 0; i < f->horizon; i++) buf_printf(out, "%s%.15g", i ? "," : "", p90);
        buf_printf(out, "],\"confidence\":%.15g}", conf);
        return;
    }
    if (f->type == CLAIRIC_FORECAST) {
        buf_printf(out,
                   "{\"type\":\"forecast\",\"value\":%.15g,\"median\":%.15g,"
                   "\"p10\":%.15g,\"p90\":%.15g,\"confidence\":%.15g}",
                   med, med, p10, p90, conf);
        return;
    }
    buf_printf(out,
               "{\"type\":\"estimate\",\"value\":%.15g,\"median\":%.15g,"
               "\"p10\":%.15g,\"p90\":%.15g,\"p_below\":%.15g,"
               "\"p_above\":%.15g,\"confidence\":%.15g",
               med, med, p10, p90, p_below, p_above, conf);
    if (include_quantiles && edges && probs) {
        buf_puts(out, ",\"quantiles\":[");
        for (int k = 1; k <= 99; k++) {
            double qv = clairic_cdf_quantile(edges, probs, SYS1_QUANT_BUCKETS,
                                             f->est_log_scale, (double)k / 100.0);
            buf_printf(out, "%s%.15g", k > 1 ? "," : "", qv);
        }
        buf_putc(out, ']');
    }
    buf_putc(out, '}');
}

/* Parse raw JSON array of elements for `list` field. Caller frees returned array & strings. */
static int clairic_parse_list_elements(const char *raw_json, char ***elems_out) {
    *elems_out = NULL;
    if (!raw_json) return 0;
    const char *p = raw_json;
    json_ws(&p);
    if (*p != '[') return 0;
    p++;
    json_ws(&p);
    if (*p == ']') return 0;
    int cap = 8, len = 0;
    char **arr = xmalloc((size_t)cap * sizeof(char *));
    for (;;) {
        char *ev = NULL;
        if (!json_raw_value(&p, &ev)) {
            for (int i = 0; i < len; i++) free(arr[i]);
            free(arr);
            return 0;
        }
        if (len == cap) {
            cap *= 2;
            arr = xrealloc(arr, (size_t)cap * sizeof(char *));
        }
        arr[len++] = ev;
        json_ws(&p);
        if (*p == ']') break;
        if (*p != ',') {
            for (int i = 0; i < len; i++) free(arr[i]);
            free(arr);
            return 0;
        }
        p++;
    }
    *elems_out = arr;
    return len;
}

static bool clairic_execute_images_mode(server *s, server_slot *slot, job *j,
                                        const clairic_request *req,
                                        buf *answers_json_out,
                                        int *in_tok_out, int *out_tok_out,
                                        int *passes_out, int *http_code_out,
                                        char *err, size_t errlen) {
    *in_tok_out = 0;
    *out_tok_out = 0;
    *passes_out = 0;
    ds4_vision_embedding embeddings[SYS1_MAX_IMAGES];
    memset(embeddings, 0, sizeof(embeddings));
    size_t image_count = req->images.len;

    server_inference_lock(s);
    for (size_t i = 0; i < image_count; i++) {
        if (!server_encode_image(s, &req->images.v[i], &embeddings[i], err, errlen)) {
            server_inference_unlock(s);
            for (size_t k = 0; k < image_count; k++) ds4_vision_embedding_free(&embeddings[k]);
            *http_code_out = 400;
            return false;
        }
    }
    server_inference_unlock(s);

    buf up = {0};
    buf_putc(&up, '{');
    bool need_comma = false;
    if (req->state && req->state[0]) {
        buf_puts(&up, "\"evidence\":");
        json_escape(&up, req->state);
        need_comma = true;
    }
    if (req->reference_date && req->reference_date[0]) {
        if (need_comma) buf_putc(&up, ',');
        buf_puts(&up, "\"reference_date\":");
        json_escape(&up, req->reference_date);
        need_comma = true;
    }
    if (need_comma) buf_putc(&up, ',');
    buf_puts(&up, "\"fields\":[");
    for (int i = 0; i < req->n_fields; i++) {
        const clairic_field *f = &req->fields[i];
        if (i > 0) buf_putc(&up, ',');
        buf_puts(&up, "{\"field\":");
        json_escape(&up, f->name);
        buf_puts(&up, ",\"type\":");
        json_escape(&up, clairic_ftype_name(f->type));
        if (f->type == CLAIRIC_LIST) {
            buf_puts(&up, ",\"items\":");
            json_escape(&up, clairic_ftype_name(f->list_items));
        }
        if (f->instructions && f->instructions[0]) {
            buf_puts(&up, ",\"instructions\":");
            json_escape(&up, f->instructions);
        }
        buf_putc(&up, '}');
    }
    buf_puts(&up, "]}");

    int max_tok = 160 * req->n_fields;
    if (max_tok < 256) max_tok = 256;
    if (max_tok > 4096) max_tok = 4096;

    char *json_obj = NULL;
    bool ok = clairic_run_greedy_json(s, slot, j, CLAIRIC_IMAGE_SYSTEM_PROMPT,
                                      up.ptr, embeddings,
                                      image_count, max_tok,
                                      &json_obj, in_tok_out, out_tok_out, err, errlen);
    buf_free(&up);
    for (size_t i = 0; i < image_count; i++) ds4_vision_embedding_free(&embeddings[i]);
    if (!ok) {
        *http_code_out = 500;
        return false;
    }
    *passes_out = 1;

    sys1_kv_pair *extracted = NULL;
    int n_ext = 0;
    if (!clairic_parse_kv_map(json_obj, &extracted, &n_ext)) {
        free(json_obj);
        *http_code_out = 500;
        snprintf(err, errlen, "failed to parse multimodal extractor JSON");
        return false;
    }
    free(json_obj);

    buf_putc(answers_json_out, '{');
    for (int i = 0; i < req->n_fields; i++) {
        if (i > 0) buf_putc(answers_json_out, ',');
        const clairic_field *f = &req->fields[i];
        json_escape(answers_json_out, f->name);
        buf_putc(answers_json_out, ':');

        const char *raw = clairic_find_kv(extracted, n_ext, f->name);
        if (f->type == CLAIRIC_ESTIMATE || f->type == CLAIRIC_FORECAST) {
            double med = raw ? clairic_read_prob_key(raw, "median", 0.5 * (f->est_min + f->est_max)) : 0.0;
            double p10 = raw ? clairic_read_prob_key(raw, "p10", med) : 0.0;
            double p90 = raw ? clairic_read_prob_key(raw, "p90", med) : 0.0;
            if (p10 > med) p10 = med;
            if (p90 < med) p90 = med;
            double p_below = raw ? clairic_read_prob_key(raw, "p_below", 0.0) : 0.0;
            double p_above = raw ? clairic_read_prob_key(raw, "p_above", 0.0) : 0.0;
            double conf = raw ? clairic_read_prob_key(raw, "confidence", 0.5) : 0.0;
            if (conf < 0.0) conf = 0.0;
            if (conf > 1.0) conf = 1.0;
            if (p_below < 0.0) p_below = 0.0;
            if (p_below > 1.0) p_below = 1.0;
            if (p_above < 0.0) p_above = 0.0;
            if (p_above > 1.0) p_above = 1.0;
            clairic_append_quantile_stats(answers_json_out, f, med, p10, p90,
                                          p_below, p_above, conf, false, NULL, NULL);
            continue;
        }

        sys1_kv_pair *fkv = NULL;
        int fn = 0;
        (void)clairic_parse_kv_map(raw, &fkv, &fn);
        const char *pv_raw = clairic_find_kv(fkv, fn, "present_probability");
        double p_present = 0.5;
        if (pv_raw) {
            const char *vp = pv_raw;
            double d = 0.5;
            if (json_number(&vp, &d) && isfinite(d)) p_present = d;
        }
        if (p_present < 0.0) p_present = 0.0;
        if (p_present > 1.0) p_present = 1.0;
        double p_null = 1.0 - p_present;

        const char *pres_raw = clairic_find_kv(fkv, fn, "present");
        bool present = pres_raw && !strncmp(pres_raw, "true", 4);
        const char *val_raw = clairic_find_kv(fkv, fn, "value");
        const char *guess_raw = clairic_find_kv(fkv, fn, "guess");

        if (f->type == CLAIRIC_LIST) {
            char **elems = NULL;
            int n_el = clairic_parse_list_elements(val_raw, &elems);
            if (!present || n_el == 0) {
                if (p_null < 0.5) p_null = 0.85;
            }
            bool absent = !present || n_el == 0 || p_null >= f->null_threshold;
            double conf = absent ? p_null : (1.0 - p_null);
            buf_puts(answers_json_out, "{\"type\":\"list\",\"value\":[");
            buf spans_buf = {0};
            if (f->list_items == CLAIRIC_TEXT && req->state && req->state[0]) buf_putc(&spans_buf, '[');
            int emitted = 0;
            if (!absent) {
                for (int ei = 0; ei < n_el; ei++) {
                    if (f->list_items == CLAIRIC_NUMBER) {
                        double dv = 0.0;
                        bool isnull = false;
                        if (clairic_normalize_number(elems[ei], f, &dv, &isnull) && !isnull) {
                            if (emitted++ > 0) buf_putc(answers_json_out, ',');
                            clairic_append_number_json(answers_json_out, dv, f);
                        }
                    } else {
                        const char *ep = elems[ei];
                        json_ws(&ep);
                        char *es = NULL;
                        if (*ep == '"') (void)json_string(&ep, &es);
                        else es = sys1_json_canonical(elems[ei], false);
                        if (es) {
                            if (emitted > 0) {
                                buf_putc(answers_json_out, ',');
                                if (spans_buf.ptr) buf_putc(&spans_buf, ',');
                            }
                            if (f->list_items == CLAIRIC_TEXT && req->state && req->state[0]) {
                                clairic_span *sp = NULL;
                                int nsp = clairic_find_all_occurrences(req->state, es, &sp);
                                if (nsp > 0) {
                                    char *sub = xstrndup(req->state + sp[0].byte_lo,
                                                         sp[0].byte_hi - sp[0].byte_lo);
                                    json_escape(answers_json_out, sub);
                                    free(sub);
                                    buf_printf(&spans_buf, "[%d,%d]", sp[0].cp_lo, sp[0].cp_hi);
                                } else {
                                    json_escape(answers_json_out, es);
                                    buf_puts(&spans_buf, "null");
                                }
                                free(sp);
                            } else {
                                json_escape(answers_json_out, es);
                            }
                            emitted++;
                            free(es);
                        }
                    }
                }
            }
            buf_printf(answers_json_out, "],\"confidence\":%.15g", conf);
            if (spans_buf.ptr) {
                buf_putc(&spans_buf, ']');
                buf_puts(answers_json_out, ",\"spans\":");
                buf_puts(answers_json_out, absent ? "[]" : spans_buf.ptr);
                buf_free(&spans_buf);
            }
            buf_putc(answers_json_out, '}');
            for (int ei = 0; ei < n_el; ei++) free(elems[ei]);
            free(elems);
            clairic_free_kv(fkv, fn);
            continue;
        }

        buf val_out = {0}, guess_out = {0}, span_out = {0};
        bool val_is_null = !val_raw || !strcmp(val_raw, "null");
        if (f->type == CLAIRIC_NUMBER) {
            double dv = 0.0;
            bool isnull = false;
            if (clairic_normalize_number(val_raw, f, &dv, &isnull) && !isnull) {
                clairic_append_number_json(&val_out, dv, f);
                val_is_null = false;
            } else {
                buf_puts(&val_out, "null");
                val_is_null = true;
            }
            double gv = 0.0;
            bool gnull = false;
            if (clairic_normalize_number(guess_raw, f, &gv, &gnull) && !gnull) {
                clairic_append_number_json(&guess_out, gv, f);
            } else {
                buf_puts(&guess_out, val_out.ptr);
            }
        } else {
            char *vstr = NULL;
            if (val_raw && strcmp(val_raw, "null") != 0) {
                const char *vp = val_raw;
                json_ws(&vp);
                if (*vp == '"') (void)json_string(&vp, &vstr);
                else vstr = sys1_json_canonical(val_raw, false);
            }
            if (!vstr) {
                val_is_null = true;
                buf_puts(&val_out, "null");
            } else if (f->type == CLAIRIC_TEXT && present && req->state && req->state[0]) {
                clairic_span *sp = NULL;
                int nsp = clairic_find_all_occurrences(req->state, vstr, &sp);
                if (nsp > 0) {
                    char *sub = xstrndup(req->state + sp[0].byte_lo, sp[0].byte_hi - sp[0].byte_lo);
                    json_escape(&val_out, sub);
                    free(sub);
                    buf_printf(&span_out, "[%d,%d]", sp[0].cp_lo, sp[0].cp_hi);
                } else {
                    json_escape(&val_out, vstr);
                }
                free(sp);
            } else {
                json_escape(&val_out, vstr);
            }
            free(vstr);

            if (guess_raw && strcmp(guess_raw, "null") != 0) {
                char *gcan = sys1_json_canonical(guess_raw, false);
                buf_puts(&guess_out, gcan);
                free(gcan);
            } else {
                buf_puts(&guess_out, val_out.ptr);
            }
        }

        if (!present || val_is_null) {
            if (p_null < 0.5) p_null = 0.85;
        }
        bool absent = !present || val_is_null || p_null >= f->null_threshold;
        double conf = absent ? p_null : (1.0 - p_null);
        buf_puts(answers_json_out, "{\"type\":");
        json_escape(answers_json_out, clairic_ftype_name(f->type));
        buf_puts(answers_json_out, ",\"value\":");
        buf_puts(answers_json_out, absent ? "null" : val_out.ptr);
        buf_puts(answers_json_out, ",\"guess\":");
        buf_puts(answers_json_out, (!absent && span_out.ptr) ? val_out.ptr : guess_out.ptr);
        buf_printf(answers_json_out, ",\"confidence\":%.15g,\"p_null\":%.15g", conf, p_null);
        if (!absent && span_out.ptr) {
            buf_puts(answers_json_out, ",\"span\":");
            buf_puts(answers_json_out, span_out.ptr);
        }
        if (!absent && f->type == CLAIRIC_NUMBER && f->unit && f->unit[0]) {
            buf_puts(answers_json_out, ",\"unit\":");
            json_escape(answers_json_out, f->unit);
        }
        buf_putc(answers_json_out, '}');
        buf_free(&val_out);
        buf_free(&guess_out);
        buf_free(&span_out);
        clairic_free_kv(fkv, fn);
    }
    buf_putc(answers_json_out, '}');
    clairic_free_kv(extracted, n_ext);
    *http_code_out = 200;
    return true;
}

static void clairic_custom_job_fn(server *s, server_slot *slot, job *j) {
    clairic_job_ctx *ctx = (clairic_job_ctx *)j->custom_ud;
    const clairic_request *req = ctx->req;
    buf answers = {0};
    int in_tok = 0, out_tok = 0, passes = 0;

    if (req->images.len > 0) {
        if (clairic_execute_images_mode(s, slot, j, req, &answers,
                                        &in_tok, &out_tok, &passes,
                                        &ctx->http_code, ctx->err, sizeof(ctx->err))) {
            buf resp = {0};
            buf_puts(&resp, "{\"model\":");
            json_escape(&resp, sys1_response_model_name(s));
            buf_puts(&resp, ",\"answers\":");
            buf_puts(&resp, answers.ptr);
            buf_printf(&resp, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d,\"passes\":%d}",
                       in_tok, out_tok, passes);
            if (req->return_state_text) {
                buf_puts(&resp, ",\"state_text\":");
                json_escape(&resp, req->state ? req->state : "");
            }
            buf_puts(&resp, "}\n");
            ctx->response_body = buf_take(&resp);
        }
        buf_free(&answers);
        return;
    }

    const char *state = req->state ? req->state : "";
    int *val_idx = xmalloc((size_t)req->n_fields * sizeof(int));
    int *quant_idx = xmalloc((size_t)req->n_fields * sizeof(int));
    int n_val = 0, n_quant = 0;
    for (int i = 0; i < req->n_fields; i++) {
        if (req->fields[i].type == CLAIRIC_ESTIMATE ||
            req->fields[i].type == CLAIRIC_FORECAST) {
            quant_idx[n_quant++] = i;
        } else {
            val_idx[n_val++] = i;
        }
    }

    double *p_null_arr = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(double));
    double *p_ver_arr = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(double));
    bool *has_ver = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(bool));
    char **cand_json = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(char *));
    char **span_json = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(char *));
    char **field_ans_json = xmalloc((size_t)(req->n_fields ? req->n_fields : 1) * sizeof(char *));
    for (int i = 0; i < req->n_fields; i++) {
        p_null_arr[i] = 0.5;
        p_ver_arr[i] = 1.0;
        has_ver[i] = false;
        cand_json[i] = NULL;
        span_json[i] = NULL;
        field_ans_json[i] = NULL;
    }

    /* Stage 1: Zero-token p_null gate (`noul`, `debias="reverse"`). */
    if (n_val > 0) {
        buf s1 = {0};
        buf_puts(&s1, "{\"state\":");
        json_escape(&s1, state);
        buf_puts(&s1, ",\"debias\":\"reverse\",\"questions\":{");
        for (int vi = 0; vi < n_val; vi++) {
            const clairic_field *f = &req->fields[val_idx[vi]];
            if (vi > 0) buf_putc(&s1, ',');
            buf qn = {0};
            buf_printf(&qn, "pnull_%s", f->name);
            json_escape(&s1, qn.ptr);
            buf_free(&qn);
            buf_puts(&s1, ":{\"type\":\"noul\",\"instructions\":");
            buf inst = {0};
            buf_printf(&inst, "Does the evidence explicitly specify or provide enough facts to determine field '%s' (", f->name);
            clairic_append_hint_name(f, &inst);
            buf_putc(&inst, ')');
            if (req->reference_date && req->reference_date[0] &&
                (f->type == CLAIRIC_DATE || f->type == CLAIRIC_DATETIME || f->type == CLAIRIC_DURATION)) {
                buf_printf(&inst, " (reference date: %s)", req->reference_date);
            }
            buf_putc(&inst, '?');
            json_escape(&s1, inst.ptr);
            buf_free(&inst);

            buf tmsg = {0}, fmsg = {0};
            buf_printf(&tmsg, "Present — evidence explicitly states or determines '%s'.", f->name);
            buf_printf(&fmsg, "Absent — evidence does not provide '%s'.", f->name);
            buf_puts(&s1, ",\"criteria\":{\"true\":");
            json_escape(&s1, tmsg.ptr);
            buf_puts(&s1, ",\"false\":");
            json_escape(&s1, fmsg.ptr);
            buf_puts(&s1, "}}");
            buf_free(&tmsg);
            buf_free(&fmsg);
        }
        buf_puts(&s1, "}}");

        sys1_kv_pair *p1_ans = NULL;
        int n_p1 = 0;
        if (!clairic_run_sys1_helper(s, slot, s1.ptr, &p1_ans, &n_p1,
                                     &in_tok, ctx->err, sizeof(ctx->err))) {
            buf_free(&s1);
            ctx->http_code = 500;
            goto cleanup;
        }
        buf_free(&s1);
        passes++;
        for (int vi = 0; vi < n_val; vi++) {
            int fi = val_idx[vi];
            buf qn = {0};
            buf_printf(&qn, "pnull_%s", req->fields[fi].name);
            const char *aobj = clairic_find_kv(p1_ans, n_p1, qn.ptr);
            buf_free(&qn);
            double p_pres = aobj ? clairic_read_prob_key(aobj, "noul", 0.5) : 0.5;
            if (p_pres < 0.0) p_pres = 0.0;
            if (p_pres > 1.0) p_pres = 1.0;
            p_null_arr[fi] = 1.0 - p_pres;
        }
        clairic_free_kv(p1_ans, n_p1);
    }

    /* Stage 2: Greedy non-thinking JSON extraction for scalar/list values. */
    if (n_val > 0) {
        buf up = {0};
        buf_puts(&up, "{\"evidence\":");
        json_escape(&up, state);
        if (req->reference_date && req->reference_date[0]) {
            buf_puts(&up, ",\"reference_date\":");
            json_escape(&up, req->reference_date);
        }
        buf_puts(&up, ",\"fields\":[");
        for (int vi = 0; vi < n_val; vi++) {
            const clairic_field *f = &req->fields[val_idx[vi]];
            if (vi > 0) buf_putc(&up, ',');
            buf_puts(&up, "{\"field\":");
            json_escape(&up, f->name);
            buf_puts(&up, ",\"type\":");
            json_escape(&up, clairic_ftype_name(f->type));
            if (f->type == CLAIRIC_NUMBER) {
                if (f->integer || f->decimals == 0) buf_puts(&up, ",\"integer\":true");
                if (f->decimals > 0) buf_printf(&up, ",\"decimals\":%d", f->decimals);
            } else if (f->type == CLAIRIC_LIST) {
                buf_puts(&up, ",\"items\":");
                json_escape(&up, clairic_ftype_name(f->list_items));
            }
            if (f->instructions && f->instructions[0]) {
                buf_puts(&up, ",\"instructions\":");
                json_escape(&up, f->instructions);
            }
            buf_putc(&up, '}');
        }
        buf_puts(&up, "]}");

        int max_tok = 96 * n_val;
        if (max_tok < 256) max_tok = 256;
        if (max_tok > 2048) max_tok = 2048;

        char *json_obj = NULL;
        int e_in = 0, e_out = 0;
        if (!clairic_run_greedy_json(s, slot, j, CLAIRIC_SYSTEM_PROMPT, up.ptr,
                                     NULL, 0, max_tok,
                                     &json_obj, &e_in, &e_out,
                                     ctx->err, sizeof(ctx->err))) {
            buf_free(&up);
            ctx->http_code = 500;
            goto cleanup;
        }
        buf_free(&up);
        in_tok += e_in;
        out_tok += e_out;
        passes++;

        sys1_kv_pair *ext = NULL;
        int n_ext = 0;
        if (!clairic_parse_kv_map(json_obj, &ext, &n_ext)) {
            free(json_obj);
            ctx->http_code = 500;
            snprintf(ctx->err, sizeof(ctx->err), "extractor returned invalid JSON object");
            goto cleanup;
        }
        free(json_obj);

        /* Stage 3: Normalization & exact Unicode code-point span resolution. */
        for (int vi = 0; vi < n_val; vi++) {
            int fi = val_idx[vi];
            const clairic_field *f = &req->fields[fi];
            const char *raw = clairic_find_kv(ext, n_ext, f->name);

            if (f->type == CLAIRIC_NUMBER) {
                double dv = 0.0;
                bool isnull = true;
                if (clairic_normalize_number(raw, f, &dv, &isnull) && !isnull) {
                    buf nb = {0};
                    clairic_append_number_json(&nb, dv, f);
                    cand_json[fi] = buf_take(&nb);
                } else {
                    cand_json[fi] = xstrdup("null");
                }
            } else if (f->type == CLAIRIC_LIST) {
                char **elems = NULL;
                int n_el = clairic_parse_list_elements(raw, &elems);
                buf lb = {0}, sb = {0};
                buf_putc(&lb, '[');
                if (f->list_items == CLAIRIC_TEXT) buf_putc(&sb, '[');
                clairic_span *used = n_el > 0 ? xmalloc((size_t)n_el * sizeof(used[0])) : NULL;
                int n_used = 0, emitted = 0;
                for (int ei = 0; ei < n_el; ei++) {
                    if (f->list_items == CLAIRIC_NUMBER) {
                        double dv = 0.0;
                        bool isnull = true;
                        if (clairic_normalize_number(elems[ei], f, &dv, &isnull) && !isnull) {
                            if (emitted++ > 0) buf_putc(&lb, ',');
                            clairic_append_number_json(&lb, dv, f);
                        }
                    } else if (f->list_items == CLAIRIC_TEXT) {
                        const char *ep = elems[ei];
                        json_ws(&ep);
                        char *es = NULL;
                        if (*ep == '"') (void)json_string(&ep, &es);
                        else es = sys1_json_canonical(elems[ei], false);
                        if (es) {
                            clairic_span *matches = NULL;
                            int nmatch = clairic_find_all_occurrences(state, es, &matches);
                            int pick = -1;
                            for (int mi = 0; mi < nmatch; mi++) {
                                bool taken = false;
                                for (int ui = 0; ui < n_used; ui++) {
                                    if (used[ui].byte_lo == matches[mi].byte_lo &&
                                        used[ui].byte_hi == matches[mi].byte_hi) {
                                        taken = true;
                                        break;
                                    }
                                }
                                if (!taken) {
                                    pick = mi;
                                    break;
                                }
                            }
                            if (emitted > 0) {
                                buf_putc(&lb, ',');
                                buf_putc(&sb, ',');
                            }
                            if (pick >= 0) {
                                used[n_used++] = matches[pick];
                                char *sub = xstrndup(state + matches[pick].byte_lo,
                                                     matches[pick].byte_hi - matches[pick].byte_lo);
                                json_escape(&lb, sub);
                                free(sub);
                                buf_printf(&sb, "[%d,%d]", matches[pick].cp_lo, matches[pick].cp_hi);
                            } else {
                                json_escape(&lb, es);
                                buf_puts(&sb, "null");
                            }
                            free(matches);
                            free(es);
                            emitted++;
                        }
                    } else {
                        const char *ep = elems[ei];
                        json_ws(&ep);
                        char *es = NULL;
                        if (*ep == '"') (void)json_string(&ep, &es);
                        else if (strcmp(ep, "null") != 0) es = sys1_json_canonical(elems[ei], false);
                        if (es) {
                            if (emitted++ > 0) buf_putc(&lb, ',');
                            json_escape(&lb, es);
                            free(es);
                        }
                    }
                }
                free(used);
                buf_putc(&lb, ']');
                cand_json[fi] = buf_take(&lb);
                if (f->list_items == CLAIRIC_TEXT) {
                    buf_putc(&sb, ']');
                    span_json[fi] = buf_take(&sb);
                } else {
                    buf_free(&sb);
                }
                for (int ei = 0; ei < n_el; ei++) free(elems[ei]);
                free(elems);
            } else if (f->type == CLAIRIC_TEXT) {
                char *raw_str = NULL;
                if (raw) {
                    const char *rp = raw;
                    json_ws(&rp);
                    if (*rp == '"') (void)json_string(&rp, &raw_str);
                }
                if (!raw_str) {
                    cand_json[fi] = xstrdup("null");
                } else {
                    clairic_span *matches = NULL;
                    int nmatch = clairic_find_all_occurrences(state, raw_str, &matches);
                    if (nmatch == 1) {
                        char *sub = xstrndup(state + matches[0].byte_lo,
                                             matches[0].byte_hi - matches[0].byte_lo);
                        buf vb = {0};
                        json_escape(&vb, sub);
                        cand_json[fi] = buf_take(&vb);
                        free(sub);
                        buf sb = {0};
                        buf_printf(&sb, "[%d,%d]", matches[0].cp_lo, matches[0].cp_hi);
                        span_json[fi] = buf_take(&sb);
                    } else if (nmatch > 1) {
                        int nchoice = nmatch > 16 ? 16 : nmatch;
                        buf sd = {0};
                        buf_puts(&sd, "{\"state\":");
                        json_escape(&sd, state);
                        buf_puts(&sd, ",\"debias\":\"reverse\",\"questions\":{\"pick\":{\"type\":\"choice\",\"instructions\":");
                        buf inst = {0};
                        buf_printf(&inst, "Which highlighted occurrence best matches field '%s' (%s)?",
                                   f->name, (f->instructions && f->instructions[0]) ? f->instructions : f->name);
                        json_escape(&sd, inst.ptr);
                        buf_free(&inst);
                        buf_puts(&sd, ",\"criteria\":{");
                        for (int mi = 0; mi < nchoice; mi++) {
                            if (mi > 0) buf_putc(&sd, ',');
                            buf_printf(&sd, "\"%d\":", mi);
                            char *snip = clairic_snippet(state, matches[mi].byte_lo,
                                                         matches[mi].byte_hi, 48);
                            json_escape(&sd, snip);
                            free(snip);
                        }
                        buf_puts(&sd, "}}}}");
                        sys1_kv_pair *d_ans = NULL;
                        int nd = 0;
                        int pick = 0;
                        if (!clairic_run_sys1_helper(s, slot, sd.ptr, &d_ans, &nd,
                                                     &in_tok, ctx->err, sizeof(ctx->err))) {
                            buf_free(&sd);
                            free(matches);
                            free(raw_str);
                            clairic_free_kv(ext, n_ext);
                            ctx->http_code = 500;
                            goto cleanup;
                        }
                        buf_free(&sd);
                        passes++;
                        const char *pobj = clairic_find_kv(d_ans, nd, "pick");
                        char *cstr = pobj ? clairic_read_string_key(pobj, "choice") : NULL;
                        if (cstr) {
                            int v = atoi(cstr);
                            if (v >= 0 && v < nchoice) pick = v;
                            free(cstr);
                        }
                        clairic_free_kv(d_ans, nd);
                        char *sub = xstrndup(state + matches[pick].byte_lo,
                                             matches[pick].byte_hi - matches[pick].byte_lo);
                        buf vb = {0};
                        json_escape(&vb, sub);
                        cand_json[fi] = buf_take(&vb);
                        free(sub);
                        buf sb = {0};
                        buf_printf(&sb, "[%d,%d]", matches[pick].cp_lo, matches[pick].cp_hi);
                        span_json[fi] = buf_take(&sb);
                    } else {
                        buf vb = {0};
                        json_escape(&vb, raw_str);
                        cand_json[fi] = buf_take(&vb);
                    }
                    free(matches);
                    free(raw_str);
                }
            } else { /* date, time, datetime, duration */
                if (!raw || !strcmp(raw, "null")) cand_json[fi] = xstrdup("null");
                else cand_json[fi] = sys1_json_canonical(raw, false);
            }
        }
        clairic_free_kv(ext, n_ext);

        /* Stage 4: Zero-token verification pass for non-null extracted values -> calibrated confidence. */
        buf s4 = {0};
        buf_puts(&s4, "{\"state\":");
        json_escape(&s4, state);
        buf_puts(&s4, ",\"questions\":{");
        int n_ver = 0;
        for (int vi = 0; vi < n_val; vi++) {
            int fi = val_idx[vi];
            const clairic_field *f = &req->fields[fi];
            if (!cand_json[fi] || !strcmp(cand_json[fi], "null") ||
                (f->type == CLAIRIC_LIST && !strcmp(cand_json[fi], "[]"))) {
                continue;
            }
            if (n_ver++ > 0) buf_putc(&s4, ',');
            buf qn = {0};
            buf_printf(&qn, "verify_%s", f->name);
            json_escape(&s4, qn.ptr);
            buf_free(&qn);
            buf_puts(&s4, ":{\"type\":\"noul\",\"instructions\":");
            buf inst = {0};
            buf_puts(&inst, "Given the evidence");
            if (req->reference_date && req->reference_date[0]) {
                buf_printf(&inst, " (reference_date=%s)", req->reference_date);
            }
            buf_printf(&inst, ", is %s the exact and faithful extracted value for field '%s' (%s)?",
                       cand_json[fi], f->name,
                       (f->instructions && f->instructions[0]) ? f->instructions : f->name);
            json_escape(&s4, inst.ptr);
            buf_free(&inst);
            buf_puts(&s4, ",\"criteria\":{\"true\":\"Yes, accurate and supported by the evidence.\",\"false\":\"No, inaccurate or unsupported.\"}}");
        }
        buf_puts(&s4, "}}");
        if (n_ver > 0) {
            sys1_kv_pair *v_ans = NULL;
            int nv = 0;
            if (!clairic_run_sys1_helper(s, slot, s4.ptr, &v_ans, &nv,
                                         &in_tok, ctx->err, sizeof(ctx->err))) {
                buf_free(&s4);
                ctx->http_code = 500;
                goto cleanup;
            }
            passes++;
            for (int vi = 0; vi < n_val; vi++) {
                int fi = val_idx[vi];
                buf qn = {0};
                buf_printf(&qn, "verify_%s", req->fields[fi].name);
                const char *aobj = clairic_find_kv(v_ans, nv, qn.ptr);
                buf_free(&qn);
                if (aobj) {
                    p_ver_arr[fi] = clairic_read_prob_key(aobj, "noul", 1.0 - p_null_arr[fi]);
                    has_ver[fi] = true;
                }
            }
            clairic_free_kv(v_ans, nv);
        }
        buf_free(&s4);

        for (int vi = 0; vi < n_val; vi++) {
            int fi = val_idx[vi];
            const clairic_field *f = &req->fields[fi];
            double p_null = p_null_arr[fi];
            const char *cand = cand_json[fi] ? cand_json[fi] : "null";
            bool gated_null = p_null >= f->null_threshold;
            buf ab = {0};
            if (f->type == CLAIRIC_LIST) {
                bool is_nonempty = strcmp(cand, "[]") != 0;
                double conf = (is_nonempty && has_ver[fi])
                    ? (1.0 - p_null < p_ver_arr[fi] ? 1.0 - p_null : p_ver_arr[fi])
                    : (gated_null ? p_null : (1.0 - p_null));
                buf_puts(&ab, "{\"type\":\"list\",\"value\":");
                buf_puts(&ab, gated_null ? "[]" : cand);
                buf_printf(&ab, ",\"confidence\":%.15g", conf);
                if (f->list_items == CLAIRIC_TEXT) {
                    buf_puts(&ab, ",\"spans\":");
                    buf_puts(&ab, gated_null ? "[]" : (span_json[fi] ? span_json[fi] : "[]"));
                }
                buf_putc(&ab, '}');
            } else {
                bool is_null = !strcmp(cand, "null");
                bool absent = is_null || gated_null;
                double conf = is_null ? p_null :
                    ((1.0 - p_null) < p_ver_arr[fi] ? (1.0 - p_null) : p_ver_arr[fi]);
                buf_puts(&ab, "{\"type\":");
                json_escape(&ab, clairic_ftype_name(f->type));
                buf_puts(&ab, ",\"value\":");
                buf_puts(&ab, absent ? "null" : cand);
                buf_puts(&ab, ",\"guess\":");
                buf_puts(&ab, cand);
                buf_printf(&ab, ",\"confidence\":%.15g,\"p_null\":%.15g", conf, p_null);
                if (!absent && f->type == CLAIRIC_TEXT && span_json[fi]) {
                    buf_puts(&ab, ",\"span\":");
                    buf_puts(&ab, span_json[fi]);
                }
                if (!absent && f->type == CLAIRIC_NUMBER && f->unit && f->unit[0]) {
                    buf_puts(&ab, ",\"unit\":");
                    json_escape(&ab, f->unit);
                }
                buf_putc(&ab, '}');
            }
            field_ans_json[fi] = buf_take(&ab);
        }
    }

    /* Stage 5: Zero-token CDF quantile scoring for estimate & forecast fields. */
    if (n_quant > 0) {
        buf s5 = {0};
        buf_puts(&s5, "{\"state\":");
        json_escape(&s5, state);
        buf_puts(&s5, ",\"questions\":{");
        int qcount = 0;
        for (int qi = 0; qi < n_quant; qi++) {
            int fi = quant_idx[qi];
            const clairic_field *f = &req->fields[fi];
            double edges[SYS1_QUANT_BUCKETS + 1];
            clairic_bucket_edges(f->est_min, f->est_max, f->est_log_scale,
                                 SYS1_QUANT_BUCKETS, edges);
            int hmax = f->type == CLAIRIC_FORECAST ? f->horizon : 1;
            for (int h = 0; h < hmax; h++) {
                if (qcount++ > 0) buf_putc(&s5, ',');
                buf qn = {0};
                buf_printf(&qn, "q_%s_%d", f->name, h);
                json_escape(&s5, qn.ptr);
                buf_free(&qn);
                buf_puts(&s5, ":{\"type\":\"choice\",\"instructions\":");
                buf inst = {0};
                if (f->type == CLAIRIC_FORECAST && hmax > 1) {
                    buf_printf(&inst, "Estimate the numeric range for '%s' (step %d of %d): %s",
                               f->name, h + 1, hmax,
                               (f->instructions && f->instructions[0]) ? f->instructions : f->name);
                } else {
                    buf_printf(&inst, "Estimate the numeric range for '%s': %s",
                               f->name,
                               (f->instructions && f->instructions[0]) ? f->instructions : f->name);
                }
                json_escape(&s5, inst.ptr);
                buf_free(&inst);
                buf_puts(&s5, ",\"criteria\":{\"below\":");
                buf lbl = {0};
                buf_printf(&lbl, "Strictly below %.4g", f->est_min);
                json_escape(&s5, lbl.ptr);
                buf_free(&lbl);
                for (int bi = 0; bi < SYS1_QUANT_BUCKETS; bi++) {
                    buf_printf(&s5, ",\"b%d\":", bi);
                    buf bl = {0};
                    buf_printf(&bl, "Between %.4g and %.4g", edges[bi], edges[bi + 1]);
                    json_escape(&s5, bl.ptr);
                    buf_free(&bl);
                }
                buf_puts(&s5, ",\"above\":");
                buf abl = {0};
                buf_printf(&abl, "Strictly above %.4g", f->est_max);
                json_escape(&s5, abl.ptr);
                buf_free(&abl);
                buf_puts(&s5, "}}");
            }
        }
        buf_puts(&s5, "}}");

        sys1_kv_pair *q_ans = NULL;
        int nq_res = 0;
        if (!clairic_run_sys1_helper(s, slot, s5.ptr, &q_ans, &nq_res,
                                     &in_tok, ctx->err, sizeof(ctx->err))) {
            buf_free(&s5);
            ctx->http_code = 500;
            goto cleanup;
        }
        buf_free(&s5);
        passes++;

        for (int qi = 0; qi < n_quant; qi++) {
            int fi = quant_idx[qi];
            const clairic_field *f = &req->fields[fi];
            double edges[SYS1_QUANT_BUCKETS + 1];
            clairic_bucket_edges(f->est_min, f->est_max, f->est_log_scale,
                                 SYS1_QUANT_BUCKETS, edges);
            int hmax = f->type == CLAIRIC_FORECAST ? f->horizon : 1;
            double *meds = xmalloc((size_t)hmax * sizeof(double));
            double *p10s = xmalloc((size_t)hmax * sizeof(double));
            double *p90s = xmalloc((size_t)hmax * sizeof(double));
            double p_below0 = 0.0, p_above0 = 0.0, conf_sum = 0.0;
            double first_probs[SYS1_QUANT_BUCKETS + 2];
            memset(first_probs, 0, sizeof(first_probs));

            for (int h = 0; h < hmax; h++) {
                buf qn = {0};
                buf_printf(&qn, "q_%s_%d", f->name, h);
                const char *aobj = clairic_find_kv(q_ans, nq_res, qn.ptr);
                buf_free(&qn);
                double probs[SYS1_QUANT_BUCKETS + 2];
                for (int k = 0; k < SYS1_QUANT_BUCKETS + 2; k++) {
                    probs[k] = 1.0 / (double)(SYS1_QUANT_BUCKETS + 2);
                }
                double conf = 0.0;
                if (aobj) {
                    conf = clairic_read_prob_key(aobj, "confidence", 0.0);
                    sys1_kv_pair *akv = NULL;
                    int nakv = 0;
                    if (clairic_parse_kv_map(aobj, &akv, &nakv)) {
                        const char *pmap = clairic_find_kv(akv, nakv, "probabilities");
                        if (pmap) {
                            probs[0] = clairic_read_prob_key(pmap, "below", probs[0]);
                            for (int bi = 0; bi < SYS1_QUANT_BUCKETS; bi++) {
                                char bk[16];
                                snprintf(bk, sizeof(bk), "b%d", bi);
                                probs[1 + bi] = clairic_read_prob_key(pmap, bk, probs[1 + bi]);
                            }
                            probs[SYS1_QUANT_BUCKETS + 1] =
                                clairic_read_prob_key(pmap, "above", probs[SYS1_QUANT_BUCKETS + 1]);
                        }
                        clairic_free_kv(akv, nakv);
                    }
                }
                meds[h] = clairic_cdf_quantile(edges, probs, SYS1_QUANT_BUCKETS, f->est_log_scale, 0.50);
                p10s[h] = clairic_cdf_quantile(edges, probs, SYS1_QUANT_BUCKETS, f->est_log_scale, 0.10);
                p90s[h] = clairic_cdf_quantile(edges, probs, SYS1_QUANT_BUCKETS, f->est_log_scale, 0.90);
                if (h == 0) {
                    p_below0 = probs[0];
                    p_above0 = probs[SYS1_QUANT_BUCKETS + 1];
                    memcpy(first_probs, probs, sizeof(first_probs));
                }
                conf_sum += conf;
            }

            buf ab = {0};
            if (f->type == CLAIRIC_FORECAST && hmax > 1) {
                buf_puts(&ab, "{\"type\":\"forecast\",\"value\":[");
                for (int h = 0; h < hmax; h++) buf_printf(&ab, "%s%.15g", h ? "," : "", meds[h]);
                buf_puts(&ab, "],\"median\":[");
                for (int h = 0; h < hmax; h++) buf_printf(&ab, "%s%.15g", h ? "," : "", meds[h]);
                buf_puts(&ab, "],\"p10\":[");
                for (int h = 0; h < hmax; h++) buf_printf(&ab, "%s%.15g", h ? "," : "", p10s[h]);
                buf_puts(&ab, "],\"p90\":[");
                for (int h = 0; h < hmax; h++) buf_printf(&ab, "%s%.15g", h ? "," : "", p90s[h]);
                buf_printf(&ab, "],\"confidence\":%.15g}", conf_sum / (double)hmax);
            } else {
                clairic_append_quantile_stats(&ab, f, meds[0], p10s[0], p90s[0],
                                              p_below0, p_above0, conf_sum,
                                              req->include_quantiles, edges, first_probs);
            }
            field_ans_json[fi] = buf_take(&ab);
            free(meds);
            free(p10s);
            free(p90s);
        }
        clairic_free_kv(q_ans, nq_res);
    }

    buf resp = {0};
    buf_puts(&resp, "{\"model\":");
    json_escape(&resp, sys1_response_model_name(s));
    buf_puts(&resp, ",\"answers\":{");
    for (int i = 0; i < req->n_fields; i++) {
        if (i > 0) buf_putc(&resp, ',');
        json_escape(&resp, req->fields[i].name);
        buf_putc(&resp, ':');
        buf_puts(&resp, field_ans_json[i] ? field_ans_json[i] : "null");
    }
    buf_printf(&resp, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d,\"passes\":%d}",
               in_tok, out_tok, passes);
    if (req->return_state_text) {
        buf_puts(&resp, ",\"state_text\":");
        json_escape(&resp, state);
    }
    buf_puts(&resp, "}\n");
    ctx->response_body = buf_take(&resp);
    ctx->http_code = 200;

cleanup:
    free(val_idx);
    free(quant_idx);
    free(p_null_arr);
    free(p_ver_arr);
    free(has_ver);
    for (int i = 0; i < req->n_fields; i++) {
        free(cand_json[i]);
        free(span_json[i]);
        free(field_ans_json[i]);
    }
    free(cand_json);
    free(span_json);
    free(field_ans_json);
    buf_free(&answers);
}

static void sys1_handle_post_clairic(server *s, int fd, const http_request *hr) {
    char req_id[48];
    sys1_make_request_id(req_id, sizeof(req_id));
    bool cors = s ? s->enable_cors : false;

    clairic_request req;
    sys1_validation_list val;
    if (!clairic_parse_request(hr->body, &req, &val)) {
        sys1_send_api_error(fd, cors, req_id, 400, "invalid JSON request",
                            "invalid_request_error", NULL);
        return;
    }
    if (req.model_requested && req.model_requested[0] &&
        !sys1_model_accepted(s, req.model_requested, true)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Model '%s' not found", req.model_requested);
        clairic_request_free(&req);
        sys1_val_free(&val);
        sys1_send_api_error(fd, cors, req_id, 404, msg,
                            "invalid_request_error", "model_not_found");
        return;
    }
    if (val.count > 0) {
        sys1_send_422(fd, cors, req_id, &val);
        clairic_request_free(&req);
        sys1_val_free(&val);
        return;
    }
    sys1_val_free(&val);

    if (req.images.len > 0 && (!s || !s->engine || !ds4_engine_has_vision(s->engine))) {
        clairic_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 400,
                            "images are not supported by this model",
                            "invalid_request_error", NULL);
        return;
    }

    if (!s || !s->engine || s->slot_count <= 0) {
        clairic_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 503, "server is not ready",
                            "service_unavailable", NULL);
        return;
    }

    clairic_job_ctx ctx = {0};
    ctx.req = &req;
    job j;
    memset(&j, 0, sizeof(j));
    j.fd = fd;
    request_init(&j.req, REQ_CHAT, 1);
    j.custom_fn = clairic_custom_job_fn;
    j.custom_ud = &ctx;
    pthread_mutex_init(&j.mu, NULL);
    pthread_cond_init(&j.cv, NULL);

    set_client_socket_nonblocking(fd);
    if (!enqueue(s, &j)) {
        pthread_cond_destroy(&j.cv);
        pthread_mutex_destroy(&j.mu);
        request_free(&j.req);
        clairic_request_free(&req);
        sys1_send_api_error(fd, cors, req_id, 503, "server shutting down",
                            "service_unavailable", NULL);
        return;
    }
    wait_for_job_or_disconnect(s, &j);
    pthread_cond_destroy(&j.cv);
    pthread_mutex_destroy(&j.mu);
    request_free(&j.req);

    if (!job_cancelled(&j)) {
        if (ctx.http_code == 200 && ctx.response_body) {
            sys1_send_json(fd, cors, 200, req_id, ctx.response_body);
        } else {
            int code = ctx.http_code >= 400 ? ctx.http_code : 500;
            sys1_send_api_error(fd, cors, req_id, code,
                                ctx.err[0] ? ctx.err : "clairic extraction failed",
                                code >= 500 ? "server_error" : "invalid_request_error",
                                NULL);
        }
    }
    free(ctx.response_body);
    clairic_request_free(&req);
}

static bool server_try_handle_systemone_route(server *s, int fd, const http_request *hr) {
    if (!strcmp(hr->method, "POST") && !strcmp(hr->path, "/v1/systemone")) {
        sys1_handle_post_systemone(s, fd, hr);
        return true;
    }
    if (!strcmp(hr->method, "POST") &&
        (!strcmp(hr->path, "/v1/clairic") || !strcmp(hr->path, "/v1/extract"))) {
        sys1_handle_post_clairic(s, fd, hr);
        return true;
    }
    return false;
}

#endif /* DS4_SYSTEMONE_IMPLEMENTATION */

#ifdef DS4_SYSTEMONE_TESTS

static void test_systemone_clairic_suite(void) {
    /* 1. Order-invariant softmax must produce bitwise identical probs across permutations. */
    const char *lbl_perm[6][3] = {
        { "billing", "sales", "tech" },
        { "billing", "tech", "sales" },
        { "sales", "billing", "tech" },
        { "sales", "tech", "billing" },
        { "tech", "billing", "sales" },
        { "tech", "sales", "billing" },
    };
    const double base_scores[3] = { 1.23456789012345, -2.5, 4.98765432109876 };
    double p_ref[3] = {0};
    for (int p = 0; p < 6; p++) {
        double sc[3], pr[3];
        for (int i = 0; i < 3; i++) {
            int orig = !strcmp(lbl_perm[p][i], "billing") ? 0 :
                       !strcmp(lbl_perm[p][i], "sales") ? 1 : 2;
            sc[i] = base_scores[orig];
        }
        TEST_ASSERT(sys1_order_invariant_softmax(lbl_perm[p], sc, 3, pr));
        double sum = pr[0] + pr[1] + pr[2];
        TEST_ASSERT(fabs(sum - 1.0) < 1e-12);
        if (p == 0) {
            memcpy(p_ref, pr, sizeof(p_ref));
        } else {
            for (int i = 0; i < 3; i++) {
                int orig = !strcmp(lbl_perm[p][i], "billing") ? 0 :
                           !strcmp(lbl_perm[p][i], "sales") ? 1 : 2;
                TEST_ASSERT(pr[i] == p_ref[orig]); /* exact 0.0 bitwise equality */
            }
        }
    }

    /* 2. Softmax and concentration check. */
    double eq[2] = { 0.0, 0.0 }, ep[2] = {0};
    TEST_ASSERT(sys1_softmax_double(eq, 2, ep));
    TEST_ASSERT(fabs(ep[0] - 0.5) < 1e-12 && fabs(ep[1] - 0.5) < 1e-12);
    TEST_ASSERT(fabs(sys1_concentration(ep, 2) - 0.0) < 1e-12);
    double sharp[2] = { 0.999, 0.001 };
    TEST_ASSERT(sys1_concentration(sharp, 2) > 0.95);

    /* 3. Unicode code-point spans (leading 4-byte emoji U+1F4A7 + repeated $100). */
    const char *emoji_state = "\xF0\x9F\x92\xA7 Receipt: Alice paid $100 for lunch; Bob paid $100 for coffee.";
    clairic_span *spans = NULL;
    int nsp = clairic_find_all_occurrences(emoji_state, "$100", &spans);
    TEST_ASSERT(nsp == 2);
    TEST_ASSERT(spans[0].cp_lo == 22 && spans[0].cp_hi == 26);
    TEST_ASSERT(spans[1].cp_lo == 47 && spans[1].cp_hi == 51);
    free(spans);

    /* CJK & whitespace/case-insensitive fallback check. */
    const char *cjk = "\xE5\x8F\xB0\xE7\x81\xA3  Hello World";
    nsp = clairic_find_all_occurrences(cjk, "hello world", &spans);
    TEST_ASSERT(nsp == 1 && spans[0].cp_lo == 4 && spans[0].cp_hi == 15);
    free(spans);

    /* 4. Number normalization & JSON object extraction from fenced output. */
    clairic_field nf = {0};
    nf.type = CLAIRIC_NUMBER;
    nf.decimals = -1;
    double dv = 0.0;
    bool isnull = false;
    TEST_ASSERT(clairic_normalize_number("\"$1,250.50\"", &nf, &dv, &isnull) && !isnull);
    TEST_ASSERT(fabs(dv - 1250.5) < 1e-9);
    nf.integer = true;
    TEST_ASSERT(clairic_normalize_number("2299.6", &nf, &dv, &isnull) && !isnull);
    TEST_ASSERT(dv == 2300.0);

    char *ext_json = clairic_extract_json_object("```json\n{\"a\":\"hello\",\"b\":42}\n```");
    TEST_ASSERT(ext_json && !strcmp(ext_json, "{\"a\":\"hello\",\"b\":42}"));
    free(ext_json);

    /* 5. Linear and log CDF quantile interpolation. */
    double lin_e[SYS1_QUANT_BUCKETS + 1], log_e[SYS1_QUANT_BUCKETS + 1];
    clairic_bucket_edges(0.0, 120.0, false, SYS1_QUANT_BUCKETS, lin_e);
    TEST_ASSERT(fabs(lin_e[6] - 60.0) < 1e-9);
    clairic_bucket_edges(1.0, 4096.0, true, SYS1_QUANT_BUCKETS, log_e);
    TEST_ASSERT(fabs(log_e[6] - 64.0) < 1e-6);
    double uprobs[SYS1_QUANT_BUCKETS + 2];
    uprobs[0] = 0.0;
    for (int i = 1; i <= SYS1_QUANT_BUCKETS; i++) uprobs[i] = 1.0 / (double)SYS1_QUANT_BUCKETS;
    uprobs[SYS1_QUANT_BUCKETS + 1] = 0.0;
    double med = clairic_cdf_quantile(lin_e, uprobs, SYS1_QUANT_BUCKETS, false, 0.50);
    double p10 = clairic_cdf_quantile(lin_e, uprobs, SYS1_QUANT_BUCKETS, false, 0.10);
    double p90 = clairic_cdf_quantile(lin_e, uprobs, SYS1_QUANT_BUCKETS, false, 0.90);
    TEST_ASSERT(fabs(med - 60.0) < 1e-6 && fabs(p10 - 12.0) < 1e-6 && fabs(p90 - 108.0) < 1e-6);

    /* 6. HTTP validation, 404 model_not_found, and singleton deterministic round-trip. */
    server hs;
    memset(&hs, 0, sizeof(hs));
    pthread_mutex_init(&hs.mu, NULL);
    int sv[2];
    http_request hreq;
    char *resp = NULL;

    /* 422 on missing state / questions */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    memset(&hreq, 0, sizeof(hreq));
    snprintf(hreq.method, sizeof(hreq.method), "POST");
    snprintf(hreq.path, sizeof(hreq.path), "/v1/systemone");
    hreq.body = "{}";
    hreq.body_len = strlen(hreq.body);
    TEST_ASSERT(server_try_handle_systemone_route(&hs, sv[0], &hreq));
    shutdown(sv[0], SHUT_WR);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "422 ") && strstr(resp, "\"detail\"") &&
                strstr(resp, "x-typesafe-request-id: req_"));
    free(resp); close(sv[0]); close(sv[1]);

    /* 404 model_not_found */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    hreq.body = "{\"state\":\"ok\",\"model\":\"no-such-model-xyz\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}";
    hreq.body_len = strlen(hreq.body);
    TEST_ASSERT(server_try_handle_systemone_route(&hs, sv[0], &hreq));
    shutdown(sv[0], SHUT_WR);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "404 ") && strstr(resp, "\"model_not_found\""));
    free(resp); close(sv[0]); close(sv[1]);

    /* Singleton deterministic choice without engine */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    hreq.body = "{\"state\":\"s\",\"questions\":{\"only\":{\"type\":\"choice\",\"instructions\":\"pick\",\"criteria\":{\"solo\":\"Only option\"}}}}";
    hreq.body_len = strlen(hreq.body);
    TEST_ASSERT(server_try_handle_systemone_route(&hs, sv[0], &hreq));
    shutdown(sv[0], SHUT_WR);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") && strstr(resp, "\"choice\":\"solo\"") &&
                strstr(resp, "x-typesafe-request-id: req_") &&
                strstr(resp, "\"output_tokens\":0"));
    free(resp); close(sv[0]); close(sv[1]);

    /* /v1/clairic & /v1/extract 422 on log min <= 0 & missing fields */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    snprintf(hreq.path, sizeof(hreq.path), "/v1/clairic");
    hreq.body = "{\"state\":\"s\",\"fields\":{\"e\":{\"type\":\"estimate\",\"min\":0,\"max\":10,\"scale\":\"log\"}}}";
    hreq.body_len = strlen(hreq.body);
    TEST_ASSERT(server_try_handle_systemone_route(&hs, sv[0], &hreq));
    shutdown(sv[0], SHUT_WR);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "422 ") && strstr(resp, "log scale requires min > 0"));
    free(resp); close(sv[0]); close(sv[1]);

    /* /v1/extract 404 model_not_found */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    snprintf(hreq.path, sizeof(hreq.path), "/v1/extract");
    hreq.body = "{\"model\":\"missing-model\",\"state\":\"s\",\"fields\":{\"d\":{\"type\":\"date\"}}}";
    hreq.body_len = strlen(hreq.body);
    TEST_ASSERT(server_try_handle_systemone_route(&hs, sv[0], &hreq));
    shutdown(sv[0], SHUT_WR);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "404 ") && strstr(resp, "\"model_not_found\""));
    free(resp); close(sv[0]); close(sv[1]);

    pthread_mutex_destroy(&hs.mu);
}

#endif /* DS4_SYSTEMONE_TESTS */
