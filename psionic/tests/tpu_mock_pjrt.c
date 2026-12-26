/* Firm reason: 5 (minimal mock OpenXLA PJRT C API shared library used solely by
   psionic/tests/tpu_host_test.c and psionic/tests/tpu_ergo_loader_test.c to test
   dlopen -> GetPjrtApi -> Layouts Extension -> Compile -> Serialize ->
   DeserializeAndLoad -> Zero-Copy Compiled-Layout Upload -> Execute (sync + async)
   -> Distributed KV Store -> MemoryStats against vendored official OpenXLA
   pjrt_c_api.h + pjrt_c_api_layouts_extension.h without Cloud TPU hardware). */
#include "tpu-host.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct MockError {
    PJRT_Error base;
    PJRT_Error_Code code;
    char message[256];
} MockError;

struct PJRT_Event {
    int ready;
};

struct PJRT_DeviceDescription {
    int id;
    char kind[64];
};

struct PJRT_Device {
    struct PJRT_DeviceDescription desc;
    int64_t bytes_in_use;
    int64_t bytes_limit;
};

struct PJRT_Client {
    struct PJRT_Device devices[8];
    PJRT_Device *device_ptrs[8];
    size_t num_devices;
    int process_index;
};

struct PJRT_Layouts_MemoryLayout {
    char serialized[128];
};

struct PJRT_Layouts_SerializedLayout {
    char *bytes;
    size_t len;
};

struct PJRT_Buffer {
    struct PJRT_Device *device;
    PJRT_Buffer_Type dtype;
    int64_t dims[8];
    size_t num_dims;
    size_t byte_size;
    int deleted;
    int has_custom_layout;
    PtMemoryLayout layout;
    uint8_t *data;
};

#define MOCK_MAX_PARAMS 128

struct PJRT_Executable {
    char *mlir;
    size_t mlir_len;
    int is_add;
    int is_ici;
    int is_zealot_train;
    int is_zealot_distill;
    int has_alias;
    int has_unpinned_4d_u8;
    size_t num_params;
    struct PJRT_Layouts_MemoryLayout param_layout_storage[MOCK_MAX_PARAMS];
    PJRT_Layouts_MemoryLayout *param_layout_ptrs[MOCK_MAX_PARAMS];
};

struct PJRT_LoadedExecutable {
    struct PJRT_Executable inner;
    PJRT_LogicalDeviceIds logical_ids[8];
    size_t num_logical_ids;
};

struct PJRT_SerializedExecutable {
    uint8_t *bytes;
    size_t len;
};

static PJRT_Error *mock_err(PJRT_Error_Code code, const char *msg) {
    MockError *e = (MockError *)calloc(1, sizeof *e);
    if (!e) return NULL;
    e->code = code;
    snprintf(e->message, sizeof e->message, "%s", msg ? msg : "error");
    return &e->base;
}

static size_t dtype_bytes(PJRT_Buffer_Type t) {
    switch (t) {
        case PJRT_Buffer_Type_S8:
        case PJRT_Buffer_Type_U8:
        case PJRT_Buffer_Type_PRED:
        case PJRT_Buffer_Type_F8E5M2:
        case PJRT_Buffer_Type_F8E4M3FN:
        case PJRT_Buffer_Type_F4E2M1FN: return 1;
        case PJRT_Buffer_Type_S16:
        case PJRT_Buffer_Type_U16:
        case PJRT_Buffer_Type_F16:
        case PJRT_Buffer_Type_BF16: return 2;
        case PJRT_Buffer_Type_S32:
        case PJRT_Buffer_Type_U32:
        case PJRT_Buffer_Type_F32: return 4;
        case PJRT_Buffer_Type_S64:
        case PJRT_Buffer_Type_U64:
        case PJRT_Buffer_Type_F64:
        case PJRT_Buffer_Type_C64: return 8;
        case PJRT_Buffer_Type_C128: return 16;
        default: return 0;
    }
}

static void format_mock_layout_string(PtMemoryLayout *l) {
    char *p = l->serialized;
    size_t rem = sizeof l->serialized;
    int w = snprintf(p, rem, "{");
    if (w < 0 || (size_t)w >= rem) return;
    p += w;
    rem -= (size_t)w;
    for (size_t i = 0; i < l->minor_to_major_size; i++) {
        w = snprintf(p, rem, "%s%lld", i ? "," : "", (long long)l->minor_to_major[i]);
        if (w < 0 || (size_t)w >= rem) return;
        p += w;
        rem -= (size_t)w;
    }
    if (l->num_tiles > 0) {
        w = snprintf(p, rem, ":T");
        if (w < 0 || (size_t)w >= rem) return;
        p += w;
        rem -= (size_t)w;
        size_t off = 0;
        for (size_t t = 0; t < l->num_tiles; t++) {
            w = snprintf(p, rem, "(");
            if (w < 0 || (size_t)w >= rem) return;
            p += w;
            rem -= (size_t)w;
            for (size_t j = 0; j < l->tile_dim_sizes[t]; j++) {
                w = snprintf(p, rem, "%s%lld", j ? "," : "", (long long)l->tile_dims[off + j]);
                if (w < 0 || (size_t)w >= rem) return;
                p += w;
                rem -= (size_t)w;
            }
            off += l->tile_dim_sizes[t];
            w = snprintf(p, rem, ")");
            if (w < 0 || (size_t)w >= rem) return;
            p += w;
            rem -= (size_t)w;
        }
    }
    (void)snprintf(p, rem, "}");
}

static void set_default_row_major_layout(PtMemoryLayout *l, size_t num_dims) {
    memset(l, 0, sizeof *l);
    l->valid = true;
    l->minor_to_major_size = num_dims;
    for (size_t i = 0; i < num_dims; i++) {
        l->minor_to_major[i] = (int64_t)(num_dims - 1 - i);
    }
    if (num_dims >= 2) {
        l->num_tiles = 1;
        l->tile_dim_sizes[0] = 2;
        l->tile_dims[0] = 8;
        l->tile_dims[1] = 128;
    }
    format_mock_layout_string(l);
}

/* Parse func.func @main(...) parameter list in StableHLO MLIR to populate
   realistic XLA TPU parameter layouts (including {2,3,1,0:T(8,128)(4,1)} on 4D u8
   MXFP4 weight tensors and honoring explicit mhlo.layout_mode = "{...}" pins). */
static void mock_populate_exec_metadata(struct PJRT_Executable *ex) {
    ex->is_add = strstr(ex->mlir, "stablehlo.add") != NULL;
    ex->is_ici = strstr(ex->mlir, "psionic_tpu_ici_gate") != NULL;
    ex->is_zealot_train = strstr(ex->mlir, "module @psionic_zealot_pretrain_step") != NULL;
    ex->is_zealot_distill = strstr(ex->mlir, "module @psionic_zealot_distill_qat_step") != NULL;
    ex->has_alias = strstr(ex->mlir, "tf.aliasing_output") != NULL;
    ex->has_unpinned_4d_u8 = 0;
    ex->num_params = 0;

    const char *fn = strstr(ex->mlir, "func.func @main(");
    if (!fn) fn = strstr(ex->mlir, "func.func public @main(");
    if (!fn) return;
    const char *p = strchr(fn, '(');
    if (!p) return;
    p++;

    int paren_depth = 1;
    int brace_depth = 0;
    int angle_depth = 0;
    const char *seg_start = p;

    while (*p && paren_depth > 0) {
        char c = *p;
        if (c == '<') angle_depth++;
        else if (c == '>' && angle_depth > 0) angle_depth--;
        else if (c == '{') brace_depth++;
        else if (c == '}' && brace_depth > 0) brace_depth--;
        else if (c == '(' && brace_depth == 0 && angle_depth == 0) paren_depth++;
        else if (c == ')' && brace_depth == 0 && angle_depth == 0) {
            paren_depth--;
            if (paren_depth > 0) { p++; continue; }
        }

        if ((c == ',' && paren_depth == 1 && brace_depth == 0 && angle_depth == 0) ||
            (c == ')' && paren_depth == 0)) {
            size_t len = (size_t)(p - seg_start);
            while (len > 0 && isspace((unsigned char)*seg_start)) { seg_start++; len--; }
            if (len > 0 && *seg_start == '%' && ex->num_params < MOCK_MAX_PARAMS) {
                char seg[512];
                size_t clen = len < sizeof(seg) - 1 ? len : sizeof(seg) - 1;
                memcpy(seg, seg_start, clen);
                seg[clen] = '\0';

                /* Determine tensor rank and element type from tensor<...>. */
                size_t rank = 0;
                int is_u8 = 0;
                const char *tlt = strstr(seg, "tensor<");
                if (tlt) {
                    tlt += 7;
                    const char *tgt = strchr(tlt, '>');
                    if (tgt && tgt > tlt) {
                        /* Count 'x' separators between dimension numbers and dtype. */
                        size_t xs = 0;
                        for (const char *q = tlt; q < tgt; q++) {
                            if (*q == 'x') xs++;
                        }
                        rank = xs;
                        if (tgt - tlt >= 2 && memcmp(tgt - 2, "u8", 2) == 0) {
                            is_u8 = 1;
                        }
                    }
                }

                /* Check mhlo.layout_mode attribute if present. */
                char pinned[128] = {0};
                int has_layout_mode = 0;
                const char *lm = strstr(seg, "mhlo.layout_mode");
                if (lm) {
                    has_layout_mode = 1;
                    const char *q1 = strchr(lm, '"');
                    if (q1) {
                        q1++;
                        const char *q2 = strchr(q1, '"');
                        if (q2 && q2 > q1) {
                            size_t sl = (size_t)(q2 - q1);
                            if (sl < sizeof pinned) {
                                memcpy(pinned, q1, sl);
                                pinned[sl] = '\0';
                            }
                        }
                    }
                }

                size_t idx = ex->num_params++;
                if (pinned[0] == '{') {
                    snprintf(ex->param_layout_storage[idx].serialized,
                             sizeof ex->param_layout_storage[idx].serialized,
                             "%s", pinned);
                } else if (rank == 4 && is_u8) {
                    /* Simulate XLA TPU choosing {2,3,1,0:T(8,128)(4,1)} on 4D u8 MXFP4 weights.
                       When mhlo.layout_mode is omitted, XLA leaves the parameter as {3,2,1,0}
                       and inserts an internal HBM copy spike (has_unpinned_4d_u8 = 1). */
                    if (has_layout_mode && strcmp(pinned, "auto") == 0) {
                        snprintf(ex->param_layout_storage[idx].serialized,
                                 sizeof ex->param_layout_storage[idx].serialized,
                                 "{2,3,1,0:T(8,128)(4,1)}");
                    } else {
                        ex->has_unpinned_4d_u8 = 1;
                        snprintf(ex->param_layout_storage[idx].serialized,
                                 sizeof ex->param_layout_storage[idx].serialized,
                                 "{3,2,1,0:T(8,128)(4,1)}");
                    }
                } else {
                    PtMemoryLayout def;
                    set_default_row_major_layout(&def, rank);
                    snprintf(ex->param_layout_storage[idx].serialized,
                             sizeof ex->param_layout_storage[idx].serialized,
                             "%s", def.serialized);
                }
                ex->param_layout_ptrs[idx] = &ex->param_layout_storage[idx];
            }
            seg_start = p + 1;
        }
        if (paren_depth == 0) break;
        p++;
    }
}

static void mock_error_destroy(PJRT_Error_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Error_Destroy_Args_STRUCT_SIZE) return;
    free(a->error);
}

static void mock_error_message(PJRT_Error_Message_Args *a) {
    if (!a || a->struct_size < PJRT_Error_Message_Args_STRUCT_SIZE || !a->error) return;
    const MockError *e = (const MockError *)a->error;
    a->message = e->message;
    a->message_size = strlen(e->message);
}

static PJRT_Error *mock_error_get_code(PJRT_Error_GetCode_Args *a) {
    if (!a || a->struct_size < PJRT_Error_GetCode_Args_STRUCT_SIZE || !a->error) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Error_GetCode args");
    }
    const MockError *e = (const MockError *)a->error;
    a->code = e->code;
    return NULL;
}

static PJRT_Error *mock_plugin_init(PJRT_Plugin_Initialize_Args *a) {
    if (!a || a->struct_size < PJRT_Plugin_Initialize_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Plugin_Initialize struct_size");
    }
    return NULL;
}

static PJRT_Error *mock_event_destroy(PJRT_Event_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Event_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Event_Destroy struct_size");
    }
    free(a->event);
    return NULL;
}

static PJRT_Error *mock_event_is_ready(PJRT_Event_IsReady_Args *a) {
    if (!a || a->struct_size < PJRT_Event_IsReady_Args_STRUCT_SIZE || !a->event) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Event_IsReady args");
    }
    a->is_ready = a->event->ready != 0;
    return NULL;
}

static PJRT_Error *mock_event_await(PJRT_Event_Await_Args *a) {
    if (!a || a->struct_size < PJRT_Event_Await_Args_STRUCT_SIZE || !a->event) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Event_Await args");
    }
    a->event->ready = 1;
    return NULL;
}

static PJRT_Error *mock_client_create(PJRT_Client_Create_Args *a) {
    if (!a || a->struct_size < PJRT_Client_Create_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Client_Create struct_size");
    }
    int64_t node_id = 0;
    int64_t num_nodes = 1;
    for (size_t i = 0; i < a->num_options && a->create_options; i++) {
        const PJRT_NamedValue *nv = &a->create_options[i];
        if (nv->name && nv->name_size == 7 && memcmp(nv->name, "node_id", 7) == 0 &&
            nv->type == PJRT_NamedValue_kInt64) {
            node_id = nv->int64_value;
        } else if (nv->name && nv->name_size == 9 && memcmp(nv->name, "num_nodes", 9) == 0 &&
                   nv->type == PJRT_NamedValue_kInt64) {
            num_nodes = nv->int64_value;
        }
    }

    /* When num_nodes > 1, exercise PJRT_KeyValuePutCallback + PJRT_KeyValueGetCallback! */
    if (num_nodes > 1) {
        if (!a->kv_put_callback || !a->kv_get_callback) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "num_nodes > 1 requires kv callbacks");
        }
        char key[64], val[64];
        snprintf(key, sizeof key, "mock_topo_node_%lld", (long long)node_id);
        snprintf(val, sizeof val, "ready:%lld/%lld", (long long)node_id, (long long)num_nodes);

        PJRT_KeyValuePutCallback_Args pa;
        memset(&pa, 0, sizeof pa);
        pa.struct_size = PJRT_KeyValuePutCallback_Args_STRUCT_SIZE;
        pa.key = key;
        pa.key_size = strlen(key);
        pa.value = val;
        pa.value_size = strlen(val);
        pa.user_arg = a->kv_put_user_arg;
        PJRT_Error *pe = a->kv_put_callback(&pa);
        if (pe) {
            if (pa.callback_error) free(pa.callback_error);
            return mock_err(PJRT_Error_Code_INTERNAL, "kv_put_callback failed");
        }

        PJRT_KeyValueGetCallback_Args ga;
        memset(&ga, 0, sizeof ga);
        ga.struct_size = PJRT_KeyValueGetCallback_Args_STRUCT_SIZE;
        ga.key = key;
        ga.key_size = strlen(key);
        ga.timeout_in_ms = 2000;
        ga.user_arg = a->kv_get_user_arg;
        PJRT_Error *ge = a->kv_get_callback(&ga);
        if (ge || !ga.value || ga.value_size != strlen(val) ||
            memcmp(ga.value, val, ga.value_size) != 0) {
            if (ga.value_deleter_callback) ga.value_deleter_callback(ga.value);
            if (ga.callback_error) free(ga.callback_error);
            return mock_err(PJRT_Error_Code_INTERNAL, "kv_get_callback roundtrip mismatch");
        }
        if (ga.value_deleter_callback) ga.value_deleter_callback(ga.value);
    }

    PJRT_Client *c = (PJRT_Client *)calloc(1, sizeof *c);
    if (!c) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    c->process_index = (int)node_id;
    const char *mode = getenv("OA_MOCK_PJRT_BAD_ABI");
    /* v7x-4 exposes 8 PJRT addressable devices (2 per chip, 96 GiB HBM each). */
    c->num_devices = (mode && strcmp(mode, "no_devices") == 0) ? 0 : 8;
    const char *kind_ov = getenv("OA_MOCK_PJRT_DEVICE_KIND");
    const char *use_kind = (kind_ov && kind_ov[0]) ? kind_ov : "TPU v7x (mock)";
    for (size_t i = 0; i < 8; i++) {
        c->devices[i].desc.id = (int)(node_id * 8 + (int64_t)i);
        snprintf(c->devices[i].desc.kind, sizeof c->devices[i].desc.kind, "%s", use_kind);
        c->devices[i].bytes_in_use = 0;
        c->devices[i].bytes_limit = 94LL * 1024LL * 1024LL * 1024LL;
        c->device_ptrs[i] = &c->devices[i];
    }
    a->client = c;
    return NULL;
}

static PJRT_Error *mock_client_destroy(PJRT_Client_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Client_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Client_Destroy struct_size");
    }
    free(a->client);
    return NULL;
}

static PJRT_Error *mock_client_platform_name(PJRT_Client_PlatformName_Args *a) {
    if (!a || a->struct_size < PJRT_Client_PlatformName_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PlatformName args");
    }
    a->platform_name = "tpu";
    a->platform_name_size = 3;
    return NULL;
}

static PJRT_Error *mock_client_process_index(PJRT_Client_ProcessIndex_Args *a) {
    if (!a || a->struct_size < PJRT_Client_ProcessIndex_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad ProcessIndex args");
    }
    a->process_index = a->client->process_index;
    return NULL;
}

static PJRT_Error *mock_client_platform_version(PJRT_Client_PlatformVersion_Args *a) {
    if (!a || a->struct_size < PJRT_Client_PlatformVersion_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PlatformVersion args");
    }
    const char *ver_ov = getenv("OA_MOCK_PJRT_PLATFORM_VERSION");
    a->platform_version = (ver_ov && ver_ov[0]) ? ver_ov : "mock-libtpu-0.120";
    a->platform_version_size = strlen(a->platform_version);
    return NULL;
}

static PJRT_Error *mock_client_devices(PJRT_Client_Devices_Args *a) {
    if (!a || a->struct_size < PJRT_Client_Devices_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Devices args");
    }
    a->devices = a->client->device_ptrs;
    a->num_devices = a->client->num_devices;
    return NULL;
}

static PJRT_Error *mock_client_addressable_devices(PJRT_Client_AddressableDevices_Args *a) {
    if (!a || a->struct_size < PJRT_Client_AddressableDevices_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad AddressableDevices args");
    }
    a->addressable_devices = a->client->device_ptrs;
    a->num_addressable_devices = a->client->num_devices;
    return NULL;
}

static PJRT_Error *mock_device_get_desc(PJRT_Device_GetDescription_Args *a) {
    if (!a || a->struct_size < PJRT_Device_GetDescription_Args_STRUCT_SIZE || !a->device) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Device_GetDescription args");
    }
    a->device_description = &a->device->desc;
    return NULL;
}

static PJRT_Error *mock_desc_id(PJRT_DeviceDescription_Id_Args *a) {
    if (!a || a->struct_size < PJRT_DeviceDescription_Id_Args_STRUCT_SIZE || !a->device_description) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad DeviceDescription_Id args");
    }
    a->id = a->device_description->id;
    return NULL;
}

static PJRT_Error *mock_desc_kind(PJRT_DeviceDescription_Kind_Args *a) {
    if (!a || a->struct_size < PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE || !a->device_description) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad DeviceDescription_Kind args");
    }
    a->device_kind = a->device_description->kind;
    a->device_kind_size = strlen(a->device_description->kind);
    return NULL;
}

static PJRT_Error *mock_device_memory_stats(PJRT_Device_MemoryStats_Args *a) {
    if (!a || a->struct_size < PJRT_Device_MemoryStats_Args_STRUCT_SIZE || !a->device) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Device_MemoryStats args");
    }
    const char *mode = getenv("OA_MOCK_PJRT_BAD_ABI");
    if (mode && strcmp(mode, "memstats_unimpl") == 0) {
        return mock_err(PJRT_Error_Code_UNIMPLEMENTED, "Device_MemoryStats unimplemented");
    }
    a->bytes_in_use = a->device->bytes_in_use;
    a->bytes_limit = a->device->bytes_limit;
    a->bytes_limit_is_set = true;
    a->peak_bytes_in_use = a->device->bytes_in_use;
    a->peak_bytes_in_use_is_set = true;
    return NULL;
}

static PJRT_Error *mock_buffer_from_host(PJRT_Client_BufferFromHostBuffer_Args *a) {
    if (!a || a->struct_size < PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE || !a->client || !a->device || !a->data) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad BufferFromHostBuffer args");
    }
    if (a->num_dims > 8) return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "rank > 8");
    size_t elem = dtype_bytes(a->type);
    if (elem == 0) return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "unsupported dtype");
    size_t count = 1;
    for (size_t i = 0; i < a->num_dims; i++) {
        if (a->dims[i] < 0) return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "negative dim");
        count *= (size_t)a->dims[i];
    }

    PtMemoryLayout parsed_layout;
    int has_custom = 0;
    if (a->device_layout) {
        if (a->device_layout->struct_size < PJRT_Buffer_MemoryLayout_STRUCT_SIZE ||
            a->device_layout->type != PJRT_Buffer_MemoryLayout_Type_Tiled ||
            a->device_layout->tiled.struct_size < PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE ||
            a->device_layout->tiled.minor_to_major_size != a->num_dims ||
            (a->num_dims > 0 && !a->device_layout->tiled.minor_to_major)) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "invalid device_layout in BufferFromHostBuffer");
        }
        memset(&parsed_layout, 0, sizeof parsed_layout);
        parsed_layout.valid = true;
        parsed_layout.minor_to_major_size = a->num_dims;
        for (size_t i = 0; i < a->num_dims; i++) {
            parsed_layout.minor_to_major[i] = a->device_layout->tiled.minor_to_major[i];
        }
        parsed_layout.num_tiles = a->device_layout->tiled.num_tiles;
        size_t off = 0;
        for (size_t t = 0; t < parsed_layout.num_tiles; t++) {
            size_t sz = a->device_layout->tiled.tile_dim_sizes[t];
            if (t >= PT_MAX_LAYOUT_TILES || off + sz > PT_MAX_TILE_DIMS) {
                return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "too many tile dims");
            }
            parsed_layout.tile_dim_sizes[t] = sz;
            for (size_t j = 0; j < sz; j++) {
                parsed_layout.tile_dims[off + j] = a->device_layout->tiled.tile_dims[off + j];
            }
            off += sz;
        }
        format_mock_layout_string(&parsed_layout);
        has_custom = 1;
    } else {
        set_default_row_major_layout(&parsed_layout, a->num_dims);
    }

    size_t bytes = count * elem;
    PJRT_Buffer *b = (PJRT_Buffer *)calloc(1, sizeof *b);
    if (!b) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    b->data = (uint8_t *)malloc(bytes ? bytes : 1);
    if (!b->data) { free(b); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    /* Logical tensor values remain preserved regardless of physical device layout;
       ToHostBuffer reconstructs row-major host bytes. */
    if (bytes) memcpy(b->data, a->data, bytes);
    b->device = a->device;
    b->dtype = a->type;
    b->num_dims = a->num_dims;
    for (size_t i = 0; i < a->num_dims; i++) b->dims[i] = a->dims[i];
    b->byte_size = bytes;
    b->has_custom_layout = has_custom;
    b->layout = parsed_layout;
    a->device->bytes_in_use += (int64_t)bytes;

    PJRT_Event *ev = (PJRT_Event *)calloc(1, sizeof *ev);
    if (!ev) {
        a->device->bytes_in_use -= (int64_t)bytes;
        free(b->data);
        free(b);
        return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    }
    ev->ready = 1;
    a->done_with_host_buffer = ev;
    a->buffer = b;
    return NULL;
}

static PJRT_Error *mock_buffer_destroy(PJRT_Buffer_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_Destroy struct_size");
    }
    if (a->buffer) {
        if (a->buffer->device && !a->buffer->deleted) {
            a->buffer->device->bytes_in_use -= (int64_t)a->buffer->byte_size;
        }
        free(a->buffer->data);
        free(a->buffer);
    }
    return NULL;
}

static PJRT_Error *mock_buffer_is_deleted(PJRT_Buffer_IsDeleted_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_IsDeleted args");
    }
    a->is_deleted = a->buffer->deleted != 0;
    return NULL;
}

static PJRT_Error *mock_buffer_element_type(PJRT_Buffer_ElementType_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_ElementType_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_ElementType args");
    }
    a->type = a->buffer->dtype;
    return NULL;
}

static PJRT_Error *mock_buffer_dims(PJRT_Buffer_Dimensions_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_Dimensions_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_Dimensions args");
    }
    a->dims = a->buffer->dims;
    a->num_dims = a->buffer->num_dims;
    return NULL;
}

static PJRT_Error *mock_buffer_size(PJRT_Buffer_OnDeviceSizeInBytes_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_OnDeviceSizeInBytes args");
    }
    a->on_device_size_in_bytes = a->buffer->byte_size;
    return NULL;
}

static PJRT_Error *mock_buffer_get_memory_layout(PJRT_Buffer_GetMemoryLayout_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_GetMemoryLayout args");
    }
    a->layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
    a->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
    a->layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
    a->layout.tiled.minor_to_major = a->buffer->layout.minor_to_major;
    a->layout.tiled.minor_to_major_size = a->buffer->layout.minor_to_major_size;
    a->layout.tiled.tile_dims = a->buffer->layout.tile_dims;
    a->layout.tiled.tile_dim_sizes = a->buffer->layout.tile_dim_sizes;
    a->layout.tiled.num_tiles = a->buffer->layout.num_tiles;
    return NULL;
}

static PJRT_Error *mock_buffer_to_host(PJRT_Buffer_ToHostBuffer_Args *a) {
    if (!a || a->struct_size < PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE || !a->src) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Buffer_ToHostBuffer args");
    }
    if (a->host_layout) {
        if (a->host_layout->struct_size < PJRT_Buffer_MemoryLayout_STRUCT_SIZE ||
            a->host_layout->type != PJRT_Buffer_MemoryLayout_Type_Tiled ||
            a->host_layout->tiled.struct_size < PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE ||
            a->host_layout->tiled.minor_to_major_size != a->src->num_dims ||
            !a->host_layout->tiled.minor_to_major) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad host_layout in Buffer_ToHostBuffer");
        }
        for (size_t i = 0; i < a->src->num_dims; i++) {
            if (a->host_layout->tiled.minor_to_major[i] != (int64_t)(a->src->num_dims - 1 - i)) {
                return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "expected row-major host_layout");
            }
        }
    }
    if (!a->dst) {
        a->dst_size = a->src->byte_size;
        return NULL;
    }
    if (a->dst_size < a->src->byte_size) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "destination host buffer too small");
    }
    if (a->src->byte_size) memcpy(a->dst, a->src->data, a->src->byte_size);
    PJRT_Event *ev = (PJRT_Event *)calloc(1, sizeof *ev);
    if (!ev) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    ev->ready = 1;
    a->event = ev;
    return NULL;
}

static PJRT_Error *mock_client_compile(PJRT_Client_Compile_Args *a) {
    if (!a || a->struct_size < PJRT_Client_Compile_Args_STRUCT_SIZE || !a->client || !a->program) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Client_Compile args");
    }
    if (a->program->struct_size < PJRT_Program_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad PJRT_Program struct_size");
    }
    if (!a->program->format || a->program->format_size != 4 || memcmp(a->program->format, "mlir", 4) != 0) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "expected program format \"mlir\"");
    }
    if (!a->compile_options || a->compile_options_size < 6 ||
        (uint8_t)a->compile_options[0] != 0x1au) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "missing or invalid CompileOptionsProto");
    }
    if (!a->program->code || a->program->code_size < 8 || memcmp(a->program->code, "module @", 8) != 0) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "invalid StableHLO MLIR: expected module @");
    }
    PJRT_LoadedExecutable *lx = (PJRT_LoadedExecutable *)calloc(1, sizeof *lx);
    if (!lx) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    lx->inner.mlir = (char *)malloc(a->program->code_size + 1);
    if (!lx->inner.mlir) { free(lx); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    memcpy(lx->inner.mlir, a->program->code, a->program->code_size);
    lx->inner.mlir[a->program->code_size] = '\0';
    lx->inner.mlir_len = a->program->code_size;
    mock_populate_exec_metadata(&lx->inner);
    lx->num_logical_ids = a->client->num_devices;
    for (size_t d = 0; d < lx->num_logical_ids; d++) {
        lx->logical_ids[d].replica = a->client->devices[d].desc.id;
        lx->logical_ids[d].partition = 0;
    }
    a->executable = lx;
    return NULL;
}

static PJRT_Error *mock_loaded_exec_destroy(PJRT_LoadedExecutable_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad LoadedExecutable_Destroy struct_size");
    }
    if (a->executable) {
        free(a->executable->inner.mlir);
        free(a->executable);
    }
    return NULL;
}

static PJRT_Error *mock_loaded_exec_logical_ids(PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args *a) {
    if (!a || a->struct_size < PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args_STRUCT_SIZE || !a->executable) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad AddressableDeviceLogicalIds args");
    }
    a->addressable_device_logical_ids = a->executable->logical_ids;
    a->num_addressable_device_logical_ids = a->executable->num_logical_ids;
    return NULL;
}

static PJRT_Error *mock_loaded_exec_get(PJRT_LoadedExecutable_GetExecutable_Args *a) {
    if (!a || a->struct_size < PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE || !a->loaded_executable) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad LoadedExecutable_GetExecutable args");
    }
    PJRT_Executable *ex = (PJRT_Executable *)calloc(1, sizeof *ex);
    if (!ex) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    ex->mlir = (char *)malloc(a->loaded_executable->inner.mlir_len + 1);
    if (!ex->mlir) { free(ex); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    memcpy(ex->mlir, a->loaded_executable->inner.mlir, a->loaded_executable->inner.mlir_len + 1);
    ex->mlir_len = a->loaded_executable->inner.mlir_len;
    mock_populate_exec_metadata(ex);
    a->executable = ex;
    return NULL;
}

static PJRT_Error *mock_exec_destroy(PJRT_Executable_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Executable_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Executable_Destroy struct_size");
    }
    if (a->executable) {
        free(a->executable->mlir);
        free(a->executable);
    }
    return NULL;
}

static PJRT_Error *mock_exec_compiled_mem_stats(PJRT_Executable_GetCompiledMemoryStats_Args *a) {
    if (!a || a->struct_size < PJRT_STRUCT_SIZE(PJRT_Executable_GetCompiledMemoryStats_Args, host_temp_size_in_bytes) || !a->executable) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad GetCompiledMemoryStats args");
    }
    a->generated_code_size_in_bytes = 65536;
    a->argument_size_in_bytes = (int64_t)a->executable->num_params * 1024;
    a->output_size_in_bytes = 4096;
    a->alias_size_in_bytes = a->executable->has_alias ? 2048 : 0;
    /* Unpinned 4D u8 parameters trigger simulated layout-copy scratch spike! */
    a->temp_size_in_bytes = a->executable->has_unpinned_4d_u8 ? (8LL * 1024LL * 1024LL * 1024LL) : 4096;
    return NULL;
}

static PJRT_Error *mock_exec_optimized_program(PJRT_Executable_OptimizedProgram_Args *a) {
    if (!a || a->struct_size < PJRT_Executable_OptimizedProgram_Args_STRUCT_SIZE || !a->executable || !a->program) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad OptimizedProgram args");
    }
    a->program->format = "hlo";
    a->program->format_size = 3;
    if (!a->program->code) {
        a->program->code_size = a->executable->mlir_len;
        return NULL;
    }
    if (a->program->code_size < a->executable->mlir_len) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "OptimizedProgram buffer too small");
    }
    memcpy(a->program->code, a->executable->mlir, a->executable->mlir_len);
    a->program->code_size = a->executable->mlir_len;
    return NULL;
}

static void mock_serialized_deleter(PJRT_SerializedExecutable *se) {
    if (!se) return;
    free(se->bytes);
    free(se);
}

static PJRT_Error *mock_exec_serialize(PJRT_Executable_Serialize_Args *a) {
    if (!a || a->struct_size < PJRT_Executable_Serialize_Args_STRUCT_SIZE || !a->executable) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Executable_Serialize args");
    }
    static const char magic[8] = "PSPJRT1";
    size_t total = 8 + a->executable->mlir_len;
    PJRT_SerializedExecutable *se = (PJRT_SerializedExecutable *)calloc(1, sizeof *se);
    if (!se) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    se->bytes = (uint8_t *)malloc(total);
    if (!se->bytes) { free(se); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    memcpy(se->bytes, magic, 8);
    memcpy(se->bytes + 8, a->executable->mlir, a->executable->mlir_len);
    se->len = total;
    a->serialized_bytes = (const char *)se->bytes;
    a->serialized_bytes_size = se->len;
    a->serialized_executable = se;
    a->serialized_executable_deleter = mock_serialized_deleter;
    return NULL;
}

static PJRT_Error *mock_exec_deserialize(PJRT_Executable_DeserializeAndLoad_Args *a) {
    if (!a || a->struct_size < PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE || !a->client) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad DeserializeAndLoad args");
    }
    const char *rej = getenv("OA_MOCK_PJRT_REJECT_DESERIALIZE");
    if (rej && strcmp(rej, "1") == 0) {
        return mock_err(PJRT_Error_Code_FAILED_PRECONDITION, "PJRT driver version mismatch");
    }
    if (!a->serialized_executable || a->serialized_executable_size < 16 ||
        memcmp(a->serialized_executable, "PSPJRT1", 8) != 0) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "corrupt serialized PJRT payload");
    }
    size_t mlir_len = a->serialized_executable_size - 8;
    PJRT_LoadedExecutable *lx = (PJRT_LoadedExecutable *)calloc(1, sizeof *lx);
    if (!lx) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    lx->inner.mlir = (char *)malloc(mlir_len + 1);
    if (!lx->inner.mlir) { free(lx); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    memcpy(lx->inner.mlir, a->serialized_executable + 8, mlir_len);
    lx->inner.mlir[mlir_len] = '\0';
    lx->inner.mlir_len = mlir_len;
    mock_populate_exec_metadata(&lx->inner);
    lx->num_logical_ids = a->client->num_devices;
    for (size_t d = 0; d < lx->num_logical_ids; d++) {
        lx->logical_ids[d].replica = a->client->devices[d].desc.id;
        lx->logical_ids[d].partition = 0;
    }
    a->loaded_executable = lx;
    return NULL;
}

/* ---- PJRT_Layouts_Extension Mock Implementation ---- */

static PJRT_Error *mock_layouts_destroy(PJRT_Layouts_MemoryLayout_Destroy_Args *a) {
    if (!a || a->struct_size < PJRT_Layouts_MemoryLayout_Destroy_Args_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Layouts_MemoryLayout_Destroy args");
    }
    free(a->layout);
    return NULL;
}

static void mock_serialized_layout_deleter(PJRT_Layouts_SerializedLayout *sl) {
    if (!sl) return;
    free(sl->bytes);
    free(sl);
}

static PJRT_Error *mock_layouts_serialize(PJRT_Layouts_MemoryLayout_Serialize_Args *a) {
    if (!a || a->struct_size < PJRT_Layouts_MemoryLayout_Serialize_Args_STRUCT_SIZE || !a->layout) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Layouts_MemoryLayout_Serialize args");
    }
    size_t len = strlen(a->layout->serialized);
    PJRT_Layouts_SerializedLayout *sl = (PJRT_Layouts_SerializedLayout *)calloc(1, sizeof *sl);
    if (!sl) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    sl->bytes = (char *)malloc(len + 1);
    if (!sl->bytes) { free(sl); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
    memcpy(sl->bytes, a->layout->serialized, len + 1);
    sl->len = len;
    a->serialized_bytes = sl->bytes;
    a->serialized_bytes_size = sl->len;
    a->serialized_layout = sl;
    a->serialized_layout_deleter = mock_serialized_layout_deleter;
    return NULL;
}

static PJRT_Error *mock_layouts_buffer_layout(PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args *a) {
    if (!a || a->struct_size < PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args_STRUCT_SIZE || !a->buffer) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Layouts_PJRT_Buffer_MemoryLayout args");
    }
    PJRT_Layouts_MemoryLayout *ml = (PJRT_Layouts_MemoryLayout *)calloc(1, sizeof *ml);
    if (!ml) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
    snprintf(ml->serialized, sizeof ml->serialized, "%s", a->buffer->layout.serialized);
    a->layout = ml;
    return NULL;
}

static PJRT_Error *mock_layouts_exec_param_layouts(PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args *a) {
    if (!a || a->struct_size < PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args_STRUCT_SIZE || !a->executable) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad GetParameterLayouts args");
    }
    a->num_parameters = a->executable->num_params;
    a->layouts = a->executable->param_layout_ptrs;
    return NULL;
}

static PJRT_Layouts_Extension g_mock_layouts_ext = {
    .base = {
        .struct_size = PJRT_Layouts_Extension_STRUCT_SIZE,
        .type = PJRT_Extension_Type_Layouts,
        .next = NULL
    },
    .PJRT_Layouts_MemoryLayout_Destroy = mock_layouts_destroy,
    .PJRT_Layouts_MemoryLayout_Serialize = mock_layouts_serialize,
    .PJRT_Layouts_PJRT_Client_GetDefaultLayout = NULL,
    .PJRT_Layouts_PJRT_Buffer_MemoryLayout = mock_layouts_buffer_layout,
    .PJRT_Layouts_PJRT_Topology_GetDefaultLayout = NULL,
    .PJRT_Layouts_PJRT_Executable_GetOutputLayouts = NULL,
    .PJRT_Layouts_PJRT_Executable_GetParameterLayouts = mock_layouts_exec_param_layouts
};

static int mock_is_non_donatable(const PJRT_ExecuteOptions *opts, int64_t arg_idx) {
    if (!opts || !opts->non_donatable_input_indices) return 0;
    for (size_t i = 0; i < opts->num_non_donatable_input_indices; i++) {
        if (opts->non_donatable_input_indices[i] == arg_idx) return 1;
    }
    return 0;
}

static PJRT_Buffer *mock_alloc_buf(struct PJRT_Device *dev, PJRT_Buffer_Type dtype,
                                   const int64_t *dims, size_t num_dims, size_t bytes) {
    PJRT_Buffer *out = (PJRT_Buffer *)calloc(1, sizeof *out);
    if (!out) return NULL;
    out->data = (uint8_t *)calloc(1, bytes ? bytes : 1);
    if (!out->data) { free(out); return NULL; }
    out->device = dev;
    out->dtype = dtype;
    out->num_dims = num_dims;
    for (size_t k = 0; k < num_dims; k++) out->dims[k] = dims[k];
    out->byte_size = bytes;
    set_default_row_major_layout(&out->layout, num_dims);
    dev->bytes_in_use += (int64_t)bytes;
    return out;
}

static PJRT_Error *mock_loaded_exec_execute(PJRT_LoadedExecutable_Execute_Args *a) {
    if (!a || a->struct_size < PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE || !a->executable || !a->options) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad Execute args");
    }
    if (a->options->struct_size < PJRT_ExecuteOptions_STRUCT_SIZE) {
        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad ExecuteOptions struct_size");
    }
    if (a->executable->inner.is_ici && a->num_args == 2) {
        size_t nd = a->num_devices;
        PJRT_Buffer *ar0 = a->argument_lists[0][0];
        PJRT_Buffer *ag0 = a->argument_lists[0][1];
        if (!ar0 || !ag0 || ar0->num_dims != 2 || ag0->num_dims != 2 ||
            ar0->dtype != PJRT_Buffer_Type_F32 || ag0->dtype != PJRT_Buffer_Type_F32) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad ICI inputs");
        }
        int64_t B = ag0->dims[0];
        int64_t local_n = ag0->dims[1];
        int64_t full_n = local_n * (int64_t)nd;
        if (ar0->dims[0] != B || ar0->dims[1] != full_n) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "ICI ar/ag shape mismatch");
        }
        size_t full_elems = (size_t)B * (size_t)full_n;
        float *sum_buf = (float *)calloc(full_elems, sizeof(float));
        float *gat_buf = (float *)calloc(full_elems, sizeof(float));
        if (!sum_buf || !gat_buf) { free(sum_buf); free(gat_buf); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
        for (size_t d = 0; d < nd; d++) {
            PJRT_Buffer *ba = a->argument_lists[d][0];
            PJRT_Buffer *bg = a->argument_lists[d][1];
            if (!ba || !bg || ba->deleted || bg->deleted ||
                ba->byte_size != ar0->byte_size || bg->byte_size != ag0->byte_size) {
                free(sum_buf); free(gat_buf);
                return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "bad/deleted per-device ICI input");
            }
            const float *pa = (const float *)ba->data;
            const float *pg = (const float *)bg->data;
            for (size_t i = 0; i < full_elems; i++) sum_buf[i] += pa[i];
            for (int64_t row = 0; row < B; row++) {
                memcpy(gat_buf + (size_t)row * (size_t)full_n + d * (size_t)local_n,
                       pg + (size_t)row * (size_t)local_n,
                       (size_t)local_n * sizeof(float));
            }
        }
        int64_t d2[2] = {B, full_n};
        int64_t d1[1] = {1};
        for (size_t d = 0; d < nd; d++) {
            struct PJRT_Device *dev = a->argument_lists[d][0]->device;
            PJRT_Buffer *o_ar = mock_alloc_buf(dev, PJRT_Buffer_Type_F32, d2, 2, full_elems * sizeof(float));
            PJRT_Buffer *o_ag = mock_alloc_buf(dev, PJRT_Buffer_Type_F32, d2, 2, full_elems * sizeof(float));
            PJRT_Buffer *o_id = mock_alloc_buf(dev, PJRT_Buffer_Type_S32, d1, 1, sizeof(int32_t));
            if (!o_ar || !o_ag || !o_id) {
                free(sum_buf); free(gat_buf);
                return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
            }
            memcpy(o_ar->data, sum_buf, full_elems * sizeof(float));
            memcpy(o_ag->data, gat_buf, full_elems * sizeof(float));
            int32_t rid = (int32_t)d;
            memcpy(o_id->data, &rid, sizeof rid);
            a->output_lists[d][0] = o_ar;
            a->output_lists[d][1] = o_ag;
            a->output_lists[d][2] = o_id;
            if (a->device_complete_events) {
                PJRT_Event *ev = (PJRT_Event *)calloc(1, sizeof *ev);
                if (!ev) { free(sum_buf); free(gat_buf); return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom"); }
                ev->ready = 0;
                a->device_complete_events[d] = ev;
            }
        }
        free(sum_buf);
        free(gat_buf);
        return NULL;
    }

    /* C-API mock stub for @psionic_zealot_pretrain_step (14 args: 7 donated state + 7 batch/hp)
       and @psionic_zealot_distill_qat_step (14 args: 5 donated state + 9 batch/teacher/hp):
       validates non-deleted ring inputs, simulates donated state + stepwise f32 EMA updates +
       SkipStep (hp[4] loss spike / hp[7] grad_norm) freeze guard, and populates tensor<4xf32> metrics.
       Not a numerical StableHLO evaluator. */
    if ((a->executable->inner.is_zealot_train && a->num_args == 14) ||
        (a->executable->inner.is_zealot_distill && a->num_args == 14)) {
        const int is_train = a->executable->inner.is_zealot_train;
        const size_t n_state = is_train ? 7 : 5;
        const size_t tok_arg = is_train ? 7 : 5;
        const size_t min_hp_floats = is_train ? 8 : 6;
        size_t nd = a->num_devices;
        double tok_sig = 0.0;
        for (size_t d = 0; d < nd; d++) {
            for (size_t k = 0; k < a->num_args; k++) {
                PJRT_Buffer *b = a->argument_lists[d][k];
                if (!b || b->deleted) {
                    return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "NULL or deleted Zealot step input buffer");
                }
            }
            PJRT_Buffer *b_tok = a->argument_lists[d][tok_arg];
            size_t n_tok = b_tok->byte_size / sizeof(int32_t);
            const int32_t *pt = (const int32_t *)b_tok->data;
            size_t lim = n_tok < 16 ? n_tok : 16;
            for (size_t i = 0; i < lim; i++) tok_sig += (double)(pt[i] & 0xff);
        }
        PJRT_Buffer *b_hp0 = a->argument_lists[0][a->num_args - 1];
        if (b_hp0->byte_size < min_hp_floats * sizeof(float)) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "Zealot hp buffer too small");
        }
        const float *hp = (const float *)b_hp0->data;
        float lr_m = hp[0], lr_a = hp[1], sp_lim = hp[4];
        float beta_ema = is_train ? hp[6] : 0.0f;
        float gn_lim   = is_train ? hp[7] : 0.0f;
        const float *w0 = (const float *)a->argument_lists[0][0]->data;
        float mock_loss = (float)(2.5 + 0.0005 * (tok_sig / (double)nd)) + 0.01f * (w0[0] >= 0.0f ? w0[0] : -w0[0]);
        float valid_cnt = 32.0f * (float)nd;
        float grad_norm = (float)(0.5 + 0.0002 * (tok_sig / (double)nd));
        int skip = !(mock_loss >= 0.0f && mock_loss <= 1.0e6f) ||
                   !(grad_norm >= 0.0f && grad_norm <= 1.0e6f) ||
                   (sp_lim > 0.0f && mock_loss > sp_lim) ||
                   (is_train && gn_lim > 0.0f && grad_norm > gn_lim);

        int64_t met_dims[1] = {4};
        for (size_t d = 0; d < nd; d++) {
            for (size_t s_idx = 0; s_idx < 5; s_idx++) {
                PJRT_Buffer *src = a->argument_lists[d][s_idx];
                PJRT_Buffer *dst = mock_alloc_buf(src->device, src->dtype, src->dims, src->num_dims, src->byte_size);
                if (!dst) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
                if (src->byte_size > 0) memcpy(dst->data, src->data, src->byte_size);
                if (!skip && src->dtype == PJRT_Buffer_Type_F32) {
                    size_t nf = src->byte_size / sizeof(float);
                    size_t upd_n = nf < 64 ? nf : 64;
                    float *df = (float *)dst->data;
                    float rate = (s_idx <= 1) ? lr_m : lr_a;
                    for (size_t i = 0; i < upd_n; i++) {
                        df[i] -= rate * 0.001f * (float)(i + 1) * grad_norm;
                    }
                }
                if (a->executable->inner.has_alias && !mock_is_non_donatable(a->options, (int64_t)s_idx)) {
                    src->device->bytes_in_use -= (int64_t)src->byte_size;
                    src->deleted = 1;
                }
                a->output_lists[d][s_idx] = dst;
            }
            if (is_train) {
                /* Donated HBM EMA buffers: [5] = d_w_tr_ema (tracks [0] = d_w_tr), [6] = d_w_hd_ema (tracks [2] = d_w_hd).
                   Frozen bit-identically when SkipStep triggers! */
                const size_t raw_pair[2] = {0, 2};
                for (size_t e_idx = 0; e_idx < 2; e_idx++) {
                    size_t s_idx = 5 + e_idx;
                    PJRT_Buffer *src = a->argument_lists[d][s_idx];
                    PJRT_Buffer *w_new_buf = a->output_lists[d][raw_pair[e_idx]];
                    if (src->byte_size != w_new_buf->byte_size || src->dtype != PJRT_Buffer_Type_F32) {
                        return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "EMA buffer shape/dtype mismatch");
                    }
                    PJRT_Buffer *dst = mock_alloc_buf(src->device, src->dtype, src->dims, src->num_dims, src->byte_size);
                    if (!dst) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
                    if (src->byte_size > 0) memcpy(dst->data, src->data, src->byte_size);
                    if (!skip) {
                        size_t nf = src->byte_size / sizeof(float);
                        float *ef = (float *)dst->data;
                        const float *wf = (const float *)w_new_buf->data;
                        float omb = 1.0f - beta_ema;
                        for (size_t i = 0; i < nf; i++) {
                            ef[i] = beta_ema * ef[i] + omb * wf[i];
                        }
                    }
                    if (a->executable->inner.has_alias && !mock_is_non_donatable(a->options, (int64_t)s_idx)) {
                        src->device->bytes_in_use -= (int64_t)src->byte_size;
                        src->deleted = 1;
                    }
                    a->output_lists[d][s_idx] = dst;
                }
            }
            struct PJRT_Device *dev = a->argument_lists[d][0]->device;
            PJRT_Buffer *o_met = mock_alloc_buf(dev, PJRT_Buffer_Type_F32, met_dims, 1, 4 * sizeof(float));
            if (!o_met) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
            float met_vals[4] = {mock_loss, valid_cnt, grad_norm, skip ? 1.0f : 0.0f};
            memcpy(o_met->data, met_vals, sizeof met_vals);
            a->output_lists[d][n_state] = o_met;
            if (a->device_complete_events) {
                PJRT_Event *ev = (PJRT_Event *)calloc(1, sizeof *ev);
                if (!ev) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
                ev->ready = 0;
                a->device_complete_events[d] = ev;
            }
        }
        return NULL;
    }

    if (!a->executable->inner.is_add || a->num_args != 2) {
        return mock_err(PJRT_Error_Code_UNIMPLEMENTED, "mock execute supports 2-arg stablehlo.add or ICI gate");
    }
    int donate0 = a->executable->inner.has_alias && !mock_is_non_donatable(a->options, 0);
    for (size_t d = 0; d < a->num_devices; d++) {
        PJRT_Buffer *lhs = a->argument_lists[d][0];
        PJRT_Buffer *rhs = a->argument_lists[d][1];
        if (!lhs || !rhs || lhs->deleted || rhs->deleted ||
            lhs->dtype != PJRT_Buffer_Type_F32 || rhs->dtype != PJRT_Buffer_Type_F32 ||
            lhs->byte_size != rhs->byte_size) {
            return mock_err(PJRT_Error_Code_INVALID_ARGUMENT, "mismatched or deleted execute input buffers");
        }
        PJRT_Buffer *out = mock_alloc_buf(lhs->device, lhs->dtype, lhs->dims, lhs->num_dims, lhs->byte_size);
        if (!out) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
        size_t n = lhs->byte_size / sizeof(float);
        const float *pa = (const float *)lhs->data;
        const float *pb = (const float *)rhs->data;
        float *po = (float *)out->data;
        for (size_t i = 0; i < n; i++) po[i] = pa[i] + pb[i];
        if (donate0) {
            lhs->device->bytes_in_use -= (int64_t)lhs->byte_size;
            lhs->deleted = 1;
        }
        a->output_lists[d][0] = out;

        if (a->device_complete_events) {
            PJRT_Event *ev = (PJRT_Event *)calloc(1, sizeof *ev);
            if (!ev) return mock_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "oom");
            ev->ready = 0;
            a->device_complete_events[d] = ev;
        }
    }
    return NULL;
}

static PJRT_Api g_mock_api = {
    .struct_size = PJRT_Api_STRUCT_SIZE,
    .extension_start = &g_mock_layouts_ext.base,
    .pjrt_api_version = {
        .struct_size = PJRT_Api_Version_STRUCT_SIZE,
        .extension_start = NULL,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR
    },
    .PJRT_Error_Destroy = mock_error_destroy,
    .PJRT_Error_Message = mock_error_message,
    .PJRT_Error_GetCode = mock_error_get_code,
    .PJRT_Plugin_Initialize = mock_plugin_init,
    .PJRT_Event_Destroy = mock_event_destroy,
    .PJRT_Event_IsReady = mock_event_is_ready,
    .PJRT_Event_Await = mock_event_await,
    .PJRT_Client_Create = mock_client_create,
    .PJRT_Client_Destroy = mock_client_destroy,
    .PJRT_Client_PlatformName = mock_client_platform_name,
    .PJRT_Client_ProcessIndex = mock_client_process_index,
    .PJRT_Client_PlatformVersion = mock_client_platform_version,
    .PJRT_Client_Devices = mock_client_devices,
    .PJRT_Client_AddressableDevices = mock_client_addressable_devices,
    .PJRT_Client_Compile = mock_client_compile,
    .PJRT_Client_BufferFromHostBuffer = mock_buffer_from_host,
    .PJRT_DeviceDescription_Id = mock_desc_id,
    .PJRT_DeviceDescription_Kind = mock_desc_kind,
    .PJRT_Device_GetDescription = mock_device_get_desc,
    .PJRT_Device_MemoryStats = mock_device_memory_stats,
    .PJRT_Executable_Destroy = mock_exec_destroy,
    .PJRT_Executable_Serialize = mock_exec_serialize,
    .PJRT_Executable_GetCompiledMemoryStats = mock_exec_compiled_mem_stats,
    .PJRT_Executable_OptimizedProgram = mock_exec_optimized_program,
    .PJRT_LoadedExecutable_Destroy = mock_loaded_exec_destroy,
    .PJRT_LoadedExecutable_GetExecutable = mock_loaded_exec_get,
    .PJRT_LoadedExecutable_AddressableDeviceLogicalIds = mock_loaded_exec_logical_ids,
    .PJRT_LoadedExecutable_Execute = mock_loaded_exec_execute,
    .PJRT_Executable_DeserializeAndLoad = mock_exec_deserialize,
    .PJRT_Buffer_Destroy = mock_buffer_destroy,
    .PJRT_Buffer_IsDeleted = mock_buffer_is_deleted,
    .PJRT_Buffer_ElementType = mock_buffer_element_type,
    .PJRT_Buffer_Dimensions = mock_buffer_dims,
    .PJRT_Buffer_OnDeviceSizeInBytes = mock_buffer_size,
    .PJRT_Buffer_ToHostBuffer = mock_buffer_to_host,
    .PJRT_Buffer_GetMemoryLayout = mock_buffer_get_memory_layout
};

static PJRT_Api g_bad_major_api;
static PJRT_Api g_bad_size_api;
static PJRT_Api g_no_layouts_api;

const PJRT_Api *GetPjrtApi(void) {
    const char *mode = getenv("OA_MOCK_PJRT_BAD_ABI");
    if (mode && strcmp(mode, "major") == 0) {
        g_bad_major_api = g_mock_api;
        g_bad_major_api.pjrt_api_version.major_version = 99;
        return &g_bad_major_api;
    }
    if (mode && strcmp(mode, "size") == 0) {
        g_bad_size_api = g_mock_api;
        g_bad_size_api.struct_size = 16;
        return &g_bad_size_api;
    }
    if (mode && strcmp(mode, "no_layouts_ext") == 0) {
        g_no_layouts_api = g_mock_api;
        g_no_layouts_api.extension_start = NULL;
        return &g_no_layouts_api;
    }
    return &g_mock_api;
}
