#include "neutral_grain.h"

#include <dav1d/dav1d.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Priv12NeutralSession {
    Dav1dContext *context;
    Dav1dPicture picture;
    int width;
    int height;
    int carrier_was_constant;
    int ready;
    char error[512];
};

static void fill_params(Priv12NeutralParams *params) {
    params->bitdepth = 8;
    params->neutral_luma = 128;
    params->neutral_chroma = 128;
    params->num_y_points = 2;
    params->y_value0 = 0;
    params->y_scaling0 = 64;
    params->y_value1 = 255;
    params->y_scaling1 = 64;
    params->chroma_scaling_from_luma = 0;
    params->num_uv_points_u = 0;
    params->num_uv_points_v = 0;
    params->scaling_shift = 8;
    params->ar_coeff_lag = 0;
    params->ar_coeff_shift = 6;
    params->grain_scale_shift = 0;
    params->overlap_flag = 1;
    params->clip_to_restricted_range = 0;
    params->color_range_full = 1;
    params->layout_i420 = DAV1D_PIXEL_LAYOUT_I420;
}

const char *priv12_neutral_dav1d_version(void) { return dav1d_version(); }

void priv12_neutral_params(Priv12NeutralParams *params) {
    if (params) fill_params(params);
}

static char last_error[512];

const char *priv12_neutral_last_error(const Priv12NeutralSession *session) {
    if (session != NULL && session->error[0] != '\0') return session->error;
    if (last_error[0] != '\0') return last_error;
    return session == NULL ? "null session" : "";
}

static void set_error(Priv12NeutralSession *session, const char *text) {
    snprintf(last_error, sizeof(last_error), "%s", text);
    if (session) snprintf(session->error, sizeof(session->error), "%s", text);
}

static uint32_t read_u32(const uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static uint64_t read_u64(const uint8_t *bytes) {
    return (uint64_t)read_u32(bytes) | ((uint64_t)read_u32(bytes + 4) << 32);
}

static int plane_is_constant(const uint8_t *data, ptrdiff_t stride, int width, int height, int value) {
    for (int y = 0; y < height; y++) {
        const uint8_t *row = data + (size_t)y * (size_t)stride;
        for (int x = 0; x < width; x++) {
            if (row[x] != (uint8_t)value) return 0;
        }
    }
    return 1;
}

static void fill_plane(uint8_t *data, ptrdiff_t stride, int width, int height, int value) {
    for (int y = 0; y < height; y++) memset(data + (size_t)y * (size_t)stride, value, (size_t)width);
}

static int feed_one(Priv12NeutralSession *session, const uint8_t *payload, size_t size) {
    Dav1dData data;
    memset(&data, 0, sizeof(data));
    uint8_t *buffer = dav1d_data_create(&data, size);
    if (buffer == NULL) {
        set_error(session, "dav1d_data_create failed");
        return -1;
    }
    memcpy(buffer, payload, size);
    int sent = dav1d_send_data(session->context, &data);
    if (sent < 0) {
        dav1d_data_unref(&data);
        snprintf(session->error, sizeof(session->error), "dav1d_send_data returned %d", sent);
        return sent;
    }
    Dav1dPicture picture;
    memset(&picture, 0, sizeof(picture));
    int got = dav1d_get_picture(session->context, &picture);
    if (got == DAV1D_ERR(EAGAIN)) {
        memset(&picture, 0, sizeof(picture));
        got = dav1d_get_picture(session->context, &picture);
    }
    dav1d_data_unref(&data);
    if (got != 0) {
        snprintf(session->error, sizeof(session->error), "dav1d_get_picture returned %d", got);
        return -1;
    }
    session->picture = picture;
    session->ready = 1;
    return 0;
}

int priv12_neutral_open(Priv12NeutralSession **session_out, const char *ivf_path) {
    if (session_out == NULL || ivf_path == NULL) return -1;
    *session_out = NULL;
    Priv12NeutralSession *session = calloc(1, sizeof(*session));
    if (session == NULL) return -1;
    FILE *handle = fopen(ivf_path, "rb");
    if (handle == NULL) {
        set_error(session, "cannot open synthetic carrier");
        goto fail;
    }
    if (fseek(handle, 0, SEEK_END) != 0) {
        set_error(session, "fseek failed");
        fclose(handle);
        goto fail;
    }
    long length = ftell(handle);
    if (length < 32) {
        set_error(session, "carrier is too small");
        fclose(handle);
        goto fail;
    }
    rewind(handle);
    uint8_t *file = malloc((size_t)length);
    if (file == NULL || fread(file, 1, (size_t)length, handle) != (size_t)length) {
        set_error(session, "short carrier read");
        free(file);
        fclose(handle);
        goto fail;
    }
    fclose(handle);
    if (memcmp(file, "DKIF", 4) != 0 || memcmp(file + 8, "AV01", 4) != 0) {
        set_error(session, "carrier is not an AV01 IVF file");
        free(file);
        goto fail;
    }
    uint16_t header_length = (uint16_t)(file[6] | (file[7] << 8));
    if (header_length < 32 || header_length + 12 > (size_t)length) {
        set_error(session, "IVF header is truncated");
        free(file);
        goto fail;
    }
    uint32_t frame_size = read_u32(file + header_length);
    if ((uint64_t)header_length + 12u + frame_size > (uint64_t)length) {
        set_error(session, "IVF frame extends past the carrier");
        free(file);
        goto fail;
    }
    (void)read_u64(file + header_length + 4);

    Dav1dSettings settings;
    dav1d_default_settings(&settings);
    settings.n_threads = 1;
    settings.max_frame_delay = 1;
    settings.apply_grain = 0;
    settings.output_invisible_frames = 0;
    if (dav1d_open(&session->context, &settings) != 0) {
        set_error(session, "dav1d_open failed");
        free(file);
        goto fail;
    }
    int fed = feed_one(session, file + header_length + 12, frame_size);
    free(file);
    if (fed != 0) goto fail;
    if (session->picture.data[0] == NULL || session->picture.frame_hdr == NULL || session->picture.ref == NULL) {
        set_error(session, "decoded carrier has no decoder-owned picture");
        goto fail;
    }
    session->width = session->picture.p.w;
    session->height = session->picture.p.h;
    if (session->width < 2 || session->height < 2 || (session->width & 1) || (session->height & 1)) {
        set_error(session, "carrier dimensions are not even");
        goto fail;
    }
    Priv12NeutralParams registered;
    fill_params(&registered);
    const int chroma_w = session->width / 2;
    const int chroma_h = session->height / 2;
    session->carrier_was_constant =
        plane_is_constant(session->picture.data[0], session->picture.stride[0], session->width, session->height, registered.neutral_luma) &&
        plane_is_constant(session->picture.data[1], session->picture.stride[1], chroma_w, chroma_h, registered.neutral_chroma) &&
        plane_is_constant(session->picture.data[2], session->picture.stride[1], chroma_w, chroma_h, registered.neutral_chroma);
    fill_plane(session->picture.data[0], session->picture.stride[0], session->width, session->height, registered.neutral_luma);
    fill_plane(session->picture.data[1], session->picture.stride[1], chroma_w, chroma_h, registered.neutral_chroma);
    fill_plane(session->picture.data[2], session->picture.stride[1], chroma_w, chroma_h, registered.neutral_chroma);
    *session_out = session;
    return 0;

fail:
    priv12_neutral_close(session);
    return -1;
}

void priv12_neutral_close(Priv12NeutralSession *session) {
    if (session == NULL) return;
    if (session->ready) dav1d_picture_unref(&session->picture);
    if (session->context) dav1d_close(&session->context);
    free(session);
}

int priv12_neutral_width(const Priv12NeutralSession *session) { return session ? session->width : 0; }
int priv12_neutral_height(const Priv12NeutralSession *session) { return session ? session->height : 0; }
int priv12_neutral_carrier_was_constant(const Priv12NeutralSession *session) {
    return session ? session->carrier_was_constant : 0;
}

static void apply_registered_grain(Dav1dFrameHeader *header, uint32_t seed) {
    Priv12NeutralParams registered;
    fill_params(&registered);
    memset(&header->film_grain, 0, sizeof(header->film_grain));
    header->film_grain.present = 1;
    header->film_grain.update = 1;
    header->film_grain.data.seed = seed;
    header->film_grain.data.num_y_points = registered.num_y_points;
    header->film_grain.data.y_points[0][0] = (uint8_t)registered.y_value0;
    header->film_grain.data.y_points[0][1] = (uint8_t)registered.y_scaling0;
    header->film_grain.data.y_points[1][0] = (uint8_t)registered.y_value1;
    header->film_grain.data.y_points[1][1] = (uint8_t)registered.y_scaling1;
    header->film_grain.data.chroma_scaling_from_luma = 0;
    header->film_grain.data.num_uv_points[0] = 0;
    header->film_grain.data.num_uv_points[1] = 0;
    header->film_grain.data.scaling_shift = registered.scaling_shift;
    header->film_grain.data.ar_coeff_lag = registered.ar_coeff_lag;
    header->film_grain.data.ar_coeff_shift = (uint64_t)registered.ar_coeff_shift;
    header->film_grain.data.grain_scale_shift = registered.grain_scale_shift;
    header->film_grain.data.overlap_flag = registered.overlap_flag;
    header->film_grain.data.clip_to_restricted_range = registered.clip_to_restricted_range;
}

int priv12_neutral_luma_difference(Priv12NeutralSession *session, uint32_t seed,
                                   int16_t *difference, int32_t difference_count) {
    if (session == NULL || !session->ready || difference == NULL) return -1;
    if (difference_count != session->width * session->height) {
        set_error(session, "difference buffer does not match the carrier dimensions");
        return -1;
    }
    Dav1dFrameHeader *header = malloc(sizeof(*header));
    if (header == NULL) {
        set_error(session, "header allocation failed");
        return -1;
    }
    memcpy(header, session->picture.frame_hdr, sizeof(*header));
    apply_registered_grain(header, seed);
    Dav1dPicture view = session->picture;
    view.frame_hdr = header;
    Dav1dPicture output;
    memset(&output, 0, sizeof(output));
    int applied = dav1d_apply_grain(session->context, &output, &view);
    free(header);
    if (applied != 0) {
        snprintf(session->error, sizeof(session->error), "dav1d_apply_grain returned %d", applied);
        return applied;
    }
    if (output.data[0] == NULL || output.p.w != session->width || output.p.h != session->height) {
        dav1d_picture_unref(&output);
        set_error(session, "grain output dimensions do not match the carrier");
        return -1;
    }
    const int neutral = 128;
    for (int y = 0; y < session->height; y++) {
        const uint8_t *row = (const uint8_t *)output.data[0] + (size_t)y * (size_t)output.stride[0];
        int16_t *destination = difference + (size_t)y * (size_t)session->width;
        for (int x = 0; x < session->width; x++) destination[x] = (int16_t)row[x] - (int16_t)neutral;
    }
    dav1d_picture_unref(&output);
    return 0;
}
