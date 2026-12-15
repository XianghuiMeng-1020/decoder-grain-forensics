#include "priv12_grain.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dav1d/dav1d.h>

struct Priv12GrainSession {
    Dav1dContext *context;
    Dav1dPicture pictures[PRIV12_MAX_FRAMES];
    int count;
    int apply_grain_setting;
    int n_threads;
    char error[512];
};

size_t priv12_info_size(void) { return sizeof(Priv12GrainInfo); }
size_t priv12_seed_offset(void) { return offsetof(Priv12GrainInfo, seed); }
const char *priv12_dav1d_version(void) { return dav1d_version(); }

static void set_error(Priv12GrainSession *session, const char *text) {
    if (session == NULL) return;
    snprintf(session->error, sizeof(session->error), "%s", text);
}

const char *priv12_last_error(const Priv12GrainSession *session) {
    return session == NULL ? "null session" : session->error;
}

static uint32_t read_u32(const uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static uint64_t read_u64(const uint8_t *bytes) {
    return (uint64_t)read_u32(bytes) | ((uint64_t)read_u32(bytes + 4) << 32);
}

static int store_picture(Priv12GrainSession *session, Dav1dPicture *picture) {
    if (session->count >= PRIV12_MAX_FRAMES) {
        dav1d_picture_unref(picture);
        set_error(session, "frame count exceeds PRIV12_MAX_FRAMES");
        return -1;
    }
    session->pictures[session->count++] = *picture;
    memset(picture, 0, sizeof(*picture));
    return 0;
}

static int receive_available(Priv12GrainSession *session) {
    for (;;) {
        Dav1dPicture picture;
        memset(&picture, 0, sizeof(picture));
        const int result = dav1d_get_picture(session->context, &picture);
        if (result == DAV1D_ERR(EAGAIN)) return 0;
        if (result < 0) {
            snprintf(session->error, sizeof(session->error), "dav1d_get_picture returned %d", result);
            return result;
        }
        if (store_picture(session, &picture) != 0) return -1;
    }
}

static int feed_packet(Priv12GrainSession *session, const uint8_t *payload, size_t size,
                       int64_t timestamp, int64_t offset) {
    Dav1dData data;
    memset(&data, 0, sizeof(data));
    uint8_t *buffer = dav1d_data_create(&data, size);
    if (buffer == NULL) {
        set_error(session, "dav1d_data_create failed");
        return -1;
    }
    memcpy(buffer, payload, size);
    data.m.timestamp = timestamp;
    data.m.duration = 0;
    data.m.offset = offset;
    data.m.size = size;
    do {
        const int sent = dav1d_send_data(session->context, &data);
        if (sent < 0 && sent != DAV1D_ERR(EAGAIN)) {
            dav1d_data_unref(&data);
            snprintf(session->error, sizeof(session->error), "dav1d_send_data returned %d", sent);
            return sent;
        }
        Dav1dPicture picture;
        memset(&picture, 0, sizeof(picture));
        const int got = dav1d_get_picture(session->context, &picture);
        if (got == 0) {
            if (store_picture(session, &picture) != 0) {
                dav1d_data_unref(&data);
                return -1;
            }
        } else if (got != DAV1D_ERR(EAGAIN)) {
            dav1d_data_unref(&data);
            snprintf(session->error, sizeof(session->error), "dav1d_get_picture returned %d", got);
            return got;
        }
    } while (data.sz > 0);
    return 0;
}

static int decode_ivf(Priv12GrainSession *session, const uint8_t *file, size_t size) {
    if (size < 32 || memcmp(file, "DKIF", 4) != 0) {
        set_error(session, "input is not an IVF file");
        return -1;
    }
    const uint16_t header_length = (uint16_t)(file[6] | (file[7] << 8));
    if (header_length < 32 || header_length > size || memcmp(file + 8, "AV01", 4) != 0) {
        set_error(session, "IVF header is not AV01 or is truncated");
        return -1;
    }
    size_t offset = header_length;
    while (offset + 12 <= size) {
        const uint32_t frame_size = read_u32(file + offset);
        const uint64_t timestamp = read_u64(file + offset + 4);
        if ((uint64_t)frame_size > size - (offset + 12)) {
            set_error(session, "IVF frame extends past end of file");
            return -1;
        }
        const int fed = feed_packet(session, file + offset + 12, frame_size,
                                    (int64_t)timestamp, (int64_t)offset);
        if (fed != 0) return fed;
        offset += 12u + frame_size;
    }
    if (offset != size) {
        set_error(session, "trailing bytes after the last IVF frame");
        return -1;
    }
    return receive_available(session);
}

Priv12GrainSession *priv12_open(const char *ivf_path, char *err, size_t err_len) {
    Priv12GrainSession *session = calloc(1, sizeof(*session));
    if (session == NULL) {
        if (err && err_len) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    FILE *handle = fopen(ivf_path, "rb");
    if (handle == NULL) {
        snprintf(session->error, sizeof(session->error), "cannot open %s", ivf_path);
        goto fail;
    }
    if (fseek(handle, 0, SEEK_END) != 0) {
        set_error(session, "fseek failed");
        fclose(handle);
        goto fail;
    }
    const long length = ftell(handle);
    if (length < 0) {
        set_error(session, "ftell failed");
        fclose(handle);
        goto fail;
    }
    rewind(handle);
    uint8_t *file = malloc((size_t)length);
    if (file == NULL) {
        set_error(session, "out of memory reading IVF");
        fclose(handle);
        goto fail;
    }
    if (fread(file, 1, (size_t)length, handle) != (size_t)length) {
        set_error(session, "short IVF read");
        free(file);
        fclose(handle);
        goto fail;
    }
    fclose(handle);

    Dav1dSettings settings;
    dav1d_default_settings(&settings);
    settings.n_threads = 1;
    settings.max_frame_delay = 1;
    settings.apply_grain = 0;
    settings.output_invisible_frames = 0;
    session->apply_grain_setting = settings.apply_grain;
    session->n_threads = settings.n_threads;
    const int opened = dav1d_open(&session->context, &settings);
    if (opened < 0) {
        snprintf(session->error, sizeof(session->error), "dav1d_open returned %d", opened);
        free(file);
        goto fail;
    }
    const int decoded = decode_ivf(session, file, (size_t)length);
    free(file);
    if (decoded != 0 || session->count <= 0) {
        if (session->error[0] == '\0') set_error(session, "decoder produced no pictures");
        goto fail;
    }
    return session;

fail:
    if (err && err_len) snprintf(err, err_len, "%s", session->error);
    priv12_close(session);
    return NULL;
}

void priv12_close(Priv12GrainSession *session) {
    if (session == NULL) return;
    for (int index = 0; index < session->count; index++) dav1d_picture_unref(&session->pictures[index]);
    if (session->context) dav1d_close(&session->context);
    free(session);
}

int priv12_frame_count(const Priv12GrainSession *session) {
    return session == NULL ? -1 : session->count;
}

static int expected_bytes(const Dav1dPicture *picture) {
    if (picture->p.layout != DAV1D_PIXEL_LAYOUT_I420 || picture->p.bpc != 8) return -1;
    if (picture->p.w <= 0 || picture->p.h <= 0) return -1;
    if ((picture->p.w & 1) || (picture->p.h & 1)) return -1;
    return picture->p.w * picture->p.h * 3 / 2;
}

int priv12_frame_bytes(const Priv12GrainSession *session) {
    if (session == NULL || session->count <= 0) return -1;
    return expected_bytes(&session->pictures[0]);
}

static int copy_tight(const Dav1dPicture *picture, uint8_t *dst, size_t dst_len) {
    const int need = expected_bytes(picture);
    if (need < 0 || dst == NULL || dst_len < (size_t)need) return -1;
    if (picture->stride[0] <= 0 || picture->stride[1] <= 0) return -1;
    const int width = picture->p.w;
    const int height = picture->p.h;
    const uint8_t *row = picture->data[0];
    for (int y = 0; y < height; y++) {
        memcpy(dst, row, (size_t)width);
        dst += width;
        row += picture->stride[0];
    }
    const int chroma_w = width / 2;
    const int chroma_h = height / 2;
    for (int plane = 1; plane <= 2; plane++) {
        row = picture->data[plane];
        for (int y = 0; y < chroma_h; y++) {
            memcpy(dst, row, (size_t)chroma_w);
            dst += chroma_w;
            row += picture->stride[1];
        }
    }
    return need;
}

static void fill_info(const Priv12GrainSession *session, const Dav1dPicture *picture, Priv12GrainInfo *info) {
    memset(info, 0, sizeof(*info));
    const Dav1dFrameHeader *frame = picture->frame_hdr;
    const Dav1dSequenceHeader *sequence = picture->seq_hdr;
    info->width = picture->p.w;
    info->height = picture->p.h;
    info->bpc = picture->p.bpc;
    info->layout = (int32_t)picture->p.layout;
    info->timestamp = picture->m.timestamp;
    info->duration = picture->m.duration;
    info->packet_offset = picture->m.offset;
    info->packet_size = (uint64_t)picture->m.size;
    info->apply_grain_setting = session->apply_grain_setting;
    info->n_threads = session->n_threads;
    if (sequence) {
        info->profile = sequence->profile;
        info->seq_layout = (int32_t)sequence->layout;
        info->pri = (int32_t)sequence->pri;
        info->trc = (int32_t)sequence->trc;
        info->mtrx = (int32_t)sequence->mtrx;
        info->chr = (int32_t)sequence->chr;
        info->hbd = sequence->hbd;
        info->color_range = sequence->color_range;
        info->monochrome = sequence->monochrome;
        info->ss_hor = sequence->ss_hor;
        info->ss_ver = sequence->ss_ver;
        info->seq_film_grain_present = sequence->film_grain_present;
        info->color_description_present = sequence->color_description_present;
    }
    if (frame == NULL) return;
    info->film_grain_present = frame->film_grain.present;
    info->film_grain_update = frame->film_grain.update;
    info->seed = frame->film_grain.data.seed;
    info->num_y_points = frame->film_grain.data.num_y_points;
    memcpy(info->y_points, frame->film_grain.data.y_points, sizeof(info->y_points));
    info->chroma_scaling_from_luma = frame->film_grain.data.chroma_scaling_from_luma;
    info->num_uv_points[0] = frame->film_grain.data.num_uv_points[0];
    info->num_uv_points[1] = frame->film_grain.data.num_uv_points[1];
    memcpy(info->uv_points, frame->film_grain.data.uv_points, sizeof(info->uv_points));
    info->scaling_shift = frame->film_grain.data.scaling_shift;
    info->ar_coeff_lag = frame->film_grain.data.ar_coeff_lag;
    memcpy(info->ar_coeffs_y, frame->film_grain.data.ar_coeffs_y, sizeof(info->ar_coeffs_y));
    for (int plane = 0; plane < 2; plane++) {
        memcpy(info->ar_coeffs_uv[plane], frame->film_grain.data.ar_coeffs_uv[plane], 25);
    }
    info->ar_coeff_shift = frame->film_grain.data.ar_coeff_shift;
    info->grain_scale_shift = frame->film_grain.data.grain_scale_shift;
    info->uv_mult[0] = frame->film_grain.data.uv_mult[0];
    info->uv_mult[1] = frame->film_grain.data.uv_mult[1];
    info->uv_luma_mult[0] = frame->film_grain.data.uv_luma_mult[0];
    info->uv_luma_mult[1] = frame->film_grain.data.uv_luma_mult[1];
    info->uv_offset[0] = frame->film_grain.data.uv_offset[0];
    info->uv_offset[1] = frame->film_grain.data.uv_offset[1];
    info->overlap_flag = frame->film_grain.data.overlap_flag;
    info->clip_to_restricted_range = frame->film_grain.data.clip_to_restricted_range;
    info->show_existing_frame = frame->show_existing_frame;
    info->existing_frame_idx = frame->existing_frame_idx;
    info->frame_id = frame->frame_id;
    info->frame_offset = frame->frame_offset;
    info->show_frame = frame->show_frame;
    info->showable_frame = frame->showable_frame;
    info->frame_type = (int32_t)frame->frame_type;
}

int priv12_copy_base(const Priv12GrainSession *session, int index,
                     uint8_t *dst, size_t dst_len, Priv12GrainInfo *info) {
    if (session == NULL || index < 0 || index >= session->count) return -1;
    const Dav1dPicture *picture = &session->pictures[index];
    if (info) fill_info(session, picture, info);
    return copy_tight(picture, dst, dst_len) < 0 ? -1 : 0;
}

int priv12_synthesize(Priv12GrainSession *session, int index, int path,
                      int use_seed, uint32_t seed, uint8_t *dst, size_t dst_len,
                      Priv12GrainInfo *used_info) {
    if (session == NULL || index < 0 || index >= session->count || dst == NULL) return -1;
    if (path != PRIV12_PATH_DIRECT && path != PRIV12_PATH_PRIVATE) return -1;
    const Dav1dPicture *source = &session->pictures[index];
    if (source->frame_hdr == NULL || source->data[0] == NULL) {
        set_error(session, "picture has no frame header or pixel buffer");
        return -1;
    }
    Dav1dFrameHeader *private_header = NULL;
    Dav1dPicture view;
    const Dav1dPicture *input = source;
    if (path == PRIV12_PATH_PRIVATE) {
        private_header = malloc(sizeof(*private_header));
        if (private_header == NULL) {
            set_error(session, "private header allocation failed");
            return -1;
        }
        memcpy(private_header, source->frame_hdr, sizeof(*private_header));
        if (use_seed) private_header->film_grain.data.seed = seed;
        view = *source;
        view.frame_hdr = private_header;
        input = &view;
    }
    Dav1dPicture output;
    memset(&output, 0, sizeof(output));
    const int applied = dav1d_apply_grain(session->context, &output, input);
    int copy_result = 0;
    if (applied == 0) {
        if (used_info) fill_info(session, &output, used_info);
        copy_result = copy_tight(&output, dst, dst_len);
        dav1d_picture_unref(&output);
    } else {
        snprintf(session->error, sizeof(session->error), "dav1d_apply_grain returned %d", applied);
    }
    free(private_header);
    if (applied != 0) return applied;
    if (copy_result < 0) {
        set_error(session, "tight pixel copy failed");
        return -1;
    }
    return 0;
}
