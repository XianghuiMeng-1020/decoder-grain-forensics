#ifndef PRIV12_GRAIN_H
#define PRIV12_GRAIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The historical 64-frame wrapper was raised to 128 for 96-frame sequences.
   LONG sessions display 224 frames. The public Priv12GrainInfo layout is unchanged.
   Only this internal picture capacity changes. */
#define PRIV12_MAX_FRAMES 256
#define PRIV12_PATH_DIRECT 0
#define PRIV12_PATH_PRIVATE 1

/*
 * Semantic snapshot of one decoded picture. Arrays are copied field-by-field.
 * ar_coeffs_uv stores 25 coefficients per plane; the public dav1d struct has
 * three extra alignment bytes that are intentionally omitted.
 */
typedef struct Priv12GrainInfo {
    int32_t width;
    int32_t height;
    int32_t bpc;
    int32_t layout;
    int32_t film_grain_present;
    int32_t film_grain_update;
    uint32_t seed;
    int32_t num_y_points;
    uint8_t y_points[14][2];
    int32_t chroma_scaling_from_luma;
    int32_t num_uv_points[2];
    uint8_t uv_points[2][10][2];
    int32_t scaling_shift;
    int32_t ar_coeff_lag;
    int8_t ar_coeffs_y[24];
    int8_t ar_coeffs_uv[2][25];
    uint64_t ar_coeff_shift;
    int32_t grain_scale_shift;
    int32_t uv_mult[2];
    int32_t uv_luma_mult[2];
    int32_t uv_offset[2];
    int32_t overlap_flag;
    int32_t clip_to_restricted_range;
    int32_t show_existing_frame;
    int32_t existing_frame_idx;
    uint32_t frame_id;
    int32_t frame_offset;
    int32_t show_frame;
    int32_t showable_frame;
    int32_t frame_type;
    int32_t profile;
    int32_t seq_layout;
    int32_t pri;
    int32_t trc;
    int32_t mtrx;
    int32_t chr;
    int32_t hbd;
    int32_t color_range;
    int32_t monochrome;
    int32_t ss_hor;
    int32_t ss_ver;
    int32_t seq_film_grain_present;
    int32_t color_description_present;
    int64_t timestamp;
    int64_t duration;
    int64_t packet_offset;
    uint64_t packet_size;
    int32_t apply_grain_setting;
    int32_t n_threads;
} Priv12GrainInfo;

typedef struct Priv12GrainSession Priv12GrainSession;

size_t priv12_info_size(void);
size_t priv12_seed_offset(void);
const char *priv12_dav1d_version(void);

/* Decode an IVF AV1 file with apply_grain=0, n_threads=1, max_frame_delay=1. */
Priv12GrainSession *priv12_open(const char *ivf_path, char *err, size_t err_len);
void priv12_close(Priv12GrainSession *session);
int priv12_frame_count(const Priv12GrainSession *session);
int priv12_frame_bytes(const Priv12GrainSession *session);
const char *priv12_last_error(const Priv12GrainSession *session);

int priv12_copy_base(const Priv12GrainSession *session, int index,
                     uint8_t *dst, size_t dst_len, Priv12GrainInfo *info);

/*
 * path PRIV12_PATH_DIRECT calls dav1d_apply_grain on the decoder picture.
 * path PRIV12_PATH_PRIVATE copies the frame header, optionally replaces only
 * film_grain.data.seed, and passes that private header for the synchronous
 * single-thread synthesis. The decoder-owned header pointer is not changed.
 * used_info may be NULL. It is filled from the header actually read by grain
 * synthesis, before the output picture is released.
 */
int priv12_synthesize(Priv12GrainSession *session, int index, int path,
                      int use_seed, uint32_t seed, uint8_t *dst, size_t dst_len,
                      Priv12GrainInfo *used_info);

#ifdef __cplusplus
}
#endif

#endif
