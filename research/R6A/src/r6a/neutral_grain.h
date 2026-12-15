#ifndef PRIV12_NEUTRAL_GRAIN_H
#define PRIV12_NEUTRAL_GRAIN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Registered neutral AV1 luma configuration.
 * scaling_shift and ar_coeff_shift are effective decoder values.
 * Signaled grain_scaling_minus_8 = 0 and ar_coeff_shift_minus_6 = 0.
 * clip_to_restricted_range is 0 because the registered fixture does not
 * request restricted-range clipping. This is an API mapping, not a second
 * operating point.
 *
 * dav1d_apply_grain requires a picture allocated by dav1d. The session
 * therefore decodes one synthetic IVF carrier, then overwrites its luma and
 * chroma with the registered constant before synthesis. The carrier does not
 * supply grain parameters.
 */
typedef struct Priv12NeutralParams {
    int32_t bitdepth;
    int32_t neutral_luma;
    int32_t neutral_chroma;
    int32_t num_y_points;
    int32_t y_value0;
    int32_t y_scaling0;
    int32_t y_value1;
    int32_t y_scaling1;
    int32_t chroma_scaling_from_luma;
    int32_t num_uv_points_u;
    int32_t num_uv_points_v;
    int32_t scaling_shift;
    int32_t ar_coeff_lag;
    int32_t ar_coeff_shift;
    int32_t grain_scale_shift;
    int32_t overlap_flag;
    int32_t clip_to_restricted_range;
    int32_t color_range_full;
    int32_t layout_i420;
} Priv12NeutralParams;

typedef struct Priv12NeutralSession Priv12NeutralSession;

const char *priv12_neutral_dav1d_version(void);
void priv12_neutral_params(Priv12NeutralParams *params);
const char *priv12_neutral_last_error(const Priv12NeutralSession *session);

int priv12_neutral_open(Priv12NeutralSession **session, const char *ivf_path);
void priv12_neutral_close(Priv12NeutralSession *session);
int priv12_neutral_width(const Priv12NeutralSession *session);
int priv12_neutral_height(const Priv12NeutralSession *session);
int priv12_neutral_carrier_was_constant(const Priv12NeutralSession *session);

/* Signed luma difference, rendered minus the constant neutral input. */
int priv12_neutral_luma_difference(Priv12NeutralSession *session, uint32_t seed,
                                   int16_t *difference, int32_t difference_count);

#ifdef __cplusplus
}
#endif

#endif
