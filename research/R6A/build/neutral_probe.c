#include "neutral_grain.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    Priv12NeutralSession *session = NULL;
    if (priv12_neutral_open(&session, "/tmp/neutral_gray.ivf") != 0) {
        fprintf(stderr, "open failed: %s\n", priv12_neutral_last_error(session));
        priv12_neutral_close(session);
        return 1;
    }
    const int width = priv12_neutral_width(session);
    const int height = priv12_neutral_height(session);
    const int count = width * height;
    int16_t *first = calloc((size_t)count, sizeof(int16_t));
    int16_t *replay = calloc((size_t)count, sizeof(int16_t));
    int16_t *other = calloc((size_t)count, sizeof(int16_t));
    const int status_a = priv12_neutral_luma_difference(session, 7391, first, count);
    const int status_b = priv12_neutral_luma_difference(session, 7391, replay, count);
    const int status_c = priv12_neutral_luma_difference(session, 10772, other, count);
    long long energy = 0;
    int replay_diffs = 0;
    int seed_diffs = 0;
    for (int index = 0; index < count; index++) {
        energy += (long long)first[index] * first[index];
        replay_diffs += first[index] != replay[index];
        seed_diffs += first[index] != other[index];
    }
    printf("dav1d %s %dx%d constant %d status %d %d %d energy %lld replay %d seed_diffs %d first %d error %s\n",
           priv12_neutral_dav1d_version(), width, height, priv12_neutral_carrier_was_constant(session),
           status_a, status_b, status_c, energy, replay_diffs, seed_diffs, first[0],
           priv12_neutral_last_error(session));
    priv12_neutral_close(session);
    free(first);
    free(replay);
    free(other);
    return status_a || status_b || status_c || energy == 0 || replay_diffs || seed_diffs == 0;
}
