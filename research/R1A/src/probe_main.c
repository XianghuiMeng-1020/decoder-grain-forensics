#include "priv12_grain.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int write_all(const char *path, const uint8_t *bytes, size_t size) {
    FILE *handle = fopen(path, "wb");
    if (handle == NULL) return -1;
    const size_t written = fwrite(bytes, 1, size, handle);
    fclose(handle);
    return written == size ? 0 : -1;
}

static int dump_mode(Priv12GrainSession *session, const char *mode, int index,
                     uint32_t seed, const char *output_path) {
    const int count = priv12_frame_count(session);
    const int frame_bytes = priv12_frame_bytes(session);
    const int first = index < 0 ? 0 : index;
    const int last = index < 0 ? count : index + 1;
    if (frame_bytes <= 0 || first < 0 || last > count || first >= last) return 2;
    uint8_t *buffer = malloc((size_t)frame_bytes * (size_t)(last - first));
    if (buffer == NULL) return 3;
    for (int frame = first; frame < last; frame++) {
        uint8_t *dst = buffer + (size_t)(frame - first) * (size_t)frame_bytes;
        int result;
        if (strcmp(mode, "base") == 0) result = priv12_copy_base(session, frame, dst, (size_t)frame_bytes, NULL);
        else if (strcmp(mode, "direct") == 0) result = priv12_synthesize(session, frame, PRIV12_PATH_DIRECT, 0, 0, dst, (size_t)frame_bytes, NULL);
        else if (strcmp(mode, "private") == 0) result = priv12_synthesize(session, frame, PRIV12_PATH_PRIVATE, 1, seed, dst, (size_t)frame_bytes, NULL);
        else {
            free(buffer);
            return 2;
        }
        if (result != 0) {
            fprintf(stderr, "%s\n", priv12_last_error(session));
            free(buffer);
            return 4;
        }
    }
    const int wrote = write_all(output_path, buffer, (size_t)frame_bytes * (size_t)(last - first));
    free(buffer);
    return wrote == 0 ? 0 : 5;
}

static void print_info(Priv12GrainSession *session) {
    const int count = priv12_frame_count(session);
    const int frame_bytes = priv12_frame_bytes(session);
    printf("{\"dav1d\":\"%s\",\"frames\":%d,\"frame_bytes\":%d,\"info_size\":%zu,\"seed_offset\":%zu}\n",
           priv12_dav1d_version(), count, frame_bytes, priv12_info_size(), priv12_seed_offset());
    uint8_t *scratch = malloc((size_t)frame_bytes);
    for (int frame = 0; frame < count; frame++) {
        Priv12GrainInfo info;
        if (priv12_copy_base(session, frame, scratch, (size_t)frame_bytes, &info) != 0) break;
        printf("{\"index\":%d,\"seed\":%u,\"present\":%d,\"update\":%d,\"show_existing\":%d,"
               "\"frame_offset\":%d,\"frame_id\":%u,\"timestamp\":%lld,\"offset\":%lld,"
               "\"w\":%d,\"h\":%d,\"bpc\":%d,\"layout\":%d,\"num_y_points\":%d}\n",
               frame, info.seed, info.film_grain_present, info.film_grain_update,
               info.show_existing_frame, info.frame_offset, info.frame_id,
               (long long)info.timestamp, (long long)info.packet_offset,
               info.width, info.height, info.bpc, info.layout, info.num_y_points);
    }
    free(scratch);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s info <ivf> | %s dump <ivf> <base|direct|private> <index> <seed> <outfile>\n", argv[0], argv[0]);
        return 2;
    }
    char error[512];
    Priv12GrainSession *session = priv12_open(argv[2], error, sizeof(error));
    if (session == NULL) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    int status = 0;
    if (strcmp(argv[1], "info") == 0) print_info(session);
    else if (strcmp(argv[1], "dump") == 0 && argc == 7) {
        status = dump_mode(session, argv[3], atoi(argv[4]), (uint32_t)strtoul(argv[5], NULL, 10), argv[6]);
    } else {
        status = 2;
    }
    priv12_close(session);
    return status;
}
