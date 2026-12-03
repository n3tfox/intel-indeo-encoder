/*
 * indeo3_encode_fast.c: C port of indeo3_encode.py, version 0.2 logic.
 *
 * Intra only, mode 0, VQ table 0, dyad only, one cell per plane,
 * prediction is the pixel above, in the reconstructed frame.
 * VQ table 1_1, 195 entries, in vq_table.h.
 *
 * Input: raw yuv410p frames, 320x240 by default, frame size
 * 86400 bytes (Y 76800, U 4800, V 4800), 8 bit, on stdin or a file.
 * Output: raw Indeo 3 frames, each 43282 bytes at 320x240,
 * concatenated. Frame number is always 0, same as the Python
 * encoder, which FFmpeg decodes fine in a multi frame AVI.
 *
 * Width and height must be positive multiples of 4, and no
 * larger than 1024x1024. Plane and frame buffers are sized
 * from the requested dimensions, never from a fixed 320x240
 * assumption, so a larger size cannot overflow them.
 *
 * Usage: indeo3_encode_fast in.yuv out.iv32 [frames] [width height]
 *   frames 0 means until EOF.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <limits.h>

#include "vq_table.h"

static uint8_t BEST[255][255]; /* indexed by d0+127, d1+127, entry index 0-194 */

static void build_best(void) {
    for (int d0 = -127; d0 <= 127; d0++) {
        for (int d1 = -127; d1 <= 127; d1++) {
            int best_i = 0;
            int best_err = -1;
            for (int i = 0; i < 195; i++) {
                int e0 = VQ[i][0], e1 = VQ[i][1];
                int err = (d0 - e0) * (d0 - e0) + (d1 - e1) * (d1 - e1);
                if (best_err < 0 || err < best_err) {
                    best_err = err;
                    best_i = i;
                    if (err == 0) break;
                }
            }
            BEST[d0 + 127][d1 + 127] = (uint8_t)best_i;
        }
    }
}

static int best_ranged(int p0, int p1, int d0, int d1) {
    if (d0 < -127 || d0 > 127 || d1 < -127 || d1 > 127) {
        fprintf(stderr, "dyad delta out of range: %d %d\n", d0, d1);
        exit(1);
    }
    int i = BEST[d0 + 127][d1 + 127];
    int e0 = VQ[i][0], e1 = VQ[i][1];
    if (p0 + e0 >= 0 && p0 + e0 <= 127 && p1 + e1 >= 0 && p1 + e1 <= 127)
        return i;
    int best_i = i, best_err = -1;
    for (int j = 0; j < 195; j++) {
        e0 = VQ[j][0]; e1 = VQ[j][1];
        int r0 = p0 + e0, r1 = p1 + e1;
        if (r0 < 0 || r0 > 127 || r1 < 0 || r1 > 127) continue;
        int err = (d0 - e0) * (d0 - e0) + (d1 - e1) * (d1 - e1);
        if (best_err < 0 || err < best_err) {
            best_err = err;
            best_i = j;
        }
    }
    return best_i;
}

/* Encode one plane. target is 7 bit, row major, w x h.
 * out is plane bytes: 4 byte num_vectors, 1 byte bintree,
 * 1 byte cell descriptor, then 8 bytes per 4x4 block.
 * out_cap is the size of out. Returns plane length, or
 * exits on overflow instead of writing past out. */
static size_t encode_plane(const uint8_t *target, int w, int h, uint8_t *out, size_t out_cap) {
    uint8_t *rec = malloc((size_t)(h + 1) * (size_t)w);
    if (!rec) { fprintf(stderr, "malloc failed\n"); exit(1); }
    memset(rec, 64, (size_t)w);
    memset(rec + w, 0, (size_t)h * (size_t)w);
    uint8_t *p = out;
    uint8_t *end = out + out_cap;
    if ((size_t)(end - p) < 6) { fprintf(stderr, "plane buffer too small\n"); exit(1); }
    p[0] = 0; p[1] = 0; p[2] = 0; p[3] = 0; p += 4;
    *p++ = 0xB0; /* bintree: INTRA_NULL then VQ_DATA */
    *p++ = 0x00; /* mode 0, VQ index 0 */
    int wb = w / 4, hb = h / 4;
    for (int by = 0; by < hb; by++) {
        for (int bx = 0; bx < wb; bx++) {
            for (int ly = 0; ly < 4; ly++) {
                int y = by * 4 + ly;
                const uint8_t *pred_row = rec + (size_t)y * (size_t)w;
                const uint8_t *tgt_row = target + (size_t)y * (size_t)w;
                uint8_t *out_row = rec + (size_t)(y + 1) * (size_t)w;
                int x0 = bx * 4;
                int p2 = pred_row[x0 + 2], p3 = pred_row[x0 + 3];
                int idx23 = best_ranged(p2, p3, tgt_row[x0 + 2] - p2, tgt_row[x0 + 3] - p3);
                int p0 = pred_row[x0], p1 = pred_row[x0 + 1];
                int idx01 = best_ranged(p0, p1, tgt_row[x0] - p0, tgt_row[x0 + 1] - p1);
                if ((size_t)(end - p) < 2) { fprintf(stderr, "plane buffer overflow\n"); exit(1); }
                *p++ = (uint8_t)idx23;
                *p++ = (uint8_t)idx01;
                out_row[x0]     = (uint8_t)((p0 + VQ[idx01][0]) & 0x7F);
                out_row[x0 + 1] = (uint8_t)((p1 + VQ[idx01][1]) & 0x7F);
                out_row[x0 + 2] = (uint8_t)((p2 + VQ[idx23][0]) & 0x7F);
                out_row[x0 + 3] = (uint8_t)((p3 + VQ[idx23][1]) & 0x7F);
            }
        }
    }
    free(rec);
    return (size_t)(p - out);
}

static void put16le(uint8_t *p, uint16_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; }
static void put32le(uint8_t *p, uint32_t v) {
    p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; p[3] = (v >> 24) & 0xFF;
}

static long parse_long(const char *s, const char *what) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        fprintf(stderr, "invalid %s: %s\n", what, s);
        exit(2);
    }
    return v;
}

static size_t plane_size(int w, int h) {
    return 6 + (size_t)(w / 4) * (size_t)(h / 4) * 8;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s in.yuv out.iv32 [frames] [width height]\n", argv[0]);
        return 2;
    }
    long width_l = 320, height_l = 240;
    long max_frames = 0;
    if (argc >= 4) max_frames = parse_long(argv[3], "frames");
    if (argc >= 6) {
        width_l = parse_long(argv[4], "width");
        height_l = parse_long(argv[5], "height");
    }
    if (max_frames < 0) { fprintf(stderr, "frames must be >= 0\n"); return 2; }
    if (width_l <= 0 || height_l <= 0 || width_l > 1024 || height_l > 1024 ||
        width_l % 4 != 0 || height_l % 4 != 0) {
        fprintf(stderr, "width and height must be positive multiples of 4, at most 1024\n");
        return 2;
    }
    int width = (int)width_l, height = (int)height_l;
    int cw = width / 4, ch = height / 4;
    size_t y_size = (size_t)width * (size_t)height;
    size_t c_size = (size_t)cw * (size_t)ch;
    size_t frame_size = y_size + 2 * c_size;

    FILE *in = strcmp(argv[1], "-") == 0 ? stdin : fopen(argv[1], "rb");
    if (!in) { perror("open input"); return 1; }
    FILE *out = strcmp(argv[2], "-") == 0 ? stdout : fopen(argv[2], "wb");
    if (!out) { perror("open output"); fclose(in); return 1; }

    build_best();

    size_t y_plane_cap = plane_size(width, height);
    size_t c_plane_cap = plane_size(cw, ch);
    size_t frame_cap = 16 + 48 + y_plane_cap + 2 * c_plane_cap;
    if (frame_cap > 10000000) { fprintf(stderr, "frame too large\n"); return 2; }

    uint8_t *raw = malloc(frame_size);
    uint8_t *tgt_y = malloc(y_size);
    uint8_t *tgt_u = malloc(c_size);
    uint8_t *tgt_v = malloc(c_size);
    uint8_t *plane_y = malloc(y_plane_cap);
    uint8_t *plane_v = malloc(c_plane_cap);
    uint8_t *plane_u = malloc(c_plane_cap);
    uint8_t *frame = malloc(frame_cap);
    if (!raw || !tgt_y || !tgt_u || !tgt_v || !plane_y || !plane_v || !plane_u || !frame) {
        fprintf(stderr, "malloc failed\n"); return 1;
    }

    long n = 0;
    while (max_frames == 0 || n < max_frames) {
        size_t got = fread(raw, 1, frame_size, in);
        if (got == 0) break;
        if (got != frame_size) {
            fprintf(stderr, "short frame %ld: %zu bytes, stopping\n", n, got);
            break;
        }
        for (size_t i = 0; i < y_size; i++) tgt_y[i] = raw[i] >> 1;
        for (size_t i = 0; i < c_size; i++) tgt_u[i] = raw[y_size + i] >> 1;
        for (size_t i = 0; i < c_size; i++) tgt_v[i] = raw[y_size + c_size + i] >> 1;

        size_t ly = encode_plane(tgt_y, width, height, plane_y, y_plane_cap);
        size_t lv = encode_plane(tgt_v, cw, ch, plane_v, c_plane_cap);
        size_t lu = encode_plane(tgt_u, cw, ch, plane_u, c_plane_cap);

        uint32_t header_size = 48;
        uint32_t y_off = header_size;
        uint32_t v_off = y_off + (uint32_t)ly;
        uint32_t u_off = v_off + (uint32_t)lv;
        uint32_t bitstream_size = header_size + (uint32_t)ly + (uint32_t)lv + (uint32_t)lu;
        if (bitstream_size > 0xFFFFFFFFu / 8) { fprintf(stderr, "bitstream too large\n"); return 1; }
        uint8_t *p = frame;
        uint8_t *os = p; p += 16;
        put16le(p, 0x20); p += 2;
        put16le(p, 1 << 2); p += 2;
        put32le(p, bitstream_size * 8); p += 4;
        *p++ = 0;
        *p++ = 0;
        put16le(p, 0); p += 2;
        put16le(p, (uint16_t)height); p += 2;
        put16le(p, (uint16_t)width); p += 2;
        put32le(p, y_off); p += 4;
        put32le(p, v_off); p += 4;
        put32le(p, u_off); p += 4;
        put32le(p, 0); p += 4;
        memset(p, 0, 16); p += 16;
        memcpy(p, plane_y, ly); p += ly;
        memcpy(p, plane_v, lv); p += lv;
        memcpy(p, plane_u, lu); p += lu;
        uint32_t checksum = 0 ^ 0 ^ bitstream_size ^ 0x46524D48u;
        put32le(os, 0); put32le(os + 4, 0); put32le(os + 8, checksum); put32le(os + 12, bitstream_size);
        size_t total = (size_t)(p - frame);
        if (total != frame_cap) {
            fprintf(stderr, "frame size %zu, expected %zu\n", total, frame_cap);
            return 1;
        }
        if (fwrite(frame, 1, total, out) != total) { perror("write"); return 1; }
        n++;
        if (n % 900 == 0) fprintf(stderr, "%ld frames\n", n);
    }
    fprintf(stderr, "done, %ld frames\n", n);
    return 0;
}
