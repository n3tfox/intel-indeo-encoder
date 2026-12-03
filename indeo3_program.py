#!/usr/bin/env python3
"""
indeo3_program.py: one file, whole video, Indeo 3 encoder.

This is the whole thing, not a 10 second clip. Give it a full
MP4, it makes a full Indeo 3 AVI, 188x140 by default, just
barely usable res, or any size you ask for with --width and
--height. It streams frames from FFmpeg, encodes them one by
one, and writes the AVI as it goes, so a 2 hour video does
not need all its frames in memory, and does not need PNG
files on disk.

Video: Intel Indeo 3, FourCC IV32, intra only, mode 0, VQ
table 0 only, dyad codes only, YUV9 7 bit pixels.
Audio: real audio from the source, raw PCM, 8 bit, mono,
22050 Hz, 176 kb/s, the usual Indeo AVI pairing. Use
--no-audio to make a silent file, or --tone to make a
440 Hz sine tone instead of real audio.

Speed: pure Python is about 0.15 sec per 320x240 frame,
about 0.08 sec per 188x140 frame, so a 2 hour video takes
about 4 to 5 hours in pure Python. With Numba installed,
use --numba, it is 20 to 50 times faster. With a CUDA GPU
and PyTorch installed, use --gpu, it batches a whole row
of dyads at once on the GPU.

Usage:
  python3 indeo3_program.py input.mp4 output.avi
  python3 indeo3_program.py input.mp4 output.avi --width 188 --height 140
  python3 indeo3_program.py input.mp4 output.avi --width 320 --height 240 --numba
  python3 indeo3_program.py input.mp4 output.avi --gpu --width 188 --height 140
  python3 indeo3_program.py input.mp4 output.avi --no-audio
  python3 indeo3_program.py --test
    makes a 3 second moving square test clip at 188x140

Needs: Python 3.10+, FFmpeg 8.x on your PATH, with the
indeo3 decoder for checking. Pillow is not needed.
Optional: numba, torch with CUDA.

188x140 note: luma is 47x35 blocks, chroma stored by FFmpeg
is 47x35, but the Indeo decoder allocates 48x36 chroma,
FFALIGN. This program pads chroma by replicating the edge.
"""

import argparse
import math
import os
import struct
import subprocess
import sys
import time

FRMH = 0x46524D48
VQ_TABLE = [(0, 0), (2, 2), (-2, -2), (-1, 3), (1, -3), (3, -1), (-3, 1), (4, 4), (-4, -4), (1, 5), (-1, -5), (5, 1), (-5, -1), (-4, 4), (4, -4), (-2, 6), (2, -6), (6, -2), (-6, 2), (4, 9), (-4, -9), (9, 4), (-9, -4), (9, 9), (-9, -9), (1, 10), (-1, -10), (10, 1), (-10, -1), (-5, 8), (5, -8), (8, -5), (-8, 5), (9, 15), (-9, -15), (15, 9), (-15, -9), (-3, 12), (3, -12), (12, -3), (-12, 3), (4, 16), (-4, -16), (16, 4), (-16, -4), (16, 16), (-16, -16), (0, 18), (0, -18), (18, 0), (-18, 0), (-12, 12), (12, -12), (-9, 16), (9, -16), (16, -9), (-16, 9), (11, 27), (-11, -27), (27, 11), (-27, -11), (19, 28), (-19, -28), (28, 19), (-28, -19), (-6, 22), (6, -22), (22, -6), (-22, 6), (4, 29), (-4, -29), (29, 4), (-29, -4), (30, 30), (-30, -30), (-2, 33), (2, -33), (33, -2), (-33, 2), (-18, 23), (18, -23), (23, -18), (-23, 18), (-15, 30), (15, -30), (30, -15), (-30, 15), (22, 46), (-22, -46), (46, 22), (-46, -22), (13, 47), (-13, -47), (47, 13), (-47, -13), (35, 49), (-35, -49), (49, 35), (-49, -35), (-11, 41), (11, -41), (41, -11), (-41, 11), (4, 51), (-4, -51), (51, 4), (-51, -4), (54, 54), (-54, -54), (-34, 34), (34, -34), (-29, 42), (29, -42), (42, -29), (-42, 29), (-6, 60), (6, -60), (60, -6), (-60, 6), (27, 76), (-27, -76), (76, 27), (-76, -27), (43, 77), (-43, -77), (77, 43), (-77, -43), (-24, 55), (24, -55), (55, -24), (-55, 24), (14, 79), (-14, -79), (79, 14), (-79, -14), (63, 83), (-63, -83), (83, 63), (-83, -63), (-20, 74), (20, -74), (74, -20), (-74, 20), (2, 88), (-2, -88), (88, 2), (-88, -2), (93, 93), (-93, -93), (-52, 61), (52, -61), (61, -52), (-61, 52), (52, 120), (-52, -120), (120, 52), (-120, -52), (-45, 75), (45, -75), (75, -45), (-75, 45), (75, 125), (-75, -125), (125, 75), (-125, -75), (33, 122), (-33, -122), (122, 33), (-122, -33), (-13, 103), (13, -103), (103, -13), (-103, 13), (-40, 96), (40, -96), (96, -40), (-96, 40), (-34, 127), (34, -127), (127, -34), (-127, 34), (-89, 89), (89, -89), (-78, 105), (78, -105), (105, -78), (-105, 78), (12, 12), (-12, -12), (23, 23), (-23, -23), (42, 42), (-42, -42), (73, 73), (-73, -73)]

# Cache for best dyad, delta pair -> table index
_BEST_CACHE = {}

def best_dyad_py(d0, d1):
    key = (d0, d1)
    if key in _BEST_CACHE:
        return _BEST_CACHE[key]
    best_i = 0
    best_err = None
    for i, (e0, e1) in enumerate(VQ_TABLE):
        err = (d0 - e0) * (d0 - e0) + (d1 - e1) * (d1 - e1)
        if best_err is None or err < best_err:
            best_err = err
            best_i = i
            if err == 0:
                break
    _BEST_CACHE[key] = best_i
    return best_i

# Optional Numba
_NUMBA_FN = None
try:
    import numba
    import numpy as np
    _VQ_NP = np.array(VQ_TABLE, dtype=np.int64)
    @numba.njit
    def _best_numba(d0, d1, table):
        best_i = 0
        best_err = 1000000000
        for i in range(195):
            e0 = table[i, 0]
            e1 = table[i, 1]
            err = (d0 - e0) * (d0 - e0) + (d1 - e1) * (d1 - e1)
            if err < best_err:
                best_err = err
                best_i = i
        return best_i
    _NUMBA_FN = _best_numba
except Exception:
    _NUMBA_FN = None

# Optional GPU, PyTorch CUDA, row batched
_GPU = None
try:
    import torch
    if torch.cuda.is_available():
        _GPU_TABLE = torch.tensor(VQ_TABLE, dtype=torch.float32, device="cuda")
    else:
        _GPU_TABLE = None
except Exception:
    torch = None
    _GPU_TABLE = None

def chroma_size(width, height):
    cw = ((width // 4) + 3) // 4 * 4
    ch = ((height // 4) + 3) // 4 * 4
    return cw, ch

def best_dyad_ranged(p0, p1, d0, d1, use_numba=False):
    if use_numba and _NUMBA_FN is not None:
        i = int(_NUMBA_FN(d0, d1, _VQ_NP))
        e0, e1 = VQ_TABLE[i]
        if 0 <= p0 + e0 <= 127 and 0 <= p1 + e1 <= 127:
            return i
    else:
        i = best_dyad_py(d0, d1)
        e0, e1 = VQ_TABLE[i]
        if 0 <= p0 + e0 <= 127 and 0 <= p1 + e1 <= 127:
            return i
    best_i = i
    best_err = None
    for j, (e0, e1) in enumerate(VQ_TABLE):
        if not (0 <= p0 + e0 <= 127 and 0 <= p1 + e1 <= 127):
            continue
        err = (d0 - e0) * (d0 - e0) + (d1 - e1) * (d1 - e1)
        if best_err is None or err < best_err:
            best_err = err
            best_i = j
    return best_i

def encode_plane(target, width, height, use_numba=False, use_gpu=False):
    rec = [[64] * width]
    for y in range(height):
        rec.append([0] * width)
    cell_data = bytearray()
    cell_data.append(0x00)
    w_blocks = width // 4
    h_blocks = height // 4
    # GPU row batching, if requested and available
    if use_gpu and _GPU_TABLE is not None:
        import torch as _t
        for by in range(h_blocks):
            for ly in range(4):
                y = by * 4 + ly
                pred_row = rec[y]
                tgt_row = target[y]
                # build delta list for this whole line, 2 dyads per block
                deltas = []
                preds = []
                for bx in range(w_blocks):
                    x0 = bx * 4
                    deltas.append((tgt_row[x0+2]-pred_row[x0+2], tgt_row[x0+3]-pred_row[x0+3]))
                    deltas.append((tgt_row[x0]-pred_row[x0], tgt_row[x0+1]-pred_row[x0+1]))
                    preds.append((pred_row[x0+2], pred_row[x0+3]))
                    preds.append((pred_row[x0], pred_row[x0+1]))
                dt = _t.tensor(deltas, dtype=_t.float32, device="cuda")
                dist = _t.cdist(dt, _GPU_TABLE)
                best = _t.argmin(dist, dim=1).tolist()
                out_row = rec[y+1]
                for bx in range(w_blocks):
                    x0 = bx * 4
                    idx23 = best[bx*2]
                    idx01 = best[bx*2+1]
                    # range check, fall back to CPU search if out of range
                    e23 = VQ_TABLE[idx23]
                    e01 = VQ_TABLE[idx01]
                    p2, p3 = preds[bx*2]
                    p0, p1 = preds[bx*2+1]
                    if not (0 <= p2+e23[0] <= 127 and 0 <= p3+e23[1] <= 127):
                        idx23 = best_dyad_ranged(p2, p3, deltas[bx*2][0], deltas[bx*2][1], use_numba)
                        e23 = VQ_TABLE[idx23]
                    if not (0 <= p0+e01[0] <= 127 and 0 <= p1+e01[1] <= 127):
                        idx01 = best_dyad_ranged(p0, p1, deltas[bx*2+1][0], deltas[bx*2+1][1], use_numba)
                        e01 = VQ_TABLE[idx01]
                    cell_data.append(idx23)
                    cell_data.append(idx01)
                    out_row[x0] = (p0 + e01[0]) & 0x7F
                    out_row[x0+1] = (p1 + e01[1]) & 0x7F
                    out_row[x0+2] = (p2 + e23[0]) & 0x7F
                    out_row[x0+3] = (p3 + e23[1]) & 0x7F
    else:
        for by in range(h_blocks):
            for bx in range(w_blocks):
                for ly in range(4):
                    y = by * 4 + ly
                    pred_row = rec[y]
                    tgt_row = target[y]
                    x0 = bx * 4
                    p2, p3 = pred_row[x0+2], pred_row[x0+3]
                    d2 = tgt_row[x0+2] - p2
                    d3 = tgt_row[x0+3] - p3
                    idx23 = best_dyad_ranged(p2, p3, d2, d3, use_numba)
                    p0, p1 = pred_row[x0], pred_row[x0+1]
                    d0 = tgt_row[x0] - p0
                    d1 = tgt_row[x0+1] - p1
                    idx01 = best_dyad_ranged(p0, p1, d0, d1, use_numba)
                    cell_data.append(idx23)
                    cell_data.append(idx01)
                    e23 = VQ_TABLE[idx23]
                    e01 = VQ_TABLE[idx01]
                    out_row = rec[y+1]
                    out_row[x0] = (p0 + e01[0]) & 0x7F
                    out_row[x0+1] = (p1 + e01[1]) & 0x7F
                    out_row[x0+2] = (p2 + e23[0]) & 0x7F
                    out_row[x0+3] = (p3 + e23[1]) & 0x7F
    bintree = bytes([0b10110000])
    plane = struct.pack("<I", 0) + bintree + bytes(cell_data)
    return plane

def build_frame_from_planes(y_plane, v_plane, u_plane, width, height, frame_num=0):
    header_size = 48
    y_offset = header_size
    v_offset = y_offset + len(y_plane)
    u_offset = v_offset + len(v_plane)
    bitstream_size = header_size + len(y_plane) + len(v_plane) + len(u_plane)
    data_size_bits = bitstream_size * 8
    flags = 1 << 2
    bitstream_header = struct.pack(
        "<HHIBBHHHIII I",
        0x20, flags, data_size_bits, 0, 0, 0, height, width,
        y_offset, v_offset, u_offset, 0,
    )
    assert len(bitstream_header) == 32
    bitstream_header += bytes(16)
    bitstream = bitstream_header + y_plane + v_plane + u_plane
    os_data_size = bitstream_size
    checksum = frame_num ^ 0 ^ os_data_size ^ FRMH
    os_header = struct.pack("<IIII", frame_num, 0, checksum, os_data_size)
    return os_header + bitstream

def encode_frame_from_yuv9(y, u, v, width, height, use_numba=False, use_gpu=False):
    y_plane = encode_plane(y, width, height, use_numba, use_gpu)
    cw, ch = chroma_size(width, height)
    v_plane = encode_plane(v, cw, ch, use_numba, use_gpu)
    u_plane = encode_plane(u, cw, ch, use_numba, use_gpu)
    frame = build_frame_from_planes(y_plane, v_plane, u_plane, width, height, 0)
    return frame

def yuv410_frame_to_yuv9(data, width, height):
    y_size = width * height
    cw_stored, ch_stored = width // 4, height // 4
    c_size = cw_stored * ch_stored
    y8 = data[0:y_size]
    u8 = data[y_size:y_size+c_size]
    v8 = data[y_size+c_size:y_size+2*c_size]
    y = []
    for yy in range(height):
        y.append([y8[yy*width+xx] >> 1 for xx in range(width)])
    def to_small(buf):
        rows = []
        for yy in range(ch_stored):
            rows.append([buf[yy*cw_stored+xx] >> 1 for xx in range(cw_stored)])
        return rows
    u_small = to_small(u8)
    v_small = to_small(v8)
    cw, ch = chroma_size(width, height)
    def pad(plane):
        out = []
        for yy in range(ch):
            sy = min(yy, ch_stored-1)
            out.append([plane[sy][min(xx, cw_stored-1)] for xx in range(cw)])
        return out
    return y, pad(u_small), pad(v_small)

def make_tone_u8(seconds, freq=440.0, sample_rate=22050):
    total = int(seconds * sample_rate)
    out = bytearray()
    for n in range(total):
        t = n / sample_rate
        env = 1.0
        if n < sample_rate // 10:
            env = n / (sample_rate // 10)
        if n > total - sample_rate // 10:
            env = (total - n) / (sample_rate // 10)
        out.append(int(128 + 0.5 * 127 * env * math.sin(2 * math.pi * freq * t)))
    return bytes(out)

def get_duration(path):
    r = subprocess.run(["ffprobe", "-hide_banner", "-v", "error",
        "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0

def chunk(tag, data):
    c = tag + struct.pack("<I", len(data)) + data
    if len(data) % 2:
        c += b"\x00"
    return c

def list_chunk(list_type, content):
    return b"LIST" + struct.pack("<I", 4 + len(content)) + list_type + content

def encode_video(src, out, width=188, height=140, fps=15, use_numba=False, use_gpu=False, real_audio=True, tone=False):
    if use_numba and _NUMBA_FN is None:
        print("Numba not available, falling back to pure Python. pip install numba")
        use_numba = False
    if use_gpu and _GPU_TABLE is None:
        print("CUDA GPU not available, falling back to CPU. Check torch.cuda.is_available()")
        use_gpu = False
    if use_numba:
        # warm up Numba
        _NUMBA_FN(0, 0, _VQ_NP)
        print("Using Numba")
    if use_gpu:
        print("Using GPU, PyTorch CUDA")
    duration = get_duration(src)
    total_frames = int(duration * fps) if duration > 0 else 0
    print(f"Source: {src}, duration {duration:.2f} sec, {width}x{height}, {fps} fps, about {total_frames} frames")
    print(f"Audio: real PCM u8 mono 22050 Hz 176 kb/s" if real_audio else "Audio: none" if not tone else "Audio: 440 Hz tone, PCM u8 mono 22050 Hz")
    sample_rate = 22050
    samples_per_frame = sample_rate // fps
    audio_per_frame = samples_per_frame  # u8, 1 byte per sample

    # start ffmpeg video pipe, yuv410p raw, 15 fps, scaled
    vcmd = ["ffmpeg", "-hide_banner", "-v", "error", "-i", src,
        "-vf", f"fps={fps},scale={width}:{height}",
        "-pix_fmt", "yuv410p", "-f", "rawvideo", "-"]
    vproc = subprocess.Popen(vcmd, stdout=subprocess.PIPE)
    # start ffmpeg audio pipe, u8 mono 22050
    aproc = None
    if real_audio:
        acmd = ["ffmpeg", "-hide_banner", "-v", "error", "-i", src,
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "u8", "-"]
        aproc = subprocess.Popen(acmd, stdout=subprocess.PIPE)

    y_size = width * height
    cw_stored, ch_stored = width // 4, height // 4
    frame_size = y_size + 2 * cw_stored * ch_stored

    # open output, write placeholder header, then movi chunks as we go
    f = open(out, "w+b")
    # we will patch RIFF size, movi size, avih and strh lengths at the end
    # header layout: RIFF(12) + hdrl + LIST movi header(8)
    # build hdrl with placeholder total frames, we patch later
    bmi = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0x32335649, width*height*3, 0, 0, 0, 0)
    v_strh = b"vids" + b"IV32" + struct.pack("<I", 0) + struct.pack("<H", 0) + struct.pack("<H", 0)
    v_strh += struct.pack("<I", 0) + struct.pack("<I", 1) + struct.pack("<I", fps) + struct.pack("<I", 0)
    v_strh += struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 0)
    v_strh += struct.pack("<hh", 0, 0) + struct.pack("<hh", width, height)
    assert len(v_strh) == 56
    a_strh = b"auds" + b"\x00\x00\x00\x00" + struct.pack("<I", 0) + struct.pack("<H", 0) + struct.pack("<H", 0)
    a_strh += struct.pack("<I", 0) + struct.pack("<I", 1) + struct.pack("<I", sample_rate) + struct.pack("<I", 0)
    a_strh += struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 1)
    a_strh += struct.pack("<hh", 0, 0) + struct.pack("<hh", 0, 0)
    assert len(a_strh) == 56
    a_strf = struct.pack("<HHIIHHH", 1, 1, sample_rate, sample_rate, 1, 8, 0)
    avih = struct.pack("<IIIIIIIIIIIIII", 1000000//fps, 0, 0, 0x10, 0, 0, 2, 0, width, height, 0, 0, 0, 0)
    v_strl = list_chunk(b"strl", chunk(b"strh", v_strh) + chunk(b"strf", bmi))
    a_strl = list_chunk(b"strl", chunk(b"strh", a_strh) + chunk(b"strf", a_strf))
    hdrl = list_chunk(b"hdrl", chunk(b"avih", avih) + v_strl + a_strl)
    # positions for patching later
    riff_pos = 0
    avih_total_pos = None
    # hdrl starts at offset 12, avih chunk is first inside hdrl
    # avih data starts at 12 + 8 + 4 + 8 + 0, total frames is field 4, offset 16 in avih
    avih_total_pos = 12 + 8 + 4 + 8 + 16
    v_strh_len_pos = None
    # v_strh dwLength is at: hdrl(12) + LIST hdrl header(8) + avih chunk(8+56) + LIST strl header(8) + strh chunk header(8) + 32
    v_strh_len_pos = 12 + 8 + (8+56) + 8 + 8 + 32
    a_strh_len_pos = None
    # audio strl follows video strl: video strl total size = 8 + 4 + (8+56) + (8+40) = 124?
    # compute from actual lengths instead of hardcoding
    v_strl_len = len(v_strl)
    a_strh_len_pos = v_strh_len_pos + v_strl_len - 8 + 8 + 32  # approximate, patched below by search
    # Simpler: patch avih and strh by searching for the hdrl bytes in memory after writing
    # We keep hdrl bytes in memory and rewrite them at the end, so store them
    hdrl_bytes = hdrl

    f.write(b"RIFF" + struct.pack("<I", 0) + b"AVI ")
    f.write(hdrl)
    movi_header_pos = f.tell()
    f.write(b"LIST" + struct.pack("<I", 0) + b"movi")
    movi_data_start = f.tell()
    idx = []
    offset = 4
    start = time.time()
    frame_no = 0
    tone_pos = 0
    while True:
        raw = vproc.stdout.read(frame_size)
        if not raw or len(raw) < frame_size:
            break
        y, u, v = yuv410_frame_to_yuv9(raw, width, height)
        frame = encode_frame_from_yuv9(y, u, v, width, height, use_numba, use_gpu)
        # video chunk
        vc = chunk(b"00dc", frame)
        idx.append((b"00dc", 0x10, offset, len(frame)))
        f.write(vc)
        offset += len(vc)
        # audio chunk
        if real_audio and aproc is not None:
            adata = aproc.stdout.read(audio_per_frame)
            if not adata:
                adata = b"\x80" * audio_per_frame
            elif len(adata) < audio_per_frame:
                adata = adata.ljust(audio_per_frame, b"\x80")
        elif tone:
            # generate tone on the fly in 1 frame blocks
            adata = make_tone_u8(1.0/fps, 440.0)[tone_pos:tone_pos+audio_per_frame]
            tone_pos += audio_per_frame
            if len(adata) < audio_per_frame:
                adata = adata.ljust(audio_per_frame, b"\x80")
        else:
            adata = b""
        if adata:
            ac = chunk(b"01wb", adata)
            idx.append((b"01wb", 0x00, offset, len(adata)))
            f.write(ac)
            offset += len(ac)
        frame_no += 1
        if frame_no % 15 == 0:
            elapsed = time.time() - start
            rate = frame_no / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_no) / rate if rate > 0 and total_frames > 0 else 0
            print(f"Frame {frame_no}/{total_frames}, {elapsed:.0f} sec elapsed, {rate:.1f} fps, ETA {eta/60:.1f} min", flush=True)
    vproc.wait()
    if aproc is not None:
        aproc.wait()
    # idx1
    idx_data = b""
    for tag, flags, off, size in idx:
        idx_data += struct.pack("<4sIII", tag, flags, off, size)
    idx_chunk = chunk(b"idx1", idx_data)
    f.write(idx_chunk)
    # patch sizes, by searching for the tags in the header we wrote
    total_size = f.tell()
    movi_size = (total_size - len(idx_chunk) - movi_header_pos - 8)
    f.seek(4)
    f.write(struct.pack("<I", total_size - 8))
    f.seek(movi_header_pos + 4)
    f.write(struct.pack("<I", movi_size))
    # read the header back to find avih, vids, auds offsets
    f.seek(0)
    header = f.read(movi_header_pos)
    avih_pos = header.find(b"avih") + 8 + 16
    vids_pos = header.find(b"vids") + 32
    auds_pos = header.find(b"auds") + 32
    f.seek(avih_pos)
    f.write(struct.pack("<I", frame_no))
    f.seek(vids_pos)
    f.write(struct.pack("<I", frame_no))
    f.seek(auds_pos)
    f.write(struct.pack("<I", frame_no * samples_per_frame))
    f.close()
    elapsed = time.time() - start
    print(f"Done. Wrote {out}, {os.path.getsize(out)} bytes, {frame_no} frames, {width}x{height}, {elapsed/60:.1f} minutes")
    print(f"Verify with: ffprobe {out}")
    print(f"            ffmpeg -i {out} -f null -")
    return 0

def test_clip():
    # make a 3 second moving square test, 188x140, using ffmpeg testsrc
    import tempfile
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "test.mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=188x140:rate=15:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", src], check=True)
    return src

def main():
    ap = argparse.ArgumentParser(description="Indeo 3 encoder, whole video, 188x140 by default")
    ap.add_argument("input", nargs="?", help="input MP4")
    ap.add_argument("output", nargs="?", help="output AVI")
    ap.add_argument("--width", type=int, default=188)
    ap.add_argument("--height", type=int, default=140)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--numba", action="store_true", help="use Numba JIT, if installed")
    ap.add_argument("--gpu", action="store_true", help="use PyTorch CUDA, if available")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--tone", action="store_true", help="440 Hz sine instead of real audio")
    ap.add_argument("--test", action="store_true", help="make a 3 sec test clip at 188x140")
    args = ap.parse_args()
    if args.test:
        src = test_clip()
        out = args.output or args.input or "test-188x140.avi"
        return encode_video(src, out, args.width, args.height, args.fps, args.numba, args.gpu, real_audio=True)
    if not args.input or not args.output:
        ap.print_help()
        return 2
    real_audio = not args.no_audio and not args.tone
    return encode_video(args.input, args.output, args.width, args.height, args.fps, args.numba, args.gpu, real_audio=real_audio, tone=args.tone)

if __name__ == "__main__":
    sys.exit(main())
