#!/usr/bin/env python3
"""
make_avi_parts.py: stream Indeo frames + PCM u8 audio into AVI parts.

Input: a concatenated Indeo frame file, and a raw PCM u8 audio
file, 22050 Hz mono.
Output: AVI parts, each up to --frames-per-part frames, with
video IV32 and audio pcm_u8 22050 Hz mono 8 bit 176 kb/s.
Default size is 320x240 at 15 fps, the only size the fast C
encoder is tested for. Use --width and --height to match a
different encoder output, both must be multiples of 4.

Naming: --prefix is the output base name, usually the input
video basename without its extension. One part comes out as
"<prefix>.avi". More than one part comes out as
"<prefix>-part01.avi", "<prefix>-part02.avi", and so on.
No "-iv32" suffix is added.

This streams, it never holds a whole part in memory. Sizes are
precomputed from the frame count, so no seeking back is needed.
A part is refused if its RIFF size would exceed 4 GB.

Usage:
  python3 make_avi_parts.py frames.iv32 audio.raw outdir --prefix wwdc2023 --frames-per-part 72000
  Skips parts whose output AVI already exists and is the expected size.
"""

import os
import struct
import sys

FPS = 15
SAMPLE_RATE = 22050
AUDIO_PER_FRAME = SAMPLE_RATE // FPS  # 1470 bytes, u8 mono
MAX_RIFF = 0xFFFFFFFF


def plane_size(w, h):
    return 6 + (w // 4) * (h // 4) * 8


def frame_bytes(width, height):
    cw, ch = width // 4, height // 4
    return 16 + 48 + plane_size(width, height) + 2 * plane_size(cw, ch)


def build_hdrl(n_frames, total_samples, width, height):
    bmi = struct.pack(
        "<IiiHHIIiiII",
        40, width, height, 1, 24, 0x32335649,
        width * height * 3, 0, 0, 0, 0,
    )
    v_strh = b""
    v_strh += b"vids" + b"IV32"
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<H", 0) + struct.pack("<H", 0)
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<I", 1)
    v_strh += struct.pack("<I", FPS)
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<I", n_frames)
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<I", 0)
    v_strh += struct.pack("<hh", 0, 0)
    v_strh += struct.pack("<hh", width, height)
    assert len(v_strh) == 56

    a_strh = b""
    a_strh += b"auds" + b"\x00\x00\x00\x00"
    a_strh += struct.pack("<I", 0)
    a_strh += struct.pack("<H", 0) + struct.pack("<H", 0)
    a_strh += struct.pack("<I", 0)
    a_strh += struct.pack("<I", 1)
    a_strh += struct.pack("<I", SAMPLE_RATE)
    a_strh += struct.pack("<I", 0)
    a_strh += struct.pack("<I", total_samples)
    a_strh += struct.pack("<I", 0)
    a_strh += struct.pack("<I", 0)
    a_strh += struct.pack("<I", 1)
    a_strh += struct.pack("<hh", 0, 0)
    a_strh += struct.pack("<hh", 0, 0)
    assert len(a_strh) == 56

    a_strf = struct.pack(
        "<HHIIHHH",
        1, 1, SAMPLE_RATE, SAMPLE_RATE * 1, 1, 8, 0,
    )
    assert len(a_strf) == 18

    avih = struct.pack(
        "<IIIIIIIIIIIIII",
        1000000 // FPS, 0, 0, 0x10,
        n_frames, 0, 2, 0, width, height, 0, 0, 0, 0,
    )
    assert len(avih) == 56

    def chunk(tag, data):
        c = tag + struct.pack("<I", len(data)) + data
        if len(data) % 2:
            c += b"\x00"
        return c

    def list_chunk(list_type, content):
        return b"LIST" + struct.pack("<I", 4 + len(content)) + list_type + content

    v_strl = list_chunk(b"strl", chunk(b"strh", v_strh) + chunk(b"strf", bmi))
    a_strl = list_chunk(b"strl", chunk(b"strh", a_strh) + chunk(b"strf", a_strf))
    hdrl = list_chunk(b"hdrl", chunk(b"avih", avih) + v_strl + a_strl)
    return hdrl


def part_size(n_frames, width, height):
    fb = frame_bytes(width, height)
    hdrl = build_hdrl(n_frames, n_frames * AUDIO_PER_FRAME, width, height)
    movi_content_len = 4 + n_frames * ((8 + fb) + (8 + AUDIO_PER_FRAME))
    idx_len = 8 + n_frames * 2 * 16
    riff_size = 4 + len(hdrl) + (8 + movi_content_len) + idx_len
    expected = 8 + riff_size
    return expected, riff_size


def write_part(frames_f, audio_f, out_path, n_frames, start_frame, width, height):
    fb = frame_bytes(width, height)
    hdrl = build_hdrl(n_frames, n_frames * AUDIO_PER_FRAME, width, height)
    movi_content_len = 4 + n_frames * ((8 + fb) + (8 + AUDIO_PER_FRAME))
    movi_len = 8 + movi_content_len
    idx_len = 8 + n_frames * 2 * 16
    riff_size = 4 + len(hdrl) + movi_len + idx_len
    if riff_size > MAX_RIFF:
        raise ValueError(f"part RIFF size {riff_size} exceeds 4 GB, use fewer frames per part")

    idx_entries = []
    offset = 4
    with open(out_path, "wb") as out:
        out.write(b"RIFF" + struct.pack("<I", riff_size) + b"AVI " + hdrl)
        out.write(b"LIST" + struct.pack("<I", movi_content_len) + b"movi")
        for i in range(n_frames):
            frame = frames_f.read(fb)
            if len(frame) != fb:
                raise RuntimeError(f"short frame at {start_frame + i}")
            out.write(b"00dc" + struct.pack("<I", len(frame)) + frame)
            idx_entries.append((b"00dc", 0x10, offset, len(frame)))
            offset += 8 + len(frame)
            audio = audio_f.read(AUDIO_PER_FRAME)
            if len(audio) != AUDIO_PER_FRAME:
                audio = audio.ljust(AUDIO_PER_FRAME, b"\x80")
            out.write(b"01wb" + struct.pack("<I", len(audio)) + audio)
            idx_entries.append((b"01wb", 0x00, offset, len(audio)))
            offset += 8 + len(audio)
        idx_data = b"".join(
            struct.pack("<4sIII", tag, flags, off, size)
            for tag, flags, off, size in idx_entries)
        out.write(b"idx1" + struct.pack("<I", len(idx_data)) + idx_data)
    return os.path.getsize(out_path)


def parse_int_arg(argv, name, default):
    for j, a in enumerate(argv):
        if a == name and j + 1 < len(argv):
            try:
                return int(argv[j + 1])
            except ValueError:
                print(f"invalid {name}: {argv[j + 1]}", file=sys.stderr)
                return None
    return default


def parse_str_arg(argv, name, default):
    for j, a in enumerate(argv):
        if a == name and j + 1 < len(argv):
            return argv[j + 1]
    return default


def main():
    if len(sys.argv) < 4:
        print("usage: make_avi_parts.py frames.iv32 audio.raw outdir [--prefix X] [--frames-per-part N] [--width W] [--height H]", file=sys.stderr)
        return 2
    frames_path, audio_path, outdir = sys.argv[1:4]
    argv = sys.argv[4:]
    prefix = parse_str_arg(argv, "--prefix", "part")
    if "/" in prefix or "\\" in prefix or prefix in ("", ".", ".."):
        print(f"invalid prefix: {prefix!r}", file=sys.stderr)
        return 2
    per_part = parse_int_arg(argv, "--frames-per-part", 72000)
    width = parse_int_arg(argv, "--width", 320)
    height = parse_int_arg(argv, "--height", 240)
    if per_part is None or width is None or height is None:
        return 2
    if per_part < 1 or per_part > 90000:
        print("--frames-per-part must be 1 to 90000", file=sys.stderr)
        return 2
    if width < 4 or height < 4 or width % 4 != 0 or height % 4 != 0 or width > 1024 or height > 1024:
        print("--width and --height must be positive multiples of 4, at most 1024", file=sys.stderr)
        return 2
    fb = frame_bytes(width, height)
    frames_size = os.path.getsize(frames_path)
    if frames_size % fb != 0:
        print(f"frames file size {frames_size} is not a multiple of frame size {fb}", file=sys.stderr)
        return 2
    total_frames = frames_size // fb
    if total_frames == 0:
        print("no frames encoded, nothing to write", file=sys.stderr)
        return 2
    n_parts = (total_frames + per_part - 1) // per_part
    print(f"Total frames {total_frames}, {n_parts} parts, {per_part} frames per part")
    os.makedirs(outdir, exist_ok=True)
    with open(frames_path, "rb") as frames_f, open(audio_path, "rb") as audio_f:
        for part in range(n_parts):
            start = part * per_part
            n = min(per_part, total_frames - start)
            if n_parts == 1:
                out_path = os.path.join(outdir, f"{prefix}.avi")
            else:
                out_path = os.path.join(outdir, f"{prefix}-part{part + 1:02d}.avi")
            expected, riff_size = part_size(n, width, height)
            if riff_size > MAX_RIFF:
                print(f"part {part + 1} RIFF size exceeds 4 GB, use fewer frames per part", file=sys.stderr)
                return 2
            if os.path.exists(out_path) and os.path.getsize(out_path) == expected:
                print(f"Part {part + 1:02d}: already done, skipping {out_path}")
                frames_f.seek(n * fb, 1)
                audio_f.seek(n * AUDIO_PER_FRAME, 1)
                continue
            print(f"Part {part + 1:02d}: writing {n} frames, {out_path}", flush=True)
            size = write_part(frames_f, audio_f, out_path, n, start, width, height)
            print(f"Part {part + 1:02d}: wrote {size} bytes, expected {expected}, ok={size == expected}", flush=True)
            if size != expected:
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
