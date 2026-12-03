#!/bin/bash
# encode_fast.sh: full video to Indeo 3, fast, using the C encoder.
# Usage: ./encode_fast.sh input.mp4 output-dir [width height]
# Default 320x240, 15 fps. Output is AVI files named after the
# input file, Indeo 3 IV32, with real audio as PCM u8 mono
# 22050 Hz 176 kb/s. A 2 hour video takes about 4 minutes.
# Needs: gcc, ffmpeg, ffprobe, python3. No Numba, no CUDA, no GPU.
#
# Any length: the encoder streams the whole input until EOF, and
# make_avi_parts.py splits it into as few parts as needed.
# A part is capped at 72000 frames (80 minutes, about 3.23 GB)
# because a classic AVI RIFF header is 32 bit and cannot hold
# more than 4 GB per file. A video shorter than 80 minutes comes
# out as a single AVI named after the input, for example
# wwdc2023.mp4 becomes wwdc2023.avi. A 2 hour video becomes
# wwdc2023-part01.avi and wwdc2023-part02.avi, and so on.
# Override the cap with INDEO_PART_FRAMES, e.g.
#   INDEO_PART_FRAMES=36000 ./encode_fast.sh in.mp4 out
# for 40 minute parts. Do not set it above 90000, that is
# about 100 minutes and close to the 4 GB AVI limit.
#
# Only 320x240 is supported by the fast C encoder. For other
# sizes use indeo3_program.py, the Python encoder.
# Intermediate files (frames.iv32, audio.raw) go in a temp
# directory and are removed on success and on failure. The
# temp directory is made next to the output, not in /tmp,
# because /tmp on this machine is a 512 MB tmpfs and a 20
# minute encode needs about 800 MB of intermediates alone.
# If TMPDIR is set to a large disk, that is used instead.
# The output directory ends up with only the AVI file or files.
set -euo pipefail
SRC="${1:-}"
OUTDIR="${2:-out}"
WIDTH="${3:-320}"
HEIGHT="${4:-240}"
if [ -z "$SRC" ]; then echo "usage: $0 input.mp4 output-dir [width height]" >&2; exit 2; fi
if [ ! -f "$SRC" ]; then echo "input not found: $SRC" >&2; exit 2; fi
case "$WIDTH" in ''|*[!0-9]*) echo "width must be a number: $WIDTH" >&2; exit 2;; esac
case "$HEIGHT" in ''|*[!0-9]*) echo "height must be a number: $HEIGHT" >&2; exit 2;; esac
if [ "$WIDTH" != 320 ] || [ "$HEIGHT" != 240 ]; then
  echo "fast encoder supports 320x240 only, use indeo3_program.py for ${WIDTH}x${HEIGHT}" >&2
  exit 2
fi
PART_FRAMES="${INDEO_PART_FRAMES:-72000}"
case "$PART_FRAMES" in ''|*[!0-9]*) echo "INDEO_PART_FRAMES must be a number: $PART_FRAMES" >&2; exit 2;; esac
if [ "$PART_FRAMES" -lt 1 ] || [ "$PART_FRAMES" -gt 90000 ]; then
  echo "INDEO_PART_FRAMES must be 1 to 90000" >&2; exit 2
fi
for tool in ffmpeg ffprobe gcc python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then echo "missing tool: $tool" >&2; exit 2; fi
done
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/indeo3_encode_fast" ]; then
  echo "Compiling C encoder..."
  gcc -O3 -o "$DIR/indeo3_encode_fast" "$DIR/indeo3_encode_fast.c"
fi
mkdir -p "$OUTDIR"
# Base name: input filename without its directory and without
# its last extension. "a.b.mp4" becomes "a.b", "clip" stays
# "clip", ".hidden" stays ".hidden". No path separators survive.
FILENAME="$(basename -- "$SRC")"
BASE="${FILENAME%.*}"
if [ -z "$BASE" ]; then BASE="$FILENAME"; fi
case "$BASE" in */*|*\\*) echo "bad input filename: $FILENAME" >&2; exit 2;; esac
# Refuse to overwrite the input itself.
OUTDIR_ABS="$(cd "$OUTDIR" && pwd)"
SRC_ABS="$(cd "$(dirname -- "$SRC")" && pwd)/$(basename -- "$SRC")"
if [ "$OUTDIR_ABS/$BASE.avi" = "$SRC_ABS" ]; then
  echo "output would overwrite input: $SRC" >&2; exit 2
fi
# Remove stale outputs for this base name only, so a rerun
# never keeps an old AVI of the expected size by mistake.
rm -f "$OUTDIR/$BASE.avi"
rm -f "$OUTDIR"/"$BASE"-part[0-9][0-9].avi
TMPDIR="$(mktemp -d "${TMPDIR:-$OUTDIR}/.indeo-tmp.XXXXXX")"
cleanup() {
  rm -rf "$TMPDIR"
}
trap cleanup EXIT
echo "Video: $SRC -> yuv410p ${WIDTH}x${HEIGHT} 15 fps"
ffmpeg -hide_banner -v error -i "$SRC" -vf "fps=15,scale=${WIDTH}:${HEIGHT}" -pix_fmt yuv410p -f rawvideo - | "$DIR/indeo3_encode_fast" - "$TMPDIR/frames.iv32" 0 "$WIDTH" "$HEIGHT"
FRAME_COUNT="$(( $(stat -c %s "$TMPDIR/frames.iv32") / 43282 ))"
if [ "$FRAME_COUNT" -eq 0 ]; then echo "no frames encoded from $SRC" >&2; exit 2; fi
if ffprobe -hide_banner -v error -show_entries stream=codec_type -of csv=p=0 "$SRC" 2>/dev/null | grep -q '^audio$'; then
  echo "Audio: real audio -> PCM u8 mono 22050 Hz"
  ffmpeg -hide_banner -v error -i "$SRC" -vn -ac 1 -ar 22050 -f u8 "$TMPDIR/audio.raw"
else
  echo "Audio: no audio stream, writing silence"
  python3 -c "import sys; n=int(sys.argv[1])*1470; open(sys.argv[2],'wb').write(b'\x80'*n)" "$FRAME_COUNT" "$TMPDIR/audio.raw"
fi
echo "AVI parts, up to 80 minutes each (AVI 4 GB limit, see header):"
python3 "$DIR/make_avi_parts.py" "$TMPDIR/frames.iv32" "$TMPDIR/audio.raw" "$OUTDIR" --prefix "$BASE" --frames-per-part "$PART_FRAMES" --width "$WIDTH" --height "$HEIGHT"
echo "Verifying:"
OUT_FILES=()
if [ -f "$OUTDIR/$BASE.avi" ]; then OUT_FILES+=("$OUTDIR/$BASE.avi"); fi
shopt -s nullglob
for partfile in "$OUTDIR/$BASE"-part[0-9][0-9].avi; do OUT_FILES+=("$partfile"); done
shopt -u nullglob
if [ "${#OUT_FILES[@]}" -eq 0 ]; then echo "no AVI output was created" >&2; exit 2; fi
for f in "${OUT_FILES[@]}"; do
  ffprobe -hide_banner -v error -show_entries stream=codec_name,width,height -of default=noprint_wrappers=1 "$f" | head -3
done
echo "Done. Output is in $OUTDIR"
