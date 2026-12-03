# Indeo 3 encoder for Linux

Converts any video to Indeo 3 (IV32), 320x240, 15 fps, in an AVI file.

There wasn't one, as far as I know, so I made one.

## Use

Install gcc and FFmpeg first.

```
Fedora:  sudo dnf install gcc ffmpeg
Ubuntu:  sudo apt install gcc ffmpeg
macOS:   brew install gcc ffmpeg
```

Then run:

```
./encode_fast.sh input.mp4 output-dir
```

That makes `output-dir/input.avi`. If the video is over 80 minutes, it splits into `input-part01.avi`, `input-part02.avi`, and so on. A 2 hour video takes about 4 minutes to encode.

For other sizes, use `indeo3_program.py` instead. The fast encoder only does 320x240.

Have not tested on Mac, it probably works. For Windows the python one might work otherwise just use WSL (Windows Subsystem for Linux).
