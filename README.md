# CineStill-2.5D

A fully offline, zero-AI-model procedural 2.5D cinematography engine that transforms a single reference still image into a 45-second cinematic short film complete with parallax camera motion, atmospheric effects, rack-focus depth of field, and a custom stereo instrumental score synthesised from scratch in NumPy.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1U8KrMmDf4ONNEQ-Ko-E63gKJFWk_aELq)

## Overview

Instead of relying on heavy diffusion or image-to-video models, `CineStill-2.5D` uses classical computer graphics, optical simulation, and digital signal processing (DSP) in Python:

1. **Gaussian-Smoothed Virtual Camera:** Keyframed dolly-in, orbital drift, close-up push, and wide pull-back with multi-plane depth parallax (sky, skyline, foreground couple).
2. **Local Displacement Physics:** Soft spatial displacement fields animate drifting clouds, swaying trees, fluttering leaves, hair/fabric wind motion, and subtle breathing while preserving original faces and details.
3. **Atmospheric & Lens Effects:** Volumetric sun god-rays with halo, twinkling dust motes, multi-depth floating petals, dynamic depth-of-field with focus pull (his face → her face → foreground petals → wide), sunset-to-lavender colour grading, bloom, vignette, and film grain.
4. **Procedural Stereo Soundtrack:** A 45-second original instrumental score synthesised natively in NumPy (`44.1 kHz` stereo WAV) featuring inharmonic piano harmonics, vibrato strings, cellos, warm orchestral pads, low-pass wind ambience, distant bird chirps, and FFT convolution reverb, resolving on a rolled D-major chord.
5. **Broadcast-Ready Export:** Streams raw frames directly into `ffmpeg` (`libx264` + `AAC 256k`, `yuv420p`, `+faststart`) for clean MP4 output.

## Cinematography & Score Timeline

![CineStill-2.5D Timeline](assets/pipeline_timeline.png)

## Project Structure

```text
CineStill-2.5D/
├── assets/
│   └── pipeline_timeline.png
├── notebooks/
│   └── cinestill_2_5d.ipynb
├── src/
│   └── make_film.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start

### Run in Google Colab (Recommended)
Click the **Open in Colab** badge above, upload your reference still image (e.g., `Sunset_Embrace_on_the_Rooftop.png`), and run all cells.

### Run Locally
```bash
git clone https://github.com/lalithesh2006/CineStill-2.5D.git
cd CineStill-2.5D
pip install -r requirements.txt
```

Render full 1080×1920 vertical cinema output (24 fps):
```bash
python src/make_film.py --image Sunset_Embrace_on_the_Rooftop.png --out film.mp4
```

Render a fast 360×640 @ 12 fps draft preview:
```bash
python src/make_film.py --image Sunset_Embrace_on_the_Rooftop.png --out preview.mp4 --preview
```

Generate only the 45-second stereo WAV score:
```bash
python src/make_film.py --audio-only --out film.mp4
```

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--image` | `Sunset_Embrace_on_the_Rooftop.png` | Path to input reference still image |
| `--out` | `film.mp4` | Output MP4 file path |
| `--width` | `1080` | Output video width in pixels |
| `--height` | `1920` | Output video height in pixels |
| `--fps` | `24` | Output frames per second |
| `--preview` | `False` | Fast 360×640 @ 12 fps draft render |
| `--audio-only` | `False` | Synthesise only the stereo `.wav` soundtrack |

## Customizing for Your Own Image

Update the normalized `(0.0 – 1.0)` anchor coordinates near the top of `src/make_film.py` to match your photo's layout:
* `SUN` — Light source origin for volumetric god-rays
* `FACE_MAN` / `FACE_WOMAN` — Depth-of-field focus pull targets
* `displacement()` — Regional masks (`box` / `blob`) for sky, foliage, hair, and fabric

## Note on 2.5D Procedural Animation

This pipeline creates subtle 2.5D parallax and local fluid-warp animation from a single still rather than true 3D skeletal or facial character animation. For full limb or expression changes, pair this procedural score and colour grade with an image-to-video model.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
