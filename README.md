# CutoutCraft

**Batch image background removal by MananKateshiya**

`CutoutCraft` is a command-line tool that removes backgrounds from a directory of
PNG and JPEG images using local segmentation models through
[rembg](https://github.com/danielgatis/rembg). Processed images are saved as
transparent RGBA PNG files.

## Features

- Process PNG, JPG, and JPEG images in batches.
- Choose from rembg models, including BiRefNet, ISNet, U2Net, and Silueta.
- Optionally scan subdirectories and preserve their folder structure.
- Preserve image dimensions and embedded ICC color profiles.
- Adjust worker count, PNG compression, and mask refinement options.
- Skip outputs that already exist and optionally write detailed logs.

## Example

The input photo on the left becomes a PNG with a transparent background on the
right:

| Input | Background removed |
| --- | --- |
| ![Cat before background removal](docs/assets/cat-input.jpg) | ![Cat with its background removed](docs/assets/cat-output.png) |
| ![Dog before background removal](docs/assets/max-input.jpeg) | ![Cat with its background removed](docs/assets/max-output.png) |

## Requirements

- Python 3.11 through 3.14.
- The project dependencies listed in `pyproject.toml`, including Pillow,
  rembg, ONNX Runtime, and tqdm.

> [!NOTE]
> If you're using an iPhone, convert your HEIC photos to another lossless format
> with my [HEIC Image Converter](https://github.com/MananKateshiya/heic-image-converter).

## Installation

Install [uv](https://docs.astral.sh/uv/) if it is not already available, then
run from the project directory:

```shell
uv sync
```

The first run may download the selected model weights.

## Usage

Pass separate input and output directories:

```shell
uv run python run_cutout_craft.py \
  --input-dir ./images \
  --output-dir ./output
```

On Windows PowerShell, the same command can be entered on one line:

```powershell
uv run python run_cutout_craft.py --input-dir .\images --output-dir .\output
```

To include nested folders, choose a model, and skip files already processed:

```shell
uv run python run_cutout_craft.py \
  --input-dir ./images \
  --output-dir ./output \
  --recursive \
  --model birefnet-general \
  --skip-existing
```

Use `--help` to see all available options:

```shell
uv run python run_cutout_craft.py --help
```

### Supported models

Select a model with `--model`; the default is `silueta`. Approximate download
sizes are based on the model files published by
[rembg](https://github.com/danielgatis/rembg#models). Each model downloads on
first use and is cached locally.

| Model | Best suited for | Approx. download |
| --- | --- | ---: |
| `birefnet-general` | High-quality general-purpose cutouts when disk space is not a concern. | 973 MB |
| `birefnet-general-lite` | General-purpose cutouts with a lighter BiRefNet model. | 224 MB |
| `birefnet-portrait` | People and portrait photos. | 973 MB |
| `birefnet-dis` | Clear foreground objects in dichotomous/salient-object scenes. | 973 MB |
| `birefnet-hrsod` | High-resolution salient objects. | 973 MB |
| `birefnet-cod` | Camouflaged or concealed objects. | 973 MB |
| `birefnet-massive` | Salient objects across a broad range of scenes. | 973 MB |
| `bria-rmbg` | High-quality general-purpose background removal; check BRIA's license for commercial use. | 1,024 MB |
| `isnet-general-use` | General-purpose foreground and object segmentation. | 179 MB |
| `isnet-anime` | Anime characters and illustrations. | 176 MB |
| `u2net` | General-purpose cutouts with a traditional, broadly capable model. | 176 MB |
| `u2netp` | Small downloads and quick processing when a lightweight model is preferred. | 4.6 MB |
| `u2net_human_seg` | Human subjects. | 176 MB |
| `u2net_cloth_seg` | Clothing regions on people (clothing segmentation, not a general subject mask). | 176 MB |
| `silueta` | General-purpose cutouts with a compact model; the default choice. | 44 MB |
| `sam` | Segmenting the object at the image center; this CLI uses rembg's default center-point prompt. | 376 MB total |

Weights are stored by default in
`~/.rembg/models/<model>/<model>.onnx` (on Windows,
`%USERPROFILE%\.rembg\models\<model>\`). SAM stores its encoder and decoder in
`~/.rembg/models/sam/`. Set `REMBG_HOME` to use a different cache root.
Existing `U2NET_HOME` configurations are also honored.

### Common options

| Option | Description |
| --- | --- |
| `-i`, `--input-dir` | Required directory containing source images. |
| `-o`, `--output-dir` | Required directory for transparent PNG outputs; created if needed. |
| `-r`, `--recursive` | Include images in nested directories and mirror their folder structure. |
| `-m`, `--model` | Segmentation model to use; defaults to `silueta`. |
| `-w`, `--workers` | Number of concurrent workers. |
| `--gpu` | Use NVIDIA CUDA instead of CPU; requires compatible CUDA and cuDNN libraries. CPU is the default. |
| `--alpha-matting` | Refine fine edges, such as hair or fur. |
| `--post-process-mask` | Apply mask boundary post-processing. |
| `--skip-existing` | Leave existing output files unchanged (the default). |
| `--overwrite` | Replace existing output files instead of skipping them. |
| `--compress-level` | Lossless PNG compression level from 0 to 9. |
| `--log-file` | Optional path for detailed logs. |
| `-v`, `--verbose` | Enable debug logging. |

CPU inference is used by default to avoid attempting CUDA when its runtime
libraries are unavailable. Add `--gpu` to request NVIDIA GPU inference; install
the CUDA and cuDNN versions required by your ONNX Runtime build first.

## License

No license has been specified yet.

## Support

If you like this project and find the tool useful, feel free to
[buy me a coffee](https://buymeacoffee.com/manankateshiya).

---

**by MananKateshiya**
