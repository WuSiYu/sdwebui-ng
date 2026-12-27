# sdwebui-ng

A modern, high-performance Stable Diffusion XL inference engine and Studio WebUI built on **PyTorch 2.x**, **custom Triton fused kernels**, **shared-pool CUDA Graphs**, **FastAPI**, and a **React + Tailwind CSS** single-page interface.

`sdwebui-ng` is designed as a drop-in, zero-Gradio successor to classic `stable-diffusion-webui` (AUTOMATIC1111) for SDXL workflows—preserving **1:1 prompt, sampler, scheduler, infotext, and seed parity** and **`/sdapi/v1/*` REST API compatibility**, while eliminating legacy dependency conflicts and unlocking multi-fold GPU speedups across NVIDIA RTX 20 / 30 / 40 / 50 series GPUs.

> [!WARNING]
> **Scope & Limitations**: `sdwebui-ng` currently focuses exclusively on **SDXL** standard generation workflows—**txt2img**, **Hires.fix**, **img2img**, **Inpainting**, **LoRA**, **Neural Super-Resolution** (`SwinIR v2` / `RealESRGAN` / `DAT`), **PNG Info inspection**, **Built-in Image Gallery**, and core **`/sdapi/v1/*`** endpoints.
> It **does not** currently support ControlNet, IP-Adapter, ADetailer, non-SDXL architectures (SD 1.5 / SD3 / Flux), or third-party AUTOMATIC1111 extensions and custom scripts.

![sdwebui-ng Interface](docs/screenshot.png)

---

## Key Features

### 1. 1:1 AUTOMATIC1111 Workflow & Mathematical Parity
- **Exact Seed & Prompt Reproduction**: Drag-and-drop any PNG (or load historical generation metadata) to reproduce matching compositions with identical dual-CLIP (`CLIP-L` + `OpenCLIP ViT-bigG/14`) 77-token chunking, `comma_padding_backtrack`, mean-preserving emphasis, `<lora:name:weight>` hot-patching, and `AutoV2` model hashes.
- **Samplers & Noise Schedules**: Full parity across `DPM++ 2M`, `DPM++ 2M SDE`, `DPM++ SDE`, `DPM++ 2S a`, `Euler`, `Euler a`, `Heun`, `LMS`, `DDIM`, and `UniPC`, paired with `Automatic`, `Karras`, `Exponential`, `Polyexponential`, `Uniform`, and `SGM Uniform` schedules and GPU / CPU / NV (`Philox`) RNG sources.
- **Drop-In REST API**: Supports `/sdapi/v1/txt2img`, `/sdapi/v1/img2img`, `/sdapi/v1/extra-single-image`, `/sdapi/v1/png-info`, `/sdapi/v1/progress`, `/sdapi/v1/interrupt`, `/sdapi/v1/options`, `/sdapi/v1/sd-models`, `/sdapi/v1/samplers`, `/sdapi/v1/schedulers`, `/sdapi/v1/upscalers`, and `/sdapi/v1/loras`.

### 2. Custom Triton Kernels & Shared-Pool CUDA Graph Engine
- **Zero-Copy Meta-Device Loader**: Instantiates the 3.5B-parameter SDXL graph on `meta` device in `< 2 ms` and streams `.safetensors` weights directly onto GPU memory (`~1.1 s` cold load, zero host RAM spike).
- **Zero-Transpose Physical NHWC UNet**: Full `channels_last` execution where `Conv2d` NHWC memory aliases SpatialTransformer `[B, H*W, C]` token layout with zero permutation copies, combined with precomputed 70-layer Cross-Attention `(K, V)` projections, precomputed Timestep/ADM FiLM tables, and **Masked-Batch-CFG** (running unequal positive/negative token lengths in a single `B=2` pass without padding drift).
- **Custom Triton Fused Kernels**:
  - `Fused GEGLU` (eliminates strided 10,240-dim FFN chunk round-trips)
  - 2-stage coalesced `NHWC Fused (AddEmb +) GroupNorm(32) + SiLU`
  - `Fused Residual Add + LayerNorm` across all 210 Transformer norms per step
  - `Fused CFG + EpsScaling` and GPU `VAE -> RGB uint8` postprocessing with pinned-memory async DMA and multi-threaded background PNG encoding
  - **`Split-D (head_dim=512) VAE FlashAttention`**: Tiles `D=512` into `4 × 128` register blocks (`< 43 KB` SRAM, $O(N)$ memory), eliminating multi-gigabyte quadratic VAE attention spikes at high resolutions
  - **`SageAttention-2 INT8`**: Per-head `K`-mean smoothing + `INT8` Tensor Core `QK^T` + `FP16` `PV` online softmax for high-resolution Self-Attention
- **Shared-Memory-Pool `CUDAGraph`**: Captures static whole-UNet and VAE decode graphs sharing a single `torch.cuda.graph_pool_handle()` across base sampling, Hires.fix, `Late-CFG` (`B=1` tail reuse), and `DeepCache` shallow skip steps, with automatic L2 persistence window pinning (`cudaAccessPolicyWindow`) on large-L2 GPUs and `FP8` (`torch._scaled_mm`) linear layers on Ada / Hopper / Blackwell.

### 3. Multi-Generation GPU Auto-Profiling (`sm_75` – `sm_120`, `8 GB` – `32 GB+`)
At startup, `sdwebui-ng` probes compute capability, total VRAM, L2 cache capacity, and SM count to configure optimal execution paths automatically:

| Capability / Optimization | RTX 50 Series (`sm_120`) | RTX 40 Series (`sm_89`) | RTX 30 Series / A4000 (`sm_86`) | RTX 20 Series (`sm_75`) |
| :--- | :---: | :---: | :---: | :---: |
| Physical NHWC + Precomputed Cross-KV & FiLM | Yes | Yes | Yes | Yes |
| Triton Fused Ops (`GEGLU` / `GN+SiLU` / `LayerNorm` / `CFG`) | Yes | Yes | Yes | Yes |
| Shared-Pool `CUDAGraph` (`>= 11 GB` VRAM) | Yes | Yes | Yes | Yes |
| `Late-CFG` + `DeepCache` Trajectory Acceleration | Yes | Yes | Yes | Yes |
| `BF16` + Split-D `512` Triton VAE FlashAttention | Yes | Yes | Yes | Auto `FP32` Tiled VAE |
| `SageAttention-2` `INT8` Tensor Core Attention | Yes | Yes | Yes | Auto `FP16` Cutlass SDPA |
| L2 Cache Persistence Pinning (`>= 32 MB` L2) | Yes (`96 MB`) | Yes (`36–72 MB`) | Auto-skipped (`4–6 MB`) | Auto-skipped (`4–6 MB`) |
| Hardware `MXFP8` / `FP8` Transformer Linears (`_scaled_mm`) | `1×32 MXFP8` | Tensor `FP8` | Auto-skipped | Auto-skipped |

*VRAM Tiering*: GPUs with `8–10 GB` VRAM automatically offload dual CLIP text encoders back to system memory after the ~15 ms prompt encoding phase (freeing `1.3 GB` VRAM before UNet execution) and tighten Seamless Tiled VAE thresholds.

### 4. Lightweight Studio WebUI (Zero Gradio, Zero Node.js Runtime)
- **Prebuilt Bilingual SPA (`English` / `中文`, `~104 KB` gzipped)**: Served directly by FastAPI with `0%` idle background polling, automatic browser locale detection, and 1-click language & theme switching.
- **Live Incremental Multi-Image Streaming**: View, zoom, favorite, or route earlier images in a batch while remaining images continue generating, or select the live generating slot to watch continuous TAESD previews.
- **Touch-Ready Inpainting & Super-Resolution**: Dual-canvas brush/pinch-zoom mask editor (`Only masked` high-res crop + Gaussian feathering) and `spandrel`-powered tiled neural upscaling (`SwinIR v2`, `SwinIR`, `RealESRGAN`, `ESRGAN`, `DAT`, `HAT`, `ScuNET`).
- **Fast Gallery Indexer**: Direct 32 KB PNG binary chunk parser capable of indexing and searching tens of thousands of historical images with cached WebP thumbnails.

---

## Requirements

- **OS**: Linux, WSL2, or Docker (Windows supported with automatic PyTorch fallback or `triton-windows`)
- **GPU**: NVIDIA GPU with Compute Capability `>= 7.5` (RTX 20 / 30 / 40 / 50 series, Tesla T4, A10/A4000/A5000/A6000/L40S/H100) and `>= 8 GB` VRAM (`>= 12 GB` recommended)
- **Driver**: NVIDIA Driver supporting CUDA 12.1+ (`>= 570` recommended for CUDA 12.8 / Blackwell; `>= 535` / `550` LTS drivers are automatically detected by `webui.sh`)
- **Python**: 3.11 – 3.13 (managed automatically if [`uv`](https://docs.astral.sh/uv/) is installed)
- **C Toolchain** *(for Triton JIT fused kernels on Linux/WSL2)*: `gcc` (or `clang`) and `python3-dev` (`sudo apt install -y gcc python3-dev` on Ubuntu/Debian; without a C compiler, `sdwebui-ng` automatically falls back to standard PyTorch kernels)

---

## Quick Start

### 1. Launch with One Command

Clone the repository and run `./webui.sh`:

```bash
git clone <repo-url> sdwebui-ng
cd sdwebui-ng
./webui.sh
```

On first launch, `webui.sh` inspects your NVIDIA driver's supported CUDA version via `nvidia-smi`, creates an isolated `.venv` (via `uv` if available, or standard `python3 -m venv`), installs matching PyTorch + Triton wheels, and starts the server at `http://127.0.0.1:7860`.

### 2. Placing Models (or Sharing an Existing AUTOMATIC1111 Directory)

- **Zero-Copy Migration from AUTOMATIC1111**:
  If `~/stable-diffusion-webui` exists on your machine, `sdwebui-ng` automatically discovers and shares its `models/`, `embeddings/`, and historical `outputs/` without duplicating files. You can also point to any custom installation directory:
  ```bash
  ./webui.sh --a1111-dir /path/to/stable-diffusion-webui --listen
  ```
- **Standalone Setup**:
  Place your `.safetensors` / `.pth` weights in the local `models/` directory created on first run:
  ```text
  models/
  ├── Stable-diffusion/   # SDXL checkpoints (.safetensors)
  ├── VAE/                # Optional external VAEs
  ├── Lora/               # SDXL LoRA weights (.safetensors)
  ├── SwinIR/             # SwinIR_4x.v2.pth, SwinIR_4x.pth, etc.
  └── RealESRGAN/         # RealESRGAN_x4plus.pth, etc.
  ```

### 3. CLI Options

| Flag | Description |
| :--- | :--- |
| `--listen` | Bind to `0.0.0.0` for LAN / mobile access |
| `--host <addr>` | Bind to a specific host interface (default: `127.0.0.1`) |
| `--port <port>` | HTTP port (default: `7860`) |
| `--a1111-dir <path>` | Share `models/`, `embeddings/`, and legacy `outputs/` from an existing A1111 root |
| `--models-dir <path>` | Custom `models/` root directory |
| `--embeddings-dir <path>` | Custom textual inversion `embeddings/` directory |
| `--outputs-dir <path>` | Custom directory for generated images (default: `./outputs`) |
| `--ckpt <filename>` | Initial SDXL checkpoint filename to load |
| `--no-preload` | Lazy-load the checkpoint on first generation instead of startup |

### 4. Docker

```bash
docker build -t sdwebui-ng .
docker run --gpus all -p 7860:7860 \
  -v /path/to/models:/app/models \
  -v /path/to/outputs:/app/outputs \
  sdwebui-ng
```

---

## Acceleration Presets

Switch unified presets at runtime from the left sidebar or Settings without restarting (hardware-specific features such as `1×32 MXFP8`, `FP8`, `SageAttention INT8`, and L2 pinning adapt automatically to your GPU architecture):

- **`Triton + CUDAGraph, Fast` (Default)**: Full-precision zero-approximation execution (`cuDNN/SDPA` + custom Triton fused kernels + shared-pool `CUDAGraph` + L2 cache persistence where supported).
- **`+ INT8 & Hires MXFP8, Fast+`** *(shown as `+ INT8 & Hires FP8, Fast+` on RTX 40-series, `+ INT8 Attn & LateCFG, Fast+` on RTX 30-series / A4000)*: Zero-skip flagship quality tier combining `SageAttention-2 INT8` (`sm_80+`), `Late-CFG` (`68%` low-sigma tail delta reuse), and hardware `1×32 MXFP8` / `FP8` linears exclusively on Hires.fix & high-resolution refinement passes while keeping base passes in `FP16` to lock composition.
- **`+ DeepCache (1:1), Turbo`**: Composition-locked fast daily tier adding conservative post-framing `1:1` (`1` full : `1` cached) `DeepCache` while preserving `FP16` base framing so compositions align closely with `Fast+`.
- **`Full MXFP8 + DC 1:2, Turbo+`** *(shown as `Full FP8 + DC 1:2, Turbo+` on RTX 40-series, `+ DeepCache (1:2), Turbo+` on pre-Ada GPUs)*: Maximum-throughput batch exploration tier combining full-trajectory `1×32 MXFP8` / `FP8` linears with aggressive `1:2` (`1` full : `2` cached) `DeepCache` for rapid multi-image seed discovery.
- **`Eager, Slow`**: Unfused native PyTorch op-by-op eager execution for baseline benchmarking and debugging.

---

## Frontend Development (Optional)

Prebuilt frontend assets are already bundled in `sdwebui_ng/static/`. Only needed if modifying the React UI under `web/`:

```bash
cd web
npm install
npm run dev      # Vite dev server proxying /api and /sdapi to 127.0.0.1:7860
npm run build    # Compiles production bundle into ../sdwebui_ng/static/
```

---

## License

Released under the [MIT License](LICENSE).
