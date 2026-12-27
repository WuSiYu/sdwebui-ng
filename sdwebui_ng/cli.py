"""CLI Entrypoint launching FastAPI (`/sdapi/v1/*` + `/api/studio/*`) & React Antigravity WebUI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import torch
import uvicorn

from sdwebui_ng.api import mount_sdapi, mount_studio_api
from sdwebui_ng.config import GLOBAL_OPTS
from sdwebui_ng.engine import get_pipeline
from sdwebui_ng.hardware import get_hardware_profile

STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="sdwebui-ng: Modernized High-Performance SDXL WebUI")
    parser.add_argument("--host", "--listen-host", default="127.0.0.1", help="Host address to bind (use 0.0.0.0 for --listen)")
    parser.add_argument("--listen", action="store_true", help="Bind to 0.0.0.0 for LAN access (A1111 compatible flag)")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port (default: 7860)")
    parser.add_argument("--a1111-dir", type=str, default=None, help="Existing stable-diffusion-webui root for zero-copy models/outputs sharing")
    parser.add_argument("--models-dir", type=str, default=None, help="Path to models/ directory")
    parser.add_argument("--embeddings-dir", type=str, default=None, help="Path to embeddings/ directory")
    parser.add_argument("--outputs-dir", type=str, default=None, help="Path to outputs/ directory")
    parser.add_argument("--ckpt", type=str, default=None, help="Initial SDXL checkpoint filename")
    parser.add_argument("--no-preload", action="store_true", help="Lazy-load checkpoint on first generation instead of startup")
    return parser


def create_full_app(preload: bool = True) -> FastAPI:
    hw = get_hardware_profile()
    if hw.has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        wsl_tag = " [WSL2]" if hw.is_wsl else ""
        fp8_mode = "MXFP8" if hw.supports_mxfp8 else str(hw.supports_fp8_linear)
        print(
            f"[sdwebui-ng] GPU: {hw.device_name}{wsl_tag} ({hw.arch_family} {hw.cc_tag}, "
            f"{hw.vram_total_gb}GB VRAM, {hw.l2_cache_mb}MB L2, {hw.sm_count} SMs) | "
            f"BF16={hw.supports_bf16} Triton={hw.supports_triton_ops} SageINT8={hw.supports_sage_int8} "
            f"FP8={fp8_mode} L2Pin={hw.supports_l2_persistence}"
        )
        if hw.triton_disabled_reason:
            print(
                f"[sdwebui-ng] Warning: Triton fused kernels disabled ({hw.triton_disabled_reason}); "
                "falling back to PyTorch eager ops. Install toolchain for full speed: sudo apt install -y gcc python3-dev"
            )

    pipe = get_pipeline()
    if preload:
        try:
            b = pipe.ensure_loaded()
            print(f"[sdwebui-ng] Preloaded {b.model_name} [{b.shorthash}] onto GPU in {b.load_time_sec:.2f}s")
        except Exception as exc:
            print(f"[sdwebui-ng] Warning: startup preload skipped ({exc})")

    app = FastAPI(title="sdwebui-ng", version="0.2.0")
    mount_sdapi(app, pipe)
    mount_studio_api(app, pipe)

    assets_dir = STATIC_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static-assets")

    @app.get("/", include_in_schema=False)
    async def serve_spa_index():
        idx_file = STATIC_DIR / "index.html"
        if idx_file.is_file():
            return FileResponse(idx_file, headers={"Cache-Control": "no-cache"})
        return HTMLResponse("<h3>sdwebui-ng frontend bundle not built yet. Run `npm run build` in `web/`.</h3>", status_code=503)

    return app


def _configure_quiet_http_logging() -> None:
    """Suppresses noisy Uvicorn/HTTPX request logs so terminal stays clean for tqdm step bars."""
    for logger_name in ("uvicorn.access", "httpx", "httpcore", "multipart"):
        lg = logging.getLogger(logger_name)
        lg.setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").disabled = True


def main() -> None:
    _configure_quiet_http_logging()
    args = build_arg_parser().parse_args()
    if args.a1111_dir:
        a1111_root = Path(args.a1111_dir).expanduser().resolve()
        GLOBAL_OPTS._explicit_a1111_dir = True
        if (a1111_root / "models").is_dir():
            GLOBAL_OPTS.legacy_models_dir = str(a1111_root / "models")
        if (a1111_root / "embeddings").is_dir():
            GLOBAL_OPTS.legacy_embeddings_dir = str(a1111_root / "embeddings")
        if (a1111_root / "outputs").is_dir():
            GLOBAL_OPTS.legacy_outputs_dir = str(a1111_root / "outputs")
    if args.models_dir:
        GLOBAL_OPTS.models_dir = args.models_dir
    if args.embeddings_dir:
        GLOBAL_OPTS.embeddings_dir = args.embeddings_dir
    if args.outputs_dir:
        GLOBAL_OPTS.outputs_dir = args.outputs_dir
    if args.ckpt:
        GLOBAL_OPTS.sd_model_checkpoint = args.ckpt
    GLOBAL_OPTS.ensure_local_dirs()

    host = "0.0.0.0" if args.listen else args.host
    app = create_full_app(preload=not args.no_preload)
    print(f"[sdwebui-ng] WebUI & /sdapi/v1/* listening on http://{host}:{args.port}")
    uvicorn.run(app, host=host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
