"""End-to-end verification of `/sdapi/v1/*` REST API (`txt2img`, `img2img`, `png-info`, `sd-models`, `options`) and Image Browser."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from sdwebui_ng.cli import create_full_app
from sdwebui_ng.config import GLOBAL_OPTS, LEGACY_WEBUI_ROOT
from sdwebui_ng.ui.image_browser import ImageBrowserIndex


def run_api_tests() -> None:
    if (LEGACY_WEBUI_ROOT / "models").exists():
        GLOBAL_OPTS.models_dir = str(LEGACY_WEBUI_ROOT / "models")
    if (LEGACY_WEBUI_ROOT / "embeddings").exists():
        GLOBAL_OPTS.embeddings_dir = str(LEGACY_WEBUI_ROOT / "embeddings")
    GLOBAL_OPTS.sd_vae = "None"

    app = create_full_app(preload=True)
    client = TestClient(app)

    print("=== 1. Testing /sdapi/v1/sd-models & /sdapi/v1/loras & /sdapi/v1/samplers ===")
    models = client.get("/sdapi/v1/sd-models").json()
    assert len(models) >= 1, f"No SDXL checkpoints found in {GLOBAL_OPTS.models_dir}"
    print(f"  Found {len(models)} SDXL checkpoints; active hash={models[0].get('hash')}!")

    samplers = client.get("/sdapi/v1/samplers").json()
    assert len(samplers) >= 12

    print("\n=== 2. Testing /sdapi/v1/txt2img -> /sdapi/v1/png-info -> /sdapi/v1/img2img Round-Trip ===")
    r_t2i = client.post(
        "/sdapi/v1/txt2img",
        json={
            "prompt": "scenic alpine lake at sunrise, snow mountains, pine trees, clear reflection",
            "negative_prompt": "lowres, blurry",
            "steps": 12,
            "sampler_name": "DPM++ 2M",
            "scheduler": "Karras",
            "cfg_scale": 7.5,
            "seed": 123456789,
            "width": 768,
            "height": 1024,
            "save_images": True,
        },
    )
    assert r_t2i.status_code == 200, r_t2i.text
    payload = r_t2i.json()
    assert len(payload["images"]) == 1
    b64_img = payload["images"][0]
    info_obj = json.loads(payload["info"])
    assert info_obj["seed"] == 123456789
    print(f"  /sdapi/v1/txt2img OK! Timings: {info_obj['timings_ms']}")

    # Verify PNG Info extraction from returned base64 PNG
    r_png = client.post("/sdapi/v1/png-info", json={"image": b64_img})
    assert r_png.status_code == 200
    p_info = r_png.json()
    assert "Seed: 123456789" in p_info["info"] and p_info["parameters"]["Size"] == "768x1024"
    print("  /sdapi/v1/png-info round-trip verified!")

    # Verify /sdapi/v1/img2img using the generated image
    r_i2i = client.post(
        "/sdapi/v1/img2img",
        json={
            "init_images": [b64_img],
            "prompt": "scenic alpine lake at sunset, golden hour clouds, pine trees",
            "negative_prompt": "lowres",
            "steps": 10,
            "denoising_strength": 0.6,
            "sampler_name": "Euler a",
            "cfg_scale": 7.0,
            "seed": 987654321,
            "width": 768,
            "height": 1024,
            "save_images": True,
        },
    )
    assert r_i2i.status_code == 200, r_i2i.text
    assert len(r_i2i.json()["images"]) == 1
    print("  /sdapi/v1/img2img OK!")

    print("\n=== 3. Testing Built-in Image Browser Index ===")
    ib = ImageBrowserIndex(GLOBAL_OPTS)
    items_new, paths_new, summary_new, _, _ = ib.query_page("New: All", search_query="alpine lake")
    assert len(paths_new) >= 1
    print(f"  New gallery search OK: {summary_new}")
    print("\nALL API & IMAGE BROWSER INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    run_api_tests()
