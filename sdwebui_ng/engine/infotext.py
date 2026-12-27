"""Bidirectional A1111 PNG Info (`parameters`) Parser & Formatter."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from PIL import Image, PngImagePlugin


_RE_PARAM_CODE = r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)'
_RE_PARAM = re.compile(_RE_PARAM_CODE)
_CORE_PARAM_KEYS = {
    "Steps",
    "Sampler",
    "Schedule type",
    "CFG scale",
    "CFG rescale",
    "Seed",
    "Size",
    "Model",
    "Model hash",
    "Clip skip",
    "Denoising strength",
    "Hires upscale",
    "Hires upscaler",
    "Hires steps",
    "Hires resize",
    "RNG",
}


def unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return text


def quote_if_needed(val: Any) -> str:
    s = str(val)
    if "," in s or "\n" in s or '"' in s:
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def has_generation_parameters(x: str) -> bool:
    """Returns True if text contains recognizable A1111 parameter fields or Negative prompt."""
    if not x or not x.strip():
        return False
    if re.search(r"(?:^|\n|\s)Negative prompt:\s*", x, re.IGNORECASE):
        return True
    for k, _ in _RE_PARAM.findall(x):
        if k.strip() in _CORE_PARAM_KEYS:
            return True
    return False


def parse_generation_parameters(x: str) -> dict[str, Any]:
    """
    Robust A1111 / Civitai / Multi-line `parse_generation_parameters`.
    Handles:
      - Classic 3-block A1111 infotext
      - Multi-line wrapped parameter blocks (ending in Version / Lora hashes / ADetailer / etc.)
      - Single-line flattened copy-pastes ("... Negative prompt: ... Steps: 25, ...")
      - Partial parameter snippets ("Steps: 30, CFG scale: 7, Seed: 42")
    """
    res: dict[str, Any] = {}
    if not x or not x.strip():
        return res

    text = x.replace("\r\n", "\n").replace("\r", "\n").strip()

    # 1. Locate parameter metadata block:
    # Prefer explicit `Steps: <num>` anchor (standard start of A1111 metadata block, even if wrapped over many lines)
    param_text = ""
    body_text = text
    m_steps = re.search(r"(?:^|\n|(?<=\s))(Steps:\s*\d+\b[\s\S]*)$", text)
    if m_steps:
        param_text = m_steps.group(1).strip()
        body_text = text[: m_steps.start()].strip()
    else:
        # Fallback: peel trailing lines that consist of `Key: Value` metadata pairs
        lines = text.split("\n")
        trailing_params: list[str] = []
        while lines:
            cand = lines[-1].strip()
            if not cand:
                lines.pop()
                continue
            if cand.lower().startswith("negative prompt:"):
                break
            pairs = _RE_PARAM.findall(cand)
            first_key_match = re.match(r"^\s*([A-Z][\w \-/]{1,32}):\s*\S+", cand)
            if pairs and first_key_match:
                trailing_params.append(lines.pop().strip())
            else:
                break
        if trailing_params:
            joined = ", ".join(reversed(trailing_params))
            found_keys = {k.strip() for k, _ in _RE_PARAM.findall(joined)}
            if found_keys & _CORE_PARAM_KEYS:
                param_text = joined
                body_text = "\n".join(lines).strip()

    # Collapse line-wraps inside parameter block into comma-separated list while keeping quoted strings intact
    if param_text:
        norm_lines = [ln.strip().rstrip(",") for ln in param_text.split("\n") if ln.strip()]
        param_text = ", ".join(norm_lines)

    # 2. Split Prompt and Negative prompt from body_text (supports multi-line AND flattened single-line)
    prompt = ""
    negative_prompt = ""
    m_neg = re.search(r"(?:^|\n|\s+)Negative prompt:\s*", body_text, re.IGNORECASE)
    if m_neg:
        prompt = body_text[: m_neg.start()].strip()
        negative_prompt = body_text[m_neg.end() :].strip()
    else:
        prompt = body_text.strip()

    # Strip optional leading "Prompt:" label copied from web cards
    prompt = re.sub(r"^Prompt:\s*", "", prompt, flags=re.IGNORECASE).strip()

    if prompt or not param_text:
        res["Prompt"] = prompt
    if negative_prompt or m_neg is not None:
        res["Negative prompt"] = negative_prompt

    # 3. Extract all key-value parameters
    for k, v in _RE_PARAM.findall(param_text):
        k = k.strip()
        v = unquote(v.strip())
        if k == "Size" and "x" in v:
            w_s, h_s = v.split("x", 1)
            try:
                res["Size-1"] = int(w_s.strip())
                res["Size-2"] = int(h_s.strip())
                res["Size"] = v
            except ValueError:
                pass
        elif k == "Hires resize" and "x" in v:
            w_s, h_s = v.split("x", 1)
            try:
                res["Hires resize-1"] = int(w_s.strip())
                res["Hires resize-2"] = int(h_s.strip())
            except ValueError:
                pass
        elif k in ("Steps", "Seed", "Clip skip", "Hires steps", "ENSD", "Variation seed"):
            try:
                res[k] = int(float(v))
            except ValueError:
                res[k] = v
        elif k in ("CFG scale", "CFG rescale", "Denoising strength", "Hires upscale", "Variation seed strength", "Eta"):
            try:
                res[k] = float(v)
            except ValueError:
                res[k] = v
        else:
            res[k] = v

    # Compatibility with legacy A1111 / Civitai / ComfyUI sampler & scheduler aliases
    if "Sampler" in res:
        sampler = str(res["Sampler"]).strip()
        if "Schedule type" not in res:
            for sched_suffix in (
                "Align Your Steps",
                "SGM Uniform",
                "KL Optimal",
                "Polyexponential",
                "Exponential",
                "Karras",
                "Uniform",
                "GITS",
                "Beta",
            ):
                if sampler.endswith(" " + sched_suffix):
                    sampler = sampler[: -(len(sched_suffix) + 1)].strip()
                    res["Sampler"] = sampler
                    res["Schedule type"] = sched_suffix
                    break
        if sampler.lower() in ("unipc", "uni_pc", "uni_pc_bh2"):
            res["Sampler"] = "UniPC"

    if "Schedule type" in res:
        st_low = str(res["Schedule type"]).strip().lower()
        sched_aliases = {
            "ays": "Align Your Steps",
            "align_your_steps": "Align Your Steps",
            "alignyoursteps": "Align Your Steps",
            "gits": "GITS",
            "sgm_uniform": "SGM Uniform",
            "sgmuniform": "SGM Uniform",
            "kl_optimal": "KL Optimal",
            "beta": "Beta",
        }
        if st_low in sched_aliases:
            res["Schedule type"] = sched_aliases[st_low]

    return res


def format_infotext(
    prompt: str,
    negative_prompt: str,
    steps: int,
    sampler_name: str,
    scheduler_label: str,
    cfg_scale: float,
    seed: int,
    width: int,
    height: int,
    model_name: str,
    model_hash: str,
    clip_skip: int = 2,
    cfg_rescale: float = 0.0,
    denoising_strength: float | None = None,
    enable_hr: bool = False,
    hr_scale: float | None = None,
    hr_upscaler: str | None = None,
    hr_second_pass_steps: int = 0,
    hr_resize_x: int = 0,
    hr_resize_y: int = 0,
    vae_name: str | None = None,
    vae_hash: str | None = None,
    lora_hashes: dict[str, str] | None = None,
    rng_source: str | None = None,
    version: str = "sdwebui-ng-v0.2.0",
) -> str:
    """Formats A1111-identical PNG `parameters` string."""

    def fmt_num(v: float) -> str:
        return str(int(v)) if float(v).is_integer() and v >= 1 and v != denoising_strength else f"{v:g}"

    params: list[tuple[str, Any]] = [
        ("Steps", int(steps)),
        ("Sampler", sampler_name),
        ("Schedule type", scheduler_label),
        ("CFG scale", fmt_num(cfg_scale)),
    ]
    if cfg_rescale and float(cfg_rescale) > 1e-4:
        params.append(("CFG rescale", f"{float(cfg_rescale):g}"))
    params.extend(
        [
            ("Seed", int(seed)),
            ("Size", f"{int(width)}x{int(height)}"),
            ("Model hash", model_hash),
            ("Model", model_name),
        ]
    )
    if vae_hash and vae_name and vae_name != "None":
        params.append(("VAE hash", vae_hash))
        params.append(("VAE", vae_name))
    if denoising_strength is not None:
        params.append(("Denoising strength", f"{denoising_strength:g}"))
    if clip_skip and int(clip_skip) > 1:
        params.append(("Clip skip", int(clip_skip)))
    if rng_source and rng_source.upper() != "GPU":
        params.append(("RNG", rng_source.upper()))
    if enable_hr:
        if hr_resize_x > 0 or hr_resize_y > 0:
            params.append(("Hires resize", f"{int(hr_resize_x)}x{int(hr_resize_y)}"))
        elif hr_scale is not None:
            params.append(("Hires upscale", f"{hr_scale:g}"))
        if hr_second_pass_steps and int(hr_second_pass_steps) > 0:
            params.append(("Hires steps", int(hr_second_pass_steps)))
        if hr_upscaler:
            params.append(("Hires upscaler", hr_upscaler))
    if lora_hashes:
        lh_str = ", ".join(f"{k}: {v}" for k, v in lora_hashes.items() if v)
        if lh_str:
            params.append(("Lora hashes", lh_str))
    params.append(("Version", version))

    param_line = ", ".join(f"{k}: {quote_if_needed(v)}" for k, v in params if v is not None and v != "")
    neg_line = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""
    return f"{prompt}{neg_line}\n{param_line}".strip()


def read_png_parameters(image_or_path: Image.Image | str | Path) -> str:
    im = Image.open(image_or_path) if isinstance(image_or_path, (str, Path)) else image_or_path
    info = im.info or {}
    if "parameters" in info:
        return str(info["parameters"])
    if "Comment" in info:
        return str(info["Comment"])
    return ""


def save_image_fast_with_pnginfo(
    image: Image.Image,
    output_path: Path,
    infotext: str | None = None,
    img_format: str = "png",
) -> Path:
    """Fast multi-level PNG writer (compress_level=1 cuts 250ms single-core zlib down to ~25ms!)."""
    output_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    fmt = img_format.lower()
    if fmt == "png":
        pnginfo = PngImagePlugin.PngInfo()
        if infotext:
            pnginfo.add_text("parameters", infotext)
        image.save(output_path, format="PNG", pnginfo=pnginfo, compress_level=1)
    elif fmt in ("jpg", "jpeg"):
        image.save(output_path, format="JPEG", quality=92)
    elif fmt == "webp":
        image.save(output_path, format="WEBP", quality=92)
    else:
        image.save(output_path)
    return output_path
