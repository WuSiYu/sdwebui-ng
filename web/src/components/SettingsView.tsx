import React, { useEffect, useRef, useState } from "react";
import { Check, Loader2, SlidersHorizontal, Zap } from "lucide-react";
import { useI18n } from "../i18n";
import type { PresetSpec } from "../types";

export function getEnginePresetLabel(presetId: string, fallback?: string): string {
  switch (presetId) {
    case "exact_fast":
      return "Triton + CUDAGraph, Fast";
    case "sage_fast":
      return "INT8 Attn + LateCFG, Turbo";
    case "blackwell_turbo":
      return "DeepCache + FP8, Ultra";
    case "reference_eager":
      return "Eager, Slow";
    default:
      return fallback || presetId;
  }
}

export function getEnginePresetDescription(
  presetId: string,
  t: (zh: string, en: string) => string,
  compact = false
): string {
  switch (presetId) {
    case "exact_fast":
      return compact
        ? t(
            "全精度加速默认 · 不做量化与跳步近似，显著提速",
            "Default full-precision · Fused kernels & static CUDAGraph"
          )
        : t(
            "全精度加速默认 · 不做量化与跳步近似，靠算子融合与静态图显著提速",
            "Default full-precision · No quantization or step skipping; major speedup via fused kernels & CUDAGraph"
          );
    case "sage_fast":
      return compact
        ? t(
            "量化加速高吞吐 · INT8 注意力与尾步引导复用，大图更快",
            "Quantized high throughput · INT8 attention & tail CFG reuse"
          )
        : t(
            "量化加速高吞吐 · 启用 INT8 注意力与尾步引导复用，高分辨率提速明显，画质接近全精度",
            "Quantized high throughput · INT8 attention & tail CFG reuse; faster at high res with near-identical quality"
          );
    case "blackwell_turbo":
      return compact
        ? t(
            "极限速度优先 · 叠加中段隔步特征缓存与 FP8",
            "Maximum speed · Alternating DeepCache & FP8 linears"
          )
        : t(
            "极限速度优先 · 叠加中段隔步特征缓存与 FP8，牺牲少量局部细节换取最高吞吐",
            "Maximum speed · Adds alternating DeepCache feature reuse & FP8 linears with minor detail trade-offs"
          );
    case "reference_eager":
      return compact
        ? t(
            "未融合原生基线 · 纯 PyTorch 逐算子顺序执行（最慢）",
            "Unfused native baseline · Pure PyTorch eager execution"
          )
        : t(
            "未融合原生基线 · 纯 PyTorch 逐算子顺序执行，贴近传统原版浮点累加路径（最慢）",
            "Unfused native baseline · Pure PyTorch op-by-op eager execution for baseline comparison (slowest)"
          );
    default:
      return t("按下方手动调整的开关组合运行", "Running with manual switch combination");
  }
}

export function detectEnginePresetId(d: Record<string, any>): string {
  const t = Boolean(d.use_triton_kernels);
  const cg = Boolean(d.use_cudagraph);
  const vcg = Boolean(d.use_vae_cudagraph);
  const l2 = Boolean(d.use_l2_persistence);
  const attn = String(d.attention_backend || "cudnn_sdpa");
  const lcfg = Boolean(d.enable_late_cfg_cache);
  const dc = Boolean(d.enable_deepcache);
  const fp8 = Boolean(d.enable_fp8_linear);

  if (t && cg && vcg && l2 && attn === "cudnn_sdpa" && !lcfg && !dc && !fp8) {
    return "exact_fast";
  }
  if (t && cg && vcg && l2 && attn === "sage_int8" && lcfg && !dc && !fp8) {
    return "sage_fast";
  }
  if (t && cg && vcg && l2 && attn === "sage_int8" && lcfg && dc && fp8) {
    return "blackwell_turbo";
  }
  if (!t && !cg && !vcg && !l2 && attn === "cudnn_sdpa" && !lcfg && !dc && !fp8) {
    return "reference_eager";
  }
  return "custom";
}

export function getEnginePresetPatch(presetId: string): Record<string, any> | null {
  if (presetId === "exact_fast") {
    return {
      use_triton_kernels: true,
      use_cudagraph: true,
      use_vae_cudagraph: true,
      use_l2_persistence: true,
      attention_backend: "cudnn_sdpa",
      enable_late_cfg_cache: false,
      enable_deepcache: false,
      enable_fp8_linear: false,
    };
  }
  if (presetId === "sage_fast") {
    return {
      use_triton_kernels: true,
      use_cudagraph: true,
      use_vae_cudagraph: true,
      use_l2_persistence: true,
      attention_backend: "sage_int8",
      enable_late_cfg_cache: true,
      enable_deepcache: false,
      enable_fp8_linear: false,
    };
  }
  if (presetId === "blackwell_turbo") {
    return {
      use_triton_kernels: true,
      use_cudagraph: true,
      use_vae_cudagraph: true,
      use_l2_persistence: true,
      attention_backend: "sage_int8",
      enable_late_cfg_cache: true,
      enable_deepcache: true,
      enable_fp8_linear: true,
    };
  }
  if (presetId === "reference_eager") {
    return {
      use_triton_kernels: false,
      use_cudagraph: false,
      use_vae_cudagraph: false,
      use_l2_persistence: false,
      attention_backend: "cudnn_sdpa",
      enable_late_cfg_cache: false,
      enable_deepcache: false,
      enable_fp8_linear: false,
    };
  }
  return null;
}

export function detectRngPresetId(d: Record<string, any>): "cross_gpu" | "a1111_legacy" | "custom" {
  const rng = String(d.randn_source || "NV").toUpperCase();
  const emp = String(d.emphasis || "Original");
  const ensd = Number(d.eta_noise_seed_delta ?? 0);
  const pad = Boolean(d.pad_cond_uncond);
  const sgm = Boolean(d.sgm_noise_multiplier);
  const clSkip = Boolean(d.sdxl_clip_l_skip);

  if (emp === "Original" && ensd === 0 && !pad && !sgm && !clSkip) {
    if (rng === "NV") return "cross_gpu";
    if (rng === "GPU") return "a1111_legacy";
  }
  return "custom";
}

export function getRngPresetPatch(presetId: "cross_gpu" | "a1111_legacy"): Record<string, any> {
  return {
    randn_source: presetId === "cross_gpu" ? "NV" : "GPU",
    emphasis: "Original",
    eta_noise_seed_delta: 0,
    pad_cond_uncond: false,
    sgm_noise_multiplier: false,
    sdxl_clip_l_skip: false,
  };
}

type CardSection = "engine" | "rng";
type SaveBadgeState = "idle" | "saving" | "saved";

interface SettingsViewProps {
  options: Record<string, any>;
  presets: PresetSpec[];
  onSave: (updates: Record<string, any>) => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({ options, presets, onSave }) => {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Record<string, any>>(() => ({ ...options }));
  const [cardSave, setCardSave] = useState<Record<CardSection, SaveBadgeState>>({
    engine: "idle",
    rng: "idle",
  });

  const inFlightRef = useRef<Record<CardSection, number>>({ engine: 0, rng: 0 });
  const badgeTimerRef = useRef<Record<CardSection, number | null>>({ engine: null, rng: null });
  const ensdDebounceRef = useRef<number | null>(null);
  const pendingEnsdRef = useRef<number | null>(null);
  const onSaveRef = useRef(onSave);
  onSaveRef.current = onSave;

  useEffect(() => {
    if (
      inFlightRef.current.engine === 0 &&
      inFlightRef.current.rng === 0 &&
      pendingEnsdRef.current === null
    ) {
      setDraft({ ...options });
    }
  }, [options]);

  const commitPatch = async (patch: Record<string, any>, section: CardSection) => {
    if (badgeTimerRef.current[section] !== null) {
      window.clearTimeout(badgeTimerRef.current[section]!);
      badgeTimerRef.current[section] = null;
    }
    inFlightRef.current[section] += 1;
    setCardSave((prev) => ({ ...prev, [section]: "saving" }));
    try {
      await onSaveRef.current(patch);
      inFlightRef.current[section] = Math.max(0, inFlightRef.current[section] - 1);
      if (inFlightRef.current[section] === 0) {
        setCardSave((prev) => ({ ...prev, [section]: "saved" }));
        badgeTimerRef.current[section] = window.setTimeout(() => {
          setCardSave((prev) => ({ ...prev, [section]: "idle" }));
          badgeTimerRef.current[section] = null;
        }, 1600);
      }
    } catch {
      inFlightRef.current[section] = Math.max(0, inFlightRef.current[section] - 1);
      if (inFlightRef.current[section] === 0) {
        setCardSave((prev) => ({ ...prev, [section]: "idle" }));
      }
    }
  };

  const applyImmediatePatch = (patch: Record<string, any>, section: CardSection) => {
    if ("eta_noise_seed_delta" in patch && ensdDebounceRef.current !== null) {
      window.clearTimeout(ensdDebounceRef.current);
      ensdDebounceRef.current = null;
      pendingEnsdRef.current = null;
    }
    setDraft((prev) => ({ ...prev, ...patch }));
    void commitPatch(patch, section);
  };

  const flushPendingEnsd = () => {
    if (ensdDebounceRef.current !== null) {
      window.clearTimeout(ensdDebounceRef.current);
      ensdDebounceRef.current = null;
    }
    if (pendingEnsdRef.current !== null) {
      const val = pendingEnsdRef.current;
      pendingEnsdRef.current = null;
      void commitPatch({ eta_noise_seed_delta: val }, "rng");
    }
  };

  useEffect(() => {
    return () => {
      for (const sec of ["engine", "rng"] as const) {
        if (badgeTimerRef.current[sec] !== null) {
          window.clearTimeout(badgeTimerRef.current[sec]!);
        }
      }
      if (ensdDebounceRef.current !== null) {
        window.clearTimeout(ensdDebounceRef.current);
        ensdDebounceRef.current = null;
      }
      if (pendingEnsdRef.current !== null) {
        const val = pendingEnsdRef.current;
        pendingEnsdRef.current = null;
        void onSaveRef.current({ eta_noise_seed_delta: val });
      }
    };
  }, []);

  const handleEnsdChange = (raw: string) => {
    const num = raw.trim() === "" ? 0 : Math.max(0, Math.trunc(Number(raw) || 0));
    setDraft((p) => ({ ...p, eta_noise_seed_delta: num }));
    pendingEnsdRef.current = num;
    if (ensdDebounceRef.current !== null) {
      window.clearTimeout(ensdDebounceRef.current);
    }
    ensdDebounceRef.current = window.setTimeout(() => {
      ensdDebounceRef.current = null;
      if (pendingEnsdRef.current !== null) {
        const val = pendingEnsdRef.current;
        pendingEnsdRef.current = null;
        void commitPatch({ eta_noise_seed_delta: val }, "rng");
      }
    }, 450);
  };

  const activeEnginePreset = detectEnginePresetId(draft);
  const activeRngPreset = detectRngPresetId(draft);

  const toggle = (k: string, section: CardSection) => {
    const nextVal = !Boolean(draft[k]);
    applyImmediatePatch({ [k]: nextVal }, section);
  };

  const renderCardSaveBadge = (state: SaveBadgeState) => {
    if (state === "saving") {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#eef4ff] dark:bg-blue-500/15 text-[11px] text-[#1a73e8] dark:text-blue-300 font-medium">
          <Loader2 className="w-3 h-3 animate-spin" />
          <span>{t("保存中...", "Saving...")}</span>
        </span>
      );
    }
    if (state === "saved") {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/10 text-[11px] text-emerald-600 dark:text-emerald-400 font-medium">
          <Check className="w-3 h-3" />
          <span>{t("已保存", "Saved")}</span>
        </span>
      );
    }
    return null;
  };

  const engineToggleItems: { key: string; title: string; desc: string }[] = [
    {
      key: "use_triton_kernels",
      title: t("Triton 融合算子", "Custom Triton Fused Kernels"),
      desc: t(
        "使用 Triton 重写的融合算子，将 GroupNorm+SiLU、Add+LayerNorm、GEGLU 等合并为寄存器内连续计算与单次显存读写，大幅削减显存带宽往返；中大幅提速（高分辨率收益更明显）。",
        "Rewritten Triton fused kernels combining GroupNorm+SiLU, Add+LayerNorm, and GEGLU into single-pass register compute to cut VRAM round-trips; medium-to-large speedup (stronger at high res)."
      ),
    },
    {
      key: "use_cudagraph",
      title: "UNet CUDAGraph",
      desc: t(
        "将单步 UNet 数百次内核启动录制成单张静态 CUDA 图直接重放，消除 Python 与驱动调度开销；中大幅提速（中低分辨率单步收益最大，需驻留显存池，16GB 卡超大图自动回退）。",
        "Captures hundreds of per-step UNet kernel launches into a single static CUDA graph replay to eliminate Python/driver overhead; medium-to-large speedup (auto-falls back on ultra-large res for 16GB GPUs)."
      ),
    },
    {
      key: "use_vae_cudagraph",
      title: "VAE CUDAGraph",
      desc: t(
        "将末尾 VAE 解码阶段录制为静态 CUDA 图以减少解码期内核发射延迟；仅对出图解码阶段小幅提速（显存小于 22GB 的显卡自动禁用以防挤占显存）。",
        "Captures final VAE decoding into a static CUDA graph to reduce kernel launch latency; small speedup during final image decode only (auto-disabled below 22GB VRAM)."
      ),
    },
    {
      key: "use_l2_persistence",
      title: t("L2 Cache 持久化驻留", "L2 Cache Persistence Pinning"),
      desc: t(
        "在大二级缓存显卡（如 4090 / 5090）上将高频读取的文本条件与时间步特征驻留于 L2 缓存，减少显存重复读取；微幅至小幅提速（小 L2 显卡自动跳过）。",
        "Pins hot cross-attention KV and timestep embeddings in L2 cache on large-L2 GPUs (e.g. RTX 4090/5090) to cut HBM traffic; micro-to-small speedup (auto-skipped on smaller L2 GPUs)."
      ),
    },
    {
      key: "enable_tiled_vae",
      title: t("大图自动分块 Tiled VAE", "Seamless Tiled VAE"),
      desc: t(
        "超高分辨率（如 Hires 放大后）编解码时自动切为带重叠羽化的局部块逐块处理；防爆显存保护项（略微增加解码耗时，换取大图显存峰值大幅降低）。",
        "Splits ultra-high-res images into feathered overlapping tiles during VAE encode/decode; VRAM protection feature (slightly slower decode in exchange for drastically lower peak VRAM)."
      ),
    },
    {
      key: "enable_late_cfg_cache",
      title: t("Late-CFG 缓存", "Late-CFG Tail Delta Cache"),
      desc: t(
        "采样尾段（最后约 22% 低噪声步）构图已稳定，直接复用上一步正负向引导差值以省去一半分支计算；小至中幅提速（肉眼几乎无损）。",
        "Reuses the previous CFG guidance delta during the final ~22% low-noise steps to skip the unconditional branch; small-to-medium speedup (visually near-lossless)."
      ),
    },
    {
      key: "enable_deepcache",
      title: t("DeepCache 缓存", "DeepCache Feature Reuse"),
      desc: t(
        "采样中段隔步跳过 UNet 深层高通道模块，仅重算浅层高频纹理并复用上一步深层特征；大幅提速（画面高频细节与局部结构会有轻微变化）。",
        "Skips deep UNet blocks on alternating middle steps by reusing cached semantic features while recomputing shallow high-res layers; large speedup (minor fine-detail/structure shift)."
      ),
    },
    {
      key: "enable_fp8_linear",
      title: t("FP8 Transformer 线性层", "FP8 Transformer Linears"),
      desc: t(
        "调用 40 / 50 系显卡硬件 FP8 Tensor Core 执行注意力投影与 FFN 大矩阵乘；中幅提速（仅 Ada / Blackwell 架构生效，存在极轻微量化差异）。",
        "Executes Transformer attention & FFN matrix multiplications on hardware FP8 Tensor Cores; medium speedup (Ada/Blackwell 40/50-series only, negligible quantization variance)."
      ),
    },
    {
      key: "show_tqdm",
      title: t("终端显示进度条", "Terminal tqdm Progress Bar"),
      desc: t(
        "在服务端命令行实时输出 tqdm 采样步数进度条；不影响推理速度。",
        "Prints live tqdm step progress bars in the server terminal; no effect on inference speed."
      ),
    },
  ];

  return (
    <div className="max-w-4xl mx-auto space-y-6 pb-12 text-xs">
      {/* ==================== CARD 1: INFERENCE ACCELERATION ==================== */}
      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <div className="flex items-center justify-between gap-2 min-h-6">
          <h2 className="text-sm font-semibold text-gray-900 dark:text-white inline-flex items-center gap-1.5">
            <Zap className="w-4 h-4 text-[#1a73e8]" />
            <span>{t("推理加速", "Inference Acceleration")}</span>
          </h2>
          {renderCardSaveBadge(cardSave.engine)}
        </div>

        {/* Engine Acceleration Profile Selector */}
        <div className="space-y-1.5">
          <label className="block text-gray-500 dark:text-gray-400">
            {t("加速档位", "Acceleration Profile")}
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {presets.map((pr) => {
              const active = activeEnginePreset === pr.id;
              return (
                <button
                  key={pr.id}
                  type="button"
                  onClick={() => {
                    const patch = getEnginePresetPatch(pr.id);
                    if (patch) applyImmediatePatch(patch, "engine");
                  }}
                  className={`px-3.5 py-2.5 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? "border-[#1a73e8] bg-[#eef4ff] dark:bg-blue-500/15 text-[#1967d2] dark:text-blue-300 shadow-2xs"
                      : "border-[#e5e7ed] dark:border-white/10 bg-white dark:bg-[#191d27] text-gray-700 dark:text-gray-200 hover:border-gray-300 dark:hover:border-white/20"
                  }`}
                >
                  <div className="font-semibold text-xs font-mono">
                    {getEnginePresetLabel(pr.id, pr.label)}
                  </div>
                  <div
                    className={`text-[11px] leading-snug mt-1 ${
                      active
                        ? "text-[#1967d2]/85 dark:text-blue-200/85"
                        : "text-gray-400 dark:text-gray-500"
                    }`}
                  >
                    {getEnginePresetDescription(pr.id, t, false)}
                  </div>
                </button>
              );
            })}

            <div
              className={`sm:col-span-2 px-3.5 py-2 rounded-xl border flex flex-wrap items-center justify-between gap-2 transition ${
                activeEnginePreset === "custom"
                  ? "border-amber-500/70 bg-amber-500/10 text-amber-700 dark:text-amber-300 shadow-2xs"
                  : "border-dashed border-[#dfe3eb] dark:border-white/10 text-gray-400 dark:text-gray-500"
              }`}
            >
              <div className="font-semibold text-xs inline-flex items-center gap-1.5">
                <SlidersHorizontal className="w-3.5 h-3.5" />
                <span>{t("自定义", "Custom")}</span>
              </div>
              <div className="text-[11px] opacity-85">
                {getEnginePresetDescription("custom", t, false)}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          {engineToggleItems.map(({ key, title, desc }) => (
            <label
              key={key}
              className="flex items-start gap-2.5 p-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#eceef2] dark:border-white/8 cursor-pointer hover:border-gray-300 dark:hover:border-white/15 transition"
            >
              <input
                type="checkbox"
                checked={Boolean(draft[key])}
                onChange={() => toggle(key, "engine")}
                className="mt-0.5 rounded accent-[#1a73e8] flex-shrink-0"
              />
              <div className="space-y-1 min-w-0">
                <div className="font-medium text-gray-800 dark:text-gray-100">{title}</div>
                <p className="text-[11px] text-gray-400 dark:text-gray-500 leading-relaxed">
                  {desc}
                </p>
              </div>
            </label>
          ))}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          <div className="p-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#eceef2] dark:border-white/8 space-y-1.5">
            <label className="block font-medium text-gray-700 dark:text-gray-200">
              {t("Self-Attention 后端", "Self-Attention Backend")}
            </label>
            <select
              value={draft.attention_backend || "cudnn_sdpa"}
              onChange={(e) => applyImmediatePatch({ attention_backend: e.target.value }, "engine")}
              className="w-full h-8.5 px-2.5 rounded-lg bg-[#f8f9fb] dark:bg-[#141720] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="cudnn_sdpa">cuDNN SDPA</option>
              <option value="sage_int8">SageAttention INT8</option>
            </select>
            <p className="text-[11px] text-gray-400 dark:text-gray-500 leading-relaxed">
              {t(
                "cuDNN SDPA 为原生半精度精确注意力；SageAttention INT8 对 Q/K 做块级 INT8 量化加速长序列注意力，高分辨率下中至大幅提速（视觉几乎无损，30 系及以上支持）。",
                "cuDNN SDPA runs native half-precision exact attention; SageAttention INT8 quantizes Q/K per-block onto INT8 Tensor Cores for medium-to-large high-res speedup (visually near-lossless, 30-series+)."
              )}
            </p>
          </div>

          <div className="p-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#eceef2] dark:border-white/8 space-y-1.5">
            <label className="block font-medium text-gray-700 dark:text-gray-200">
              {t("SDXL VAE 精度", "SDXL VAE Precision")}
            </label>
            <select
              value={draft.vae_precision || "bf16"}
              onChange={(e) => applyImmediatePatch({ vae_precision: e.target.value }, "engine")}
              className="w-full h-8.5 px-2.5 rounded-lg bg-[#f8f9fb] dark:bg-[#141720] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="bf16">BF16</option>
              <option value="fp32">FP32</option>
            </select>
            <p className="text-[11px] text-gray-400 dark:text-gray-500 leading-relaxed">
              {t(
                "BF16 兼具 FP32 同等动态范围（不黑图溢出）与半精度吞吐，相比 FP32 编解码大幅提速且省约一半解码显存（20 系显卡自动回退 FP32）。",
                "BF16 matches FP32 dynamic range (no NaN black-image overflow) at half-precision Tensor Core speed; major VAE speedup and ~50% less decode VRAM vs FP32 (auto-falls back to FP32 on 20-series)."
              )}
            </p>
          </div>
        </div>
      </div>

      {/* ==================== CARD 2: SAMPLING & RNG ==================== */}
      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <div className="flex items-center justify-between gap-2 min-h-6">
          <h2 className="text-sm font-semibold text-gray-900 dark:text-white">
            {t("采样与随机源", "Sampling & RNG")}
          </h2>
          {renderCardSaveBadge(cardSave.rng)}
        </div>

        {/* RNG & Reproducibility Profile Selector */}
        <div className="space-y-2">
          <label className="block text-gray-500 dark:text-gray-400">
            {t("随机源与复现档位", "Reproducibility Profile")}
          </label>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                [
                  "cross_gpu",
                  t("新式跨显卡一致", "Modern Cross-GPU"),
                  t(
                    "新式默认 · 不同显卡输入相同 Seed 出图一致",
                    "Modern default · Same seed matches across GPUs"
                  ),
                ],
                [
                  "a1111_legacy",
                  t("老版本 A1111 WebUI 默认", "Legacy A1111 WebUI Default"),
                  t(
                    "同型号显卡下可复现老版本默认旧图",
                    "Reproduce old A1111 default images on same GPU"
                  ),
                ],
              ] as const
            ).map(([pid, title, sub]) => {
              const active = activeRngPreset === pid;
              return (
                <button
                  key={pid}
                  type="button"
                  onClick={() => applyImmediatePatch(getRngPresetPatch(pid), "rng")}
                  className={`px-3 py-2 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? "border-[#1a73e8] bg-[#eef4ff] dark:bg-blue-500/15 text-[#1967d2] dark:text-blue-300 shadow-2xs"
                      : "border-[#e5e7ed] dark:border-white/10 bg-white dark:bg-[#191d27] text-gray-700 dark:text-gray-200 hover:border-gray-300 dark:hover:border-white/20"
                  }`}
                >
                  <div className="font-semibold text-xs">{title}</div>
                  <div className="text-[10.5px] text-gray-400 dark:text-gray-500 mt-0.5">{sub}</div>
                </button>
              );
            })}

            <div
              className={`px-3 py-2 rounded-xl border flex flex-col justify-center transition ${
                activeRngPreset === "custom"
                  ? "border-amber-500/70 bg-amber-500/10 text-amber-700 dark:text-amber-300 shadow-2xs"
                  : "border-dashed border-[#dfe3eb] dark:border-white/10 text-gray-400 dark:text-gray-500"
              }`}
            >
              <div className="font-semibold text-xs inline-flex items-center gap-1">
                <SlidersHorizontal className="w-3 h-3" />
                <span>{t("自定义", "Custom")}</span>
              </div>
              <div className="text-[10.5px] opacity-80 mt-0.5">
                {t("手动调整下方随机源或采样项", "Custom RNG source or sampling options")}
              </div>
            </div>
          </div>

          {/* Two-Line Behavior Note */}
          <div className="rounded-xl bg-white/80 dark:bg-[#191d27]/80 border border-[#eceef2] dark:border-white/8 px-3.5 py-2.5 text-[11.5px] text-gray-500 dark:text-gray-400 leading-relaxed space-y-0.5">
            <p>
              {t(
                "• 新式跨显卡一致：新式默认行为（NV / Philox），在不同型号显卡上使用相同参数与 Seed 出图一致，但与老版本 A1111 WebUI 默认设置生成的旧图不同。",
                "• Modern Cross-GPU: Modern default behavior (NV / Philox). Same parameters and seed produce consistent images across different GPU models, though results differ from old images generated with legacy A1111 WebUI defaults."
              )}
            </p>
            <p>
              {t(
                "• 老版本 A1111 WebUI 默认：保持老版本 A1111 WebUI 的默认行为（PyTorch CUDA 内置），可在同一型号显卡上复现以前默认设置生成的旧图，但不同型号显卡下不一致（原版限制）。",
                "• Legacy A1111 WebUI Default: Preserves legacy A1111 WebUI default behavior (built-in PyTorch CUDA), reproducing historical default-config images on the same GPU model, but results differ across different GPU models (upstream limitation)."
              )}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
          <div>
            <label className="block text-gray-500 mb-1">
              {t("随机数源 (RNG Source)", "RNG Source")}
            </label>
            <select
              value={draft.randn_source || "NV"}
              onChange={(e) => applyImmediatePatch({ randn_source: e.target.value }, "rng")}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="NV">NV (Philox)</option>
              <option value="GPU">GPU</option>
              <option value="CPU">CPU</option>
            </select>
          </div>
          <div>
            <label className="block text-gray-500 mb-1">
              {t("权重强调模式 (Emphasis)", "Emphasis Mode")}
            </label>
            <select
              value={draft.emphasis || "Original"}
              onChange={(e) => applyImmediatePatch({ emphasis: e.target.value }, "rng")}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="Original">Original</option>
              <option value="No norm">No norm</option>
              <option value="Ignore">Ignore</option>
              <option value="None">None</option>
            </select>
          </div>
          <div>
            <label className="block text-gray-500 mb-1">ENSD (Eta noise seed delta)</label>
            <input
              type="number"
              value={draft.eta_noise_seed_delta ?? 0}
              onChange={(e) => handleEnsdChange(e.target.value)}
              onBlur={flushPendingEnsd}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  flushPendingEnsd();
                  (e.target as HTMLInputElement).blur();
                }
              }}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 font-mono outline-none"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {(
            [
              ["pad_cond_uncond", "Pad cond/uncond"],
              ["sgm_noise_multiplier", t("SGM 初始噪声乘子", "SGM Noise Multiplier")],
              ["sdxl_clip_l_skip", t("CLIP-L 同步应用 Clip skip", "Apply Clip skip to CLIP-L")],
            ] as const
          ).map(([key, label]) => (
            <label
              key={key}
              className="flex items-center gap-2 p-2.5 rounded-xl bg-white dark:bg-[#191d27] border border-[#eceef2] dark:border-white/8 cursor-pointer"
            >
              <input
                type="checkbox"
                checked={Boolean(draft[key])}
                onChange={() => toggle(key, "rng")}
                className="rounded accent-[#1a73e8]"
              />
              <span className="text-gray-700 dark:text-gray-200">{label}</span>
            </label>
          ))}
        </div>
      </div>
    </div>
  );
};
