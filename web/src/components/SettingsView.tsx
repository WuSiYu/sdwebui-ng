import React, { useEffect, useState } from "react";
import { Check, SlidersHorizontal, Zap } from "lucide-react";
import { useI18n } from "../i18n";
import type { PresetSpec } from "../types";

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

export function applyEnginePresetToOptions(
  presetId: string,
  prev: Record<string, any>
): Record<string, any> {
  if (presetId === "exact_fast") {
    return {
      ...prev,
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
      ...prev,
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
      ...prev,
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
      ...prev,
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
  return prev;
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

export function applyRngPresetToOptions(
  presetId: "cross_gpu" | "a1111_legacy",
  prev: Record<string, any>
): Record<string, any> {
  return {
    ...prev,
    randn_source: presetId === "cross_gpu" ? "NV" : "GPU",
    emphasis: "Original",
    eta_noise_seed_delta: 0,
    pad_cond_uncond: false,
    sgm_noise_multiplier: false,
    sdxl_clip_l_skip: false,
  };
}

interface SettingsViewProps {
  options: Record<string, any>;
  presets: PresetSpec[];
  onSave: (updates: Record<string, any>) => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({ options, presets, onSave }) => {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Record<string, any>>(() => ({ ...options }));
  const [saving, setSaving] = useState(false);

  // Sync draft immediately whenever sidebar preset or external options change
  useEffect(() => {
    setDraft({ ...options });
  }, [options]);

  const activeEnginePreset = detectEnginePresetId(draft);
  const activeRngPreset = detectRngPresetId(draft);

  const toggle = (k: string) => setDraft((p) => ({ ...p, [k]: !p[k] }));

  const handleSave = async () => {
    setSaving(true);
    try {
      const {
        sd_model_checkpoint: _ck,
        sd_vae: _vae,
        models_dir: _md,
        embeddings_dir: _ed,
        outputs_dir: _od,
        legacy_outputs_dir: _lod,
        ...settingsPayload
      } = draft;
      await onSave(settingsPayload);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6 pb-12 text-xs">
      {/* ==================== CARD 1: INFERENCE ACCELERATION ==================== */}
      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-gray-900 dark:text-white inline-flex items-center gap-1.5">
            <Zap className="w-4 h-4 text-[#1a73e8]" />
            <span>{t("推理加速", "Inference Acceleration")}</span>
          </h2>
        </div>

        {/* Engine Acceleration Profile Selector */}
        <div className="space-y-1.5">
          <label className="block text-gray-500 dark:text-gray-400">
            {t("加速档位", "Acceleration Profile")}
          </label>
          <div className="flex flex-wrap gap-1.5">
            {presets.map((pr) => {
              const active = activeEnginePreset === pr.id;
              return (
                <button
                  key={pr.id}
                  type="button"
                  onClick={() => setDraft((prev) => applyEnginePresetToOptions(pr.id, prev))}
                  className={`px-3 py-2 rounded-xl border text-left transition cursor-pointer ${
                    active
                      ? "border-[#1a73e8] bg-[#eef4ff] dark:bg-blue-500/15 text-[#1967d2] dark:text-blue-300 shadow-2xs"
                      : "border-[#e5e7ed] dark:border-white/10 bg-white dark:bg-[#191d27] text-gray-700 dark:text-gray-200 hover:border-gray-300 dark:hover:border-white/20"
                  }`}
                >
                  <div className="font-semibold text-xs">{pr.label}</div>
                  <div className="text-[10.5px] text-gray-400 dark:text-gray-500 mt-0.5">
                    {pr.subtitle}
                  </div>
                </button>
              );
            })}

            <div
              className={`px-3 py-2 rounded-xl border flex flex-col justify-center transition ${
                activeEnginePreset === "custom"
                  ? "border-amber-500/70 bg-amber-500/10 text-amber-700 dark:text-amber-300 shadow-2xs"
                  : "border-dashed border-[#dfe3eb] dark:border-white/10 text-gray-400 dark:text-gray-500"
              }`}
            >
              <div className="font-semibold text-xs inline-flex items-center gap-1">
                <SlidersHorizontal className="w-3 h-3" />
                <span>{t("自定义", "Custom")}</span>
              </div>
              <div className="text-[10.5px] opacity-80 mt-0.5">
                {t("手动组合细分开关", "Manual switch combination")}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          {(
            [
              ["use_triton_kernels", t("Triton 融合算子", "Custom Triton Fused Kernels")],
              ["use_cudagraph", "UNet CUDAGraph"],
              ["use_vae_cudagraph", "VAE CUDAGraph"],
              ["use_l2_persistence", t("L2 Cache 持久化驻留", "L2 Cache Persistence Pinning")],
              ["enable_tiled_vae", t("大图自动分块 Tiled VAE", "Seamless Tiled VAE")],
              ["enable_late_cfg_cache", t("Late-CFG 缓存", "Late-CFG Tail Delta Cache")],
              ["enable_deepcache", t("DeepCache 缓存", "DeepCache Feature Reuse")],
              ["enable_fp8_linear", t("FP8 Transformer 线性层", "FP8 Transformer Linears")],
              ["show_tqdm", t("终端显示进度条", "Terminal tqdm Progress Bar")],
            ] as const
          ).map(([key, label]) => (
            <label
              key={key}
              className="flex items-center gap-2.5 p-2.5 rounded-xl bg-white dark:bg-[#191d27] border border-[#eceef2] dark:border-white/8 cursor-pointer"
            >
              <input
                type="checkbox"
                checked={Boolean(draft[key])}
                onChange={() => toggle(key)}
                className="rounded accent-[#1a73e8]"
              />
              <span className="text-gray-700 dark:text-gray-200">{label}</span>
            </label>
          ))}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          <div>
            <label className="block text-gray-500 mb-1">
              {t("Self-Attention 后端", "Self-Attention Backend")}
            </label>
            <select
              value={draft.attention_backend || "cudnn_sdpa"}
              onChange={(e) => setDraft((p) => ({ ...p, attention_backend: e.target.value }))}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="cudnn_sdpa">cuDNN SDPA</option>
              <option value="sage_int8">SageAttention INT8</option>
            </select>
          </div>
          <div>
            <label className="block text-gray-500 mb-1">
              {t("SDXL VAE 精度", "SDXL VAE Precision")}
            </label>
            <select
              value={draft.vae_precision || "bf16"}
              onChange={(e) => setDraft((p) => ({ ...p, vae_precision: e.target.value }))}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="bf16">BF16</option>
              <option value="fp32">FP32</option>
            </select>
          </div>
        </div>
      </div>

      {/* ==================== CARD 2: SAMPLING & RNG ==================== */}
      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <h2 className="text-sm font-semibold text-gray-900 dark:text-white">
          {t("采样与随机源", "Sampling & RNG")}
        </h2>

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
                  t("跨显卡一致 (NV)", "Cross-GPU Consistent (NV)"),
                  t("Philox 便携随机流 · 跨卡同 Seed 一致", "Portable Philox · Identical across GPUs"),
                ],
                [
                  "a1111_legacy",
                  t("原版单卡复现 (GPU)", "Legacy A1111 (GPU)"),
                  t("CUDA 硬件随机流 · 同型号卡复现老图", "CUDA SM-bound RNG · Legacy same-GPU parity"),
                ],
              ] as const
            ).map(([pid, title, sub]) => {
              const active = activeRngPreset === pid;
              return (
                <button
                  key={pid}
                  type="button"
                  onClick={() => setDraft((prev) => applyRngPresetToOptions(pid, prev))}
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
                {t("自定义随机源或采样细节", "Custom RNG or sampling parameters")}
              </div>
            </div>
          </div>

          {/* Two-Line Explanatory Note */}
          <div className="rounded-xl bg-white/80 dark:bg-[#191d27]/80 border border-[#eceef2] dark:border-white/8 px-3.5 py-2.5 text-[11.5px] text-gray-500 dark:text-gray-400 leading-relaxed space-y-0.5">
            <p>
              {t(
                "• 跨显卡一致 (NV)：采用与硬件 SM 数量无关的便携 Philox 算法，不同型号显卡（如 RTX 5090 与 RTX A4000）在相同 Seed 下可生成一致图像。",
                "• Cross-GPU Consistent (NV): Uses portable Philox RNG independent of GPU SM count, producing matching images for the same seed across different GPU models."
              )}
            </p>
            <p>
              {t(
                "• 原版单卡复现 (GPU)：使用 PyTorch CUDA 原生随机流（噪声分布随显卡 SM 数量变化），仅用于在相同型号显卡上 1:1 复现原版默认配置生成的旧图。",
                "• Legacy A1111 (GPU): Uses PyTorch native CUDA RNG (noise layout varies with GPU SM count), intended for 1:1 reproduction of historical default-config images on the same GPU model."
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
              onChange={(e) => setDraft((p) => ({ ...p, randn_source: e.target.value }))}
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
              onChange={(e) => setDraft((p) => ({ ...p, emphasis: e.target.value }))}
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
              onChange={(e) =>
                setDraft((p) => ({ ...p, eta_noise_seed_delta: Number(e.target.value) }))
              }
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
                onChange={() => toggle(key)}
                className="rounded accent-[#1a73e8]"
              />
              <span className="text-gray-700 dark:text-gray-200">{label}</span>
            </label>
          ))}
        </div>

        <div className="pt-2">
          <button
            type="button"
            disabled={saving}
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 h-9 px-5 rounded-full bg-[#1a73e8] hover:bg-[#1557b0] text-white font-semibold shadow-sm transition cursor-pointer"
          >
            <Check className="w-4 h-4" />
            <span>{saving ? t("保存中...", "Saving...") : t("保存配置", "Save Settings")}</span>
          </button>
        </div>
      </div>
    </div>
  );
};
