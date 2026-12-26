import React, { useState } from "react";
import { Check } from "lucide-react";
import { useI18n } from "../i18n";

interface SettingsViewProps {
  options: Record<string, any>;
  onSave: (updates: Record<string, any>) => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({ options, onSave }) => {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Record<string, any>>(() => ({ ...options }));
  const [saving, setSaving] = useState(false);

  const toggle = (k: string) => setDraft((p) => ({ ...p, [k]: !p[k] }));

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave(draft);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6 pb-12 text-xs">
      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <h2 className="text-sm font-semibold text-gray-900 dark:text-white">
          {t("推理加速", "Inference Acceleration")}
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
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

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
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

      <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-5 space-y-4">
        <h2 className="text-sm font-semibold text-gray-900 dark:text-white">
          {t("采样与随机源", "Sampling & RNG")}
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div>
            <label className="block text-gray-500 mb-1">
              {t("随机数源 (RNG Source)", "RNG Source")}
            </label>
            <select
              value={draft.randn_source || "GPU"}
              onChange={(e) => setDraft((p) => ({ ...p, randn_source: e.target.value }))}
              className="w-full h-9 px-3 rounded-xl bg-white dark:bg-[#191d27] border border-[#e5e7ed] dark:border-white/10 outline-none"
            >
              <option value="GPU">GPU</option>
              <option value="CPU">CPU</option>
              <option value="NV">NV (Philox)</option>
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
