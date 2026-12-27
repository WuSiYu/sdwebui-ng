import React, { useState } from "react";
import { ArrowLeftRight, Plus, RotateCcw, Scan, Shuffle } from "lucide-react";
import { useI18n } from "../i18n";
import type { BootstrapData, Img2ImgState, Txt2ImgState } from "../types";
import { BatchCountSelector } from "./BatchCountSelector";

interface ParamsPanelProps {
  mode: "txt2img" | "img2img";
  state: Txt2ImgState | Img2ImgState;
  onChange: (patch: Partial<Txt2ImgState & Img2ImgState>) => void;
  boot: BootstrapData | null;
  lastSeed: number;
  onMatchImageSize?: () => void;
}

export const ParamsPanel: React.FC<ParamsPanelProps> = ({
  mode,
  state,
  onChange,
  boot,
  lastSeed,
  onMatchImageSize,
}) => {
  const { t } = useI18n();
  const [selectedLora, setSelectedLora] = useState("");
  const [loraMult, setLoraMult] = useState(0.8);

  const t2i = state as Txt2ImgState;
  const i2i = state as Img2ImgState;

  const insertLora = () => {
    const name = selectedLora || boot?.loras?.[0];
    if (!name) return;
    const tag = `<lora:${name}:${Number(loraMult.toFixed(2))}>`;
    onChange({ prompt: `${state.prompt.trimEnd()} ${tag}`.trim() });
  };

  return (
    <div className="space-y-5 text-xs">
      {/* Sampling Section */}
      <section className="space-y-3">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
          {t("采样", "Sampling")}
        </h3>
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-gray-500 dark:text-gray-400 mb-1">
              {t("采样器", "Sampler")}
            </label>
            <select
              value={state.sampler_name}
              onChange={(e) => onChange({ sampler_name: e.target.value })}
              className="w-full h-8.5 px-2.5 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] text-gray-800 dark:text-gray-100 outline-none focus:border-[#1a73e8]"
            >
              {(boot?.samplers || ["DPM++ 2M"]).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-gray-500 dark:text-gray-400 mb-1">
              {t("调度类型", "Scheduler")}
            </label>
            <select
              value={state.scheduler}
              onChange={(e) => onChange({ scheduler: e.target.value })}
              className="w-full h-8.5 px-2.5 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] text-gray-800 dark:text-gray-100 outline-none focus:border-[#1a73e8]"
            >
              {(boot?.schedulers || ["Automatic", "Karras"]).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <div className="flex justify-between mb-1">
            <span className="text-gray-500 dark:text-gray-400">
              {t("采样步数 Steps", "Steps")}
            </span>
            <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
              {state.steps}
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={150}
            value={state.steps}
            onChange={(e) => onChange({ steps: Number(e.target.value) })}
            className="agy-range w-full"
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-gray-500 dark:text-gray-400">CFG Scale</span>
              <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
                {state.cfg_scale}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={30}
              step={0.5}
              value={state.cfg_scale}
              onChange={(e) => onChange({ cfg_scale: Number(e.target.value) })}
              className="agy-range w-full"
            />
          </div>
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-gray-500 dark:text-gray-400">Clip skip</span>
              <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
                {state.clip_skip}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={12}
              value={state.clip_skip}
              onChange={(e) => onChange({ clip_skip: Number(e.target.value) })}
              className="agy-range w-full"
            />
          </div>
        </div>

        {mode === "img2img" && (
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-gray-500 dark:text-gray-400">
                {t("重绘幅度 Denoising", "Denoising strength")}
              </span>
              <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
                {i2i.denoising_strength}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={i2i.denoising_strength}
              onChange={(e) => onChange({ denoising_strength: Number(e.target.value) })}
              className="agy-range w-full"
            />
          </div>
        )}
      </section>

      {/* Dimensions & Batch */}
      <section className="space-y-3 pt-4 border-t border-[#eef0f4] dark:border-white/8">
        <div className="flex items-center justify-between">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            {t("画布与批次", "Canvas & Batch")}
          </h3>
          <div className="flex items-center gap-1">
            {mode === "img2img" && onMatchImageSize && (
              <button
                type="button"
                onClick={onMatchImageSize}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#f4f5f8] dark:bg-white/6 hover:bg-gray-200/70 text-[11px] text-gray-600 dark:text-gray-300 cursor-pointer"
              >
                <Scan className="w-3 h-3" />
                <span>{t("匹配原图", "Match")}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => onChange({ width: state.height, height: state.width })}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#f4f5f8] dark:bg-white/6 hover:bg-gray-200/70 text-[11px] text-gray-600 dark:text-gray-300 cursor-pointer"
            >
              <ArrowLeftRight className="w-3.5 h-3.5" />
              <span>{t("互换", "Swap")}</span>
            </button>
          </div>
        </div>

        <div>
          <div className="flex justify-between mb-1">
            <span className="text-gray-500 dark:text-gray-400">
              {t("宽度 Width", "Width")}
            </span>
            <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
              {state.width}
            </span>
          </div>
          <input
            type="range"
            min={256}
            max={3584}
            step={8}
            value={state.width}
            onChange={(e) => onChange({ width: Number(e.target.value) })}
            className="agy-range w-full"
          />
        </div>

        <div>
          <div className="flex justify-between mb-1">
            <span className="text-gray-500 dark:text-gray-400">
              {t("高度 Height", "Height")}
            </span>
            <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
              {state.height}
            </span>
          </div>
          <input
            type="range"
            min={256}
            max={3584}
            step={8}
            value={state.height}
            onChange={(e) => onChange({ height: Number(e.target.value) })}
            className="agy-range w-full"
          />
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between items-center">
            <span className="text-gray-500 dark:text-gray-400">
              {t("生成张数 Batch count", "Batch count")}
            </span>
            <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
              ×{state.batch_count}
            </span>
          </div>
          <BatchCountSelector
            value={state.batch_count}
            onChange={(n) => onChange({ batch_count: n, batch_size: 1 })}
          />
        </div>
      </section>

      {/* Seed */}
      <section className="space-y-2.5 pt-4 border-t border-[#eef0f4] dark:border-white/8">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
          {t("随机种子", "Seed")}
        </h3>
        <div className="flex items-center gap-1.5">
          <input
            type="number"
            value={state.seed}
            onChange={(e) => onChange({ seed: Number(e.target.value) })}
            className="flex-1 h-8.5 px-2.5 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] font-mono outline-none focus:border-[#1a73e8]"
          />
          <button
            type="button"
            onClick={() => onChange({ seed: -1 })}
            title={t("随机种子 (-1)", "Random seed (-1)")}
            className="w-8.5 h-8.5 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] hover:bg-gray-200/60 flex items-center justify-center text-gray-600 dark:text-gray-300 cursor-pointer"
          >
            <Shuffle className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => lastSeed >= 0 && onChange({ seed: lastSeed })}
            title={t("复用上次种子", "Reuse last seed")}
            className="w-8.5 h-8.5 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] hover:bg-gray-200/60 flex items-center justify-center text-gray-600 dark:text-gray-300 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </section>

      {/* Img2Img / Inpaint Specific Options */}
      {mode === "img2img" && (
        <section className="space-y-3 pt-4 border-t border-[#eef0f4] dark:border-white/8">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
            {t("缩放与蒙版", "Resize & Mask")}
          </h3>
          <div>
            <span className="block text-gray-500 dark:text-gray-400 mb-1">
              {t("缩放模式", "Resize mode")}
            </span>
            <div className="inline-flex rounded-lg bg-[#f2f4f7] dark:bg-[#191d27] p-0.5 w-full">
              {([t("拉伸", "Resize"), t("裁剪", "Crop"), t("填充", "Fill")] as const).map(
                (lbl, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onChange({ resize_mode: idx })}
                    className={`flex-1 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                      i2i.resize_mode === idx
                        ? "bg-white dark:bg-[#282f40] text-gray-900 dark:text-white shadow-2xs"
                        : "text-gray-500 dark:text-gray-400"
                    }`}
                  >
                    {lbl}
                  </button>
                )
              )}
            </div>
          </div>

          {(i2i.mode === "inpaint" ||
            (i2i.mode === "inpaint_sketch" && i2i.sketch_inpaint_only)) && (
            <>
              <div>
                <span className="block text-gray-500 dark:text-gray-400 mb-1">
                  {t("重绘区域", "Inpaint area")}
                </span>
                <div className="inline-flex rounded-lg bg-[#f2f4f7] dark:bg-[#191d27] p-0.5 w-full">
                  {(
                    [
                      [false, t("全图", "Whole picture")],
                      [true, t("仅蒙版区域", "Only masked")],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={String(val)}
                      type="button"
                      onClick={() => onChange({ inpaint_full_res: val })}
                      className={`flex-1 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                        i2i.inpaint_full_res === val
                          ? "bg-white dark:bg-[#282f40] text-[#1a73e8] dark:text-blue-400 shadow-2xs"
                          : "text-gray-500 dark:text-gray-400"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                {!i2i.inpaint_full_res && (
                  <label className="mt-2 flex items-center gap-2 p-2 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] text-gray-700 dark:text-gray-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={i2i.inpaint_region_cache}
                      onChange={(e) => onChange({ inpaint_region_cache: e.target.checked })}
                      className="rounded accent-[#1a73e8]"
                    />
                    <span>{t("局部背景缓存加速", "Region background cache")}</span>
                  </label>
                )}
              </div>

              <div>
                <span className="block text-gray-500 dark:text-gray-400 mb-1">
                  {t("蒙版填充", "Masked content")}
                </span>
                <div className="grid grid-cols-4 gap-1 rounded-lg bg-[#f2f4f7] dark:bg-[#191d27] p-0.5">
                  {(
                    [
                      t("填充", "Fill"),
                      t("原图", "Original"),
                      t("潜噪", "Noise"),
                      t("空白", "Nothing"),
                    ] as const
                  ).map((lbl, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => onChange({ inpainting_fill: idx })}
                      className={`py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                        i2i.inpainting_fill === idx
                          ? "bg-white dark:bg-[#282f40] text-gray-900 dark:text-white shadow-2xs"
                          : "text-gray-500 dark:text-gray-400"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-500">{t("蒙版羽化", "Mask blur")}</span>
                    <span className="font-mono font-semibold">{i2i.mask_blur}px</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={64}
                    value={i2i.mask_blur}
                    onChange={(e) => onChange({ mask_blur: Number(e.target.value) })}
                    className="agy-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-500">{t("局部边距", "Padding")}</span>
                    <span className="font-mono font-semibold">{i2i.inpaint_full_res_padding}px</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={256}
                    step={4}
                    value={i2i.inpaint_full_res_padding}
                    onChange={(e) =>
                      onChange({ inpaint_full_res_padding: Number(e.target.value) })
                    }
                    className="agy-range w-full"
                  />
                </div>
              </div>

              <label className="inline-flex items-center gap-2 text-gray-600 dark:text-gray-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={i2i.inpaint_mask_invert}
                  onChange={(e) => onChange({ inpaint_mask_invert: e.target.checked })}
                  className="rounded accent-[#1a73e8]"
                />
                <span>{t("反转蒙版", "Invert mask")}</span>
              </label>
            </>
          )}
        </section>
      )}

      {/* Hires.fix (txt2img) */}
      {mode === "txt2img" && (
        <section className="space-y-3 pt-4 border-t border-[#eef0f4] dark:border-white/8">
          <label className="flex items-center justify-between cursor-pointer">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
              {t("高清修复", "Hires. fix")}
            </span>
            <input
              type="checkbox"
              checked={t2i.enable_hr}
              onChange={(e) => onChange({ enable_hr: e.target.checked })}
              className="rounded accent-[#1a73e8]"
            />
          </label>
          {t2i.enable_hr && (
            <div className="space-y-2.5 pl-0.5">
              <select
                value={t2i.hr_upscaler}
                onChange={(e) => onChange({ hr_upscaler: e.target.value })}
                className="w-full h-8 px-2 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] outline-none"
              >
                {(boot?.upscalers || ["Latent"]).map((u) => (
                  <option key={u} value={u}>
                    {u}
                  </option>
                ))}
              </select>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-500">{t("放大倍率", "Upscale by")}</span>
                    <span className="font-mono font-semibold">{t2i.hr_scale}×</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={4}
                    step={0.05}
                    value={t2i.hr_scale}
                    onChange={(e) => onChange({ hr_scale: Number(e.target.value) })}
                    className="agy-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-500">{t("重绘幅度", "Denoising")}</span>
                    <span className="font-mono font-semibold">{t2i.denoising_strength}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={t2i.denoising_strength}
                    onChange={(e) => onChange({ denoising_strength: Number(e.target.value) })}
                    className="agy-range w-full"
                  />
                </div>
              </div>
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-gray-500">
                    {t("二阶段步数 (0 = 同主步数)", "Hires steps (0 = same)")}
                  </span>
                  <span className="font-mono font-semibold">{t2i.hr_second_pass_steps}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={120}
                  value={t2i.hr_second_pass_steps}
                  onChange={(e) => onChange({ hr_second_pass_steps: Number(e.target.value) })}
                  className="agy-range w-full"
                />
              </div>
            </div>
          )}
        </section>
      )}

      {/* LoRA Quick Inserter */}
      <section className="space-y-2.5 pt-4 border-t border-[#eef0f4] dark:border-white/8">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-400 dark:text-gray-500">
          LoRA
        </h3>
        <div className="flex items-center gap-1.5">
          <select
            value={selectedLora || boot?.loras?.[0] || ""}
            onChange={(e) => setSelectedLora(e.target.value)}
            className="flex-1 min-w-0 h-8.5 px-2 rounded-lg bg-[#f7f8fa] dark:bg-[#191d27] border border-[#e5e7ed] dark:border-[#272d3d] outline-none"
          >
            {(boot?.loras || []).length === 0 ? (
              <option value="">{t("无可用 LoRA", "No LoRA found")}</option>
            ) : (
              (boot?.loras || []).map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))
            )}
          </select>
          <button
            type="button"
            onClick={insertLora}
            className="inline-flex items-center gap-1 h-8.5 px-2.5 rounded-lg bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-medium hover:opacity-90 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>{t("插入", "Insert")}</span>
          </button>
        </div>
        <div>
          <div className="flex justify-between mb-1">
            <span className="text-gray-500">{t("LoRA 权重", "LoRA weight")}</span>
            <span className="font-mono font-semibold">{loraMult.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={-2}
            max={2}
            step={0.05}
            value={loraMult}
            onChange={(e) => setLoraMult(Number(e.target.value))}
            className="agy-range w-full"
          />
        </div>
      </section>
    </div>
  );
};
