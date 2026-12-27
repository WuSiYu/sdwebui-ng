import React, { useState } from "react";
import { ArrowLeftRight, Plus, RotateCcw, Scan, Shuffle } from "lucide-react";
import { useI18n } from "../i18n";
import type { BootstrapData, Img2ImgState, Txt2ImgState } from "../types";
import { snapTo8 } from "../utils/prompt";
import { BatchCountSelector } from "./BatchCountSelector";
import { ResolutionInput } from "./ResolutionInput";

interface ParamsPanelProps {
  mode: "txt2img" | "img2img";
  state: Txt2ImgState | Img2ImgState;
  onChange: (patch: Partial<Txt2ImgState & Img2ImgState>) => void;
  boot: BootstrapData | null;
  lastSeed: number;
  naturalSize?: { w: number; h: number };
  onMatchImageSize?: () => void;
}

export const ParamsPanel: React.FC<ParamsPanelProps> = ({
  mode,
  state,
  onChange,
  boot,
  lastSeed,
  naturalSize,
  onMatchImageSize,
}) => {
  const { t } = useI18n();
  const [selectedLora, setSelectedLora] = useState("");
  const [loraMult, setLoraMult] = useState(0.8);

  const t2i = state as Txt2ImgState;
  const i2i = state as Img2ImgState;
  const hasNativeSize = mode === "img2img" && Boolean(naturalSize && naturalSize.w > 0 && naturalSize.h > 0);
  const nativeW = hasNativeSize && naturalSize ? snapTo8(naturalSize.w) : 0;
  const nativeH = hasNativeSize && naturalSize ? snapTo8(naturalSize.h) : 0;
  const isNativeActive = hasNativeSize && state.width === nativeW && state.height === nativeH;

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
            max={Math.max(50, state.steps)}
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
              max={Math.max(15, state.cfg_scale)}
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
              max={Math.max(4, state.clip_skip)}
              value={state.clip_skip}
              onChange={(e) => onChange({ clip_skip: Number(e.target.value) })}
              className="agy-range w-full"
            />
          </div>
        </div>

        <div>
          <div className="flex justify-between mb-1">
            <span className="text-gray-500 dark:text-gray-400">
              {t("CFG 防过曝 (Rescale)", "CFG Rescale")}
            </span>
            <span className="font-mono font-semibold text-gray-800 dark:text-gray-100">
              {(state.cfg_rescale ?? 0).toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={state.cfg_rescale ?? 0}
            onChange={(e) => onChange({ cfg_rescale: Number(e.target.value) })}
            className="agy-range w-full"
          />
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
                title={
                  hasNativeSize
                    ? `${t("原生分辨率", "Native")}: ${nativeW}×${nativeH}`
                    : t("请先载入原图", "Load a source image first")
                }
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] transition cursor-pointer ${
                  isNativeActive
                    ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                    : "bg-[#f4f5f8] dark:bg-white/6 hover:bg-gray-200/70 text-gray-600 dark:text-gray-300"
                }`}
              >
                <Scan className="w-3 h-3" />
                <span>
                  {hasNativeSize
                    ? `${t("原生", "Native")} ${nativeW}×${nativeH}`
                    : t("原生分辨率", "Native")}
                </span>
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
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-gray-500 dark:text-gray-400">
              {t("宽度 Width", "Width")}
            </span>
            <ResolutionInput
              value={state.width}
              min={64}
              max={8192}
              step={8}
              ariaLabel={t("宽度", "Width")}
              onChange={(w) => onChange({ width: w })}
            />
          </div>
          <input
            type="range"
            min={256}
            max={4096}
            step={8}
            value={Math.min(4096, Math.max(256, state.width))}
            onChange={(e) => onChange({ width: Number(e.target.value) })}
            className="agy-range w-full"
          />
        </div>

        <div>
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-gray-500 dark:text-gray-400">
              {t("高度 Height", "Height")}
            </span>
            <ResolutionInput
              value={state.height}
              min={64}
              max={8192}
              step={8}
              ariaLabel={t("高度", "Height")}
              onChange={(h) => onChange({ height: h })}
            />
          </div>
          <input
            type="range"
            min={256}
            max={4096}
            step={8}
            value={Math.min(4096, Math.max(256, state.height))}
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
              {t(`数量：${state.batch_count}`, `Count: ${state.batch_count}`)}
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
                  {t("蒙版模式", "Mask mode")}
                </span>
                <div className="inline-flex rounded-lg bg-[#f2f4f7] dark:bg-[#191d27] p-0.5 w-full">
                  {(
                    [
                      [false, t("重绘蒙版", "Inpaint masked")],
                      [true, t("重绘非蒙版", "Inpaint not masked")],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={String(val)}
                      type="button"
                      onClick={() => onChange({ inpaint_mask_invert: val })}
                      className={`flex-1 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                        i2i.inpaint_mask_invert === val
                          ? "bg-white dark:bg-[#282f40] text-[#1a73e8] dark:text-blue-400 shadow-2xs"
                          : "text-gray-500 dark:text-gray-400"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <span className="block text-gray-500 dark:text-gray-400 mb-1">
                  {t("蒙版内容", "Masked content")}
                </span>
                <div className="grid grid-cols-4 gap-1 rounded-lg bg-[#f2f4f7] dark:bg-[#191d27] p-0.5">
                  {(
                    [
                      t("填充", "Fill"),
                      t("原图", "Original"),
                      t("潜噪", "Noise"),
                      t("潜空", "Nothing"),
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
                    <span>
                      {t("隔步缓存（小局部inpaint加速）", "Step Cache (Small-Region Inpaint)")}
                    </span>
                  </label>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-gray-500">{t("边缘过渡", "Mask blur")}</span>
                    <ResolutionInput
                      value={i2i.mask_blur}
                      min={0}
                      max={128}
                      step={1}
                      ariaLabel={t("边缘过渡", "Mask blur")}
                      onChange={(v) => onChange({ mask_blur: v })}
                    />
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={64}
                    value={Math.min(64, Math.max(0, i2i.mask_blur))}
                    onChange={(e) => onChange({ mask_blur: Number(e.target.value) })}
                    className="agy-range w-full"
                  />
                </div>
                <div className={i2i.inpaint_full_res ? "" : "opacity-55"}>
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-gray-500">{t("局部边距", "Padding")}</span>
                    <ResolutionInput
                      value={i2i.inpaint_full_res_padding}
                      min={0}
                      max={512}
                      step={4}
                      ariaLabel={t("局部边距", "Padding")}
                      onChange={(v) => onChange({ inpaint_full_res_padding: v })}
                    />
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={256}
                    step={4}
                    value={Math.min(256, Math.max(0, i2i.inpaint_full_res_padding))}
                    onChange={(e) =>
                      onChange({ inpaint_full_res_padding: Number(e.target.value) })
                    }
                    className="agy-range w-full"
                  />
                </div>
              </div>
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
                    {u === "SwinIR_4x.v2" ? "SwinIR v2" : u}
                  </option>
                ))}
              </select>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-gray-500">{t("放大倍率", "Upscale by")}</span>
                    <span className="inline-flex items-center rounded-md bg-white dark:bg-[#191d27] border border-gray-200 dark:border-white/12 px-1.5 h-6">
                      <input
                        type="number"
                        min={1}
                        max={4}
                        step={0.05}
                        value={t2i.hr_scale}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          if (Number.isFinite(v) && v >= 1 && v <= 8) {
                            onChange({ hr_scale: v });
                          }
                        }}
                        className="w-11 bg-transparent text-right font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 outline-none"
                      />
                      <span className="ml-0.5 text-[11px] font-mono text-gray-400">×</span>
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={4}
                    step={0.05}
                    value={Math.min(4, Math.max(1, t2i.hr_scale))}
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

              <div className="space-y-1">
                <div className="flex items-center justify-between text-gray-500">
                  <span>{t("目标宽高 (留空按倍率)", "Target size")}</span>
                  {(t2i.hr_resize_x > 0 || t2i.hr_resize_y > 0) && (
                    <button
                      type="button"
                      onClick={() => onChange({ hr_resize_x: 0, hr_resize_y: 0 })}
                      className="text-[11px] text-[#1a73e8] dark:text-blue-400 cursor-pointer"
                    >
                      {t("按倍率自动", "Auto by scale")}
                    </button>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <ResolutionInput
                    value={t2i.hr_resize_x}
                    allowZero
                    min={64}
                    max={8192}
                    step={8}
                    placeholder={String(snapTo8(t2i.width * t2i.hr_scale))}
                    ariaLabel={t("高清目标宽度", "Hires target width")}
                    onChange={(w) => onChange({ hr_resize_x: w })}
                    className="flex-1 justify-end"
                  />
                  <span className="text-gray-400">×</span>
                  <ResolutionInput
                    value={t2i.hr_resize_y}
                    allowZero
                    min={64}
                    max={8192}
                    step={8}
                    placeholder={String(snapTo8(t2i.height * t2i.hr_scale))}
                    ariaLabel={t("高清目标高度", "Hires target height")}
                    onChange={(h) => onChange({ hr_resize_y: h })}
                    className="flex-1 justify-end"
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
                  max={Math.max(40, t2i.hr_second_pass_steps)}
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
