import React, { useEffect, useRef, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  ChevronsDownUp,
  ChevronsUpDown,
  Copy,
  Download,
  Eye,
  EyeOff,
  Image as ImageIcon,
  LayoutGrid,
  Maximize2,
  Paintbrush,
  Sparkles,
  Star,
} from "lucide-react";
import type { GeneratedItem, ProgressState } from "../types";
import { useI18n } from "../i18n";

export type StageSlot = "live" | number;

interface OutputStageProps {
  items: GeneratedItem[];
  selectedSlot: StageSlot;
  onSelectSlot: (slot: StageSlot) => void;
  progress: ProgressState | null;
  isGenerating: boolean;
  livePreviewEnabled: boolean;
  onToggleLivePreview: () => void;
  compactHeight: boolean;
  onToggleCompactHeight: () => void;
  telemetryText?: string;
  onOpenLightbox: (urls: string[], index: number) => void;
  onSendToImg2Img?: (item: GeneratedItem) => void;
  onSendToInpaint?: (item: GeneratedItem) => void;
  onSendToUpscale?: (item: GeneratedItem) => void;
  onFavorite?: (item: GeneratedItem) => void;
}

export const OutputStage: React.FC<OutputStageProps> = ({
  items,
  selectedSlot,
  onSelectSlot,
  progress,
  isGenerating,
  livePreviewEnabled,
  onToggleLivePreview,
  compactHeight,
  onToggleCompactHeight,
  telemetryText,
  onOpenLightbox,
  onSendToImg2Img,
  onSendToInpaint,
  onSendToUpscale,
  onFavorite,
}) => {
  const { t } = useI18n();
  const [gridView, setGridView] = useState(false);
  const [hoverZone, setHoverZone] = useState<"left" | "middle" | "right">("middle");
  const [copiedInfo, setCopiedInfo] = useState(false);
  const downRef = useRef<{ x: number; y: number } | null>(null);
  const swipeRef = useRef<{ x: number; y: number; swiped: boolean } | null>(null);
  const stripRef = useRef<HTMLDivElement | null>(null);

  const pct = progress ? Math.round(progress.progress * 100) : 0;
  const totalBatchImages = progress?.total_images || 0;
  const hasLiveSlot =
    isGenerating && (totalBatchImages <= 0 || items.length < totalBatchImages);
  const isViewingLive = hasLiveSlot && selectedSlot === "live";

  const safeIdx = items.length
    ? typeof selectedSlot === "number"
      ? Math.min(Math.max(0, selectedSlot), items.length - 1)
      : items.length - 1
    : 0;
  const current = !isViewingLive && items.length > 0 ? items[safeIdx] || null : null;
  const allUrls = items.map((it) => it.url);

  const displayCount = items.length + (hasLiveSlot ? 1 : 0);
  const activeDisplayPos = isViewingLive ? items.length : safeIdx;

  // Auto-scroll horizontal filmstrip (container-only, never hijacking vertical page scroll)
  useEffect(() => {
    const strip = stripRef.current;
    if (!strip || gridView || displayCount <= 1) return;
    const activeBtn = strip.querySelector<HTMLElement>('[data-active="true"]');
    if (!activeBtn) return;
    const pad = 18;
    const itemLeft = activeBtn.offsetLeft;
    const itemRight = itemLeft + activeBtn.offsetWidth;
    const viewLeft = strip.scrollLeft;
    const viewRight = viewLeft + strip.clientWidth;

    if (itemLeft - pad < viewLeft) {
      strip.scrollTo({
        left: Math.max(0, itemLeft - pad),
        behavior: "smooth",
      });
    } else if (itemRight + pad > viewRight) {
      strip.scrollTo({
        left: Math.min(
          Math.max(0, strip.scrollWidth - strip.clientWidth),
          itemRight + pad - strip.clientWidth
        ),
        behavior: "smooth",
      });
    }
  }, [activeDisplayPos, displayCount, gridView]);

  const stepSlot = (delta: number) => {
    if (displayCount <= 1) return;
    const nextPos = (activeDisplayPos + delta + displayCount) % displayCount;
    if (hasLiveSlot && nextPos === items.length) {
      onSelectSlot("live");
    } else {
      onSelectSlot(nextPos);
    }
  };

  const handleStageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (swipeRef.current?.swiped) {
      swipeRef.current = null;
      return;
    }
    if (gridView || displayCount === 0) return;
    if (
      downRef.current &&
      Math.hypot(e.clientX - downRef.current.x, e.clientY - downRef.current.y) > 14
    ) {
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width < 24) return;
    const relX = (e.clientX - rect.left) / rect.width;
    if (relX >= 0.25 && relX <= 0.75) {
      if (current) {
        onOpenLightbox(allUrls, safeIdx);
      }
    } else if (displayCount > 1) {
      stepSlot(relX < 0.25 ? -1 : 1);
    }
  };

  const handleStageMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width < 24) return;
    const relX = (e.clientX - rect.left) / rect.width;
    if (relX >= 0.25 && relX <= 0.75) setHoverZone("middle");
    else if (relX < 0.25) setHoverZone("left");
    else setHoverZone("right");
  };

  const copyInfotext = async () => {
    if (!current?.infotext) return;
    try {
      await navigator.clipboard.writeText(current.infotext);
      setCopiedInfo(true);
      setTimeout(() => setCopiedInfo(false), 1500);
    } catch {
      // ignore
    }
  };

  const totalLabelCount =
    isGenerating && totalBatchImages > items.length ? totalBatchImages : displayCount;

  return (
    <div className="@container flex flex-col gap-2.5">
      {/* Output Stage Container (Supports Full Height or Compact Height) */}
      <div
        className={`relative w-full ${
          compactHeight
            ? "h-[clamp(280px,36dvh,360px)] sm:h-[360px]"
            : "h-[clamp(620px,74dvh,750px)] sm:h-[660px]"
        } rounded-2xl bg-[#f7f8fa] dark:bg-[#13161d] border border-[#e6e8ee] dark:border-[#232834] overflow-hidden flex flex-col transition-[height] duration-200`}
      >
        {/* Unified Top HUD: Progress Hairline + Left Info + Center Step + Right Controls */}
        <div className="absolute inset-x-0 top-0 z-20 pointer-events-none">
          {isGenerating && (
            <div className="h-1 w-full bg-blue-500/15 overflow-hidden">
              <div
                className="h-full bg-[#1a73e8] dark:bg-[#3b82f6] transition-all duration-200"
                style={{ width: `${Math.max(4, pct)}%` }}
              />
            </div>
          )}

          <div className="px-2.5 pt-2.5 flex flex-wrap items-center justify-between gap-1.5">
            {isViewingLive ? (
              <span className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full bg-white/88 dark:bg-[#181c24]/88 backdrop-blur-md border border-blue-200/70 dark:border-blue-500/30 px-2.5 py-1 text-[11.5px] font-medium text-[#1a73e8] dark:text-blue-400 shadow-2xs">
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#1a73e8] animate-pulse" />
                <span>
                  {totalLabelCount > 1 ? `${items.length + 1} / ${totalLabelCount} · ` : ""}
                  {t("生成中", "Generating")}
                </span>
              </span>
            ) : current ? (
              <span className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full bg-white/88 dark:bg-[#181c24]/88 backdrop-blur-md border border-black/8 dark:border-white/10 px-2.5 py-1 text-[11.5px] font-medium text-gray-600 dark:text-gray-300 shadow-2xs">
                {totalLabelCount > 1 ? `${safeIdx + 1} / ${totalLabelCount} · ` : ""}
                {current.width}×{current.height}
              </span>
            ) : (
              <span />
            )}

            {isGenerating && (
              <div className="pointer-events-auto rounded-full bg-white/92 dark:bg-[#181c26]/92 backdrop-blur-md border border-blue-200/70 dark:border-blue-500/30 px-2.5 py-1 text-[11.5px] font-mono text-[#1a73e8] dark:text-blue-400 shadow-2xs flex items-center gap-1.5">
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#1a73e8] animate-pulse" />
                <span>
                  {totalBatchImages > 1
                    ? `${t("已完成", "Done")} ${items.length}/${totalBatchImages} · `
                    : ""}
                  {progress && progress.sampling_steps > 0
                    ? `Step ${progress.sampling_step}/${progress.sampling_steps} (${pct}%)`
                    : t("生成中...", "Generating...")}
                </span>
              </div>
            )}

            <div className="pointer-events-auto flex items-center gap-1.5 ml-auto sm:ml-0">
              {displayCount > 1 && (
                <button
                  type="button"
                  onClick={() => setGridView((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-full bg-white/88 dark:bg-[#181c24]/88 backdrop-blur-md border border-black/8 dark:border-white/10 px-2.5 py-1 text-[11.5px] font-medium text-gray-700 dark:text-gray-200 hover:bg-white dark:hover:bg-[#222733] transition cursor-pointer"
                >
                  <LayoutGrid className="w-3.5 h-3.5" />
                  <span>
                    {gridView ? t("单图", "Single") : `${t("网格", "Grid")} (${displayCount})`}
                  </span>
                </button>
              )}

              <button
                type="button"
                onClick={onToggleLivePreview}
                title={
                  livePreviewEnabled
                    ? t("实时预览：已开启（点击关闭）", "Live preview: On (click to disable)")
                    : t("实时预览：已关闭（点击开启）", "Live preview: Off (click to enable)")
                }
                className={`inline-flex items-center gap-1 rounded-full backdrop-blur-md border px-2.5 py-1 text-[11.5px] font-medium transition cursor-pointer ${
                  livePreviewEnabled
                    ? "bg-white/88 dark:bg-[#181c24]/88 border-black/8 dark:border-white/10 text-gray-700 dark:text-gray-200 hover:bg-white dark:hover:bg-[#222733]"
                    : "bg-gray-200/80 dark:bg-white/6 border-black/6 dark:border-white/8 text-gray-400 dark:text-gray-500 hover:text-gray-600 dark:hover:text-gray-300"
                }`}
              >
                {livePreviewEnabled ? (
                  <Eye className="w-3.5 h-3.5 text-[#1a73e8] dark:text-blue-400" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5" />
                )}
                <span className={`hidden sm:inline ${livePreviewEnabled ? "" : "line-through"}`}>
                  {t("预览", "Preview")}
                </span>
              </button>

              <button
                type="button"
                onClick={onToggleCompactHeight}
                title={
                  compactHeight
                    ? t("展开预览框高度", "Expand stage height")
                    : t("收紧预览框高度", "Compact stage height")
                }
                className={`inline-flex items-center gap-1 rounded-full backdrop-blur-md border px-2.5 py-1 text-[11.5px] font-medium transition cursor-pointer ${
                  compactHeight
                    ? "bg-[#eef3fe]/92 dark:bg-blue-500/20 border-[#1a73e8]/30 text-[#1967d2] dark:text-blue-300"
                    : "bg-white/88 dark:bg-[#181c24]/88 border-black/8 dark:border-white/10 text-gray-600 dark:text-gray-300 hover:bg-white dark:hover:bg-[#222733]"
                }`}
              >
                {compactHeight ? (
                  <ChevronsUpDown className="w-3.5 h-3.5" />
                ) : (
                  <ChevronsDownUp className="w-3.5 h-3.5" />
                )}
                <span className="hidden sm:inline">
                  {compactHeight ? t("展开", "Expand") : t("紧凑", "Compact")}
                </span>
              </button>
            </div>
          </div>
        </div>

        {/* Content Body */}
        {displayCount === 0 ? (
          <div className="flex-1 flex flex-col items-center justify-center text-center px-6 text-gray-400 dark:text-gray-500">
            <div className="w-10 h-10 rounded-2xl bg-white dark:bg-[#1a1e28] border border-gray-200/80 dark:border-white/8 flex items-center justify-center mb-2.5 shadow-2xs">
              <Sparkles className="w-4.5 h-4.5 text-[#1a73e8] dark:text-blue-400" />
            </div>
            <p className="text-xs font-medium text-gray-400 dark:text-gray-500">
              {t("暂无输出图像", "No output image")}
            </p>
          </div>
        ) : gridView ? (
          <div className="flex-1 overflow-y-auto p-3 pt-12">
            <div className="grid grid-cols-[repeat(auto-fill,minmax(112px,1fr))] sm:grid-cols-[repeat(auto-fill,minmax(142px,1fr))] gap-2.5">
              {items.map((it, idx) => (
                <button
                  key={`${it.filename}-${idx}`}
                  type="button"
                  onClick={() => {
                    onSelectSlot(idx);
                    setGridView(false);
                  }}
                  className={`group relative aspect-[2/3] rounded-xl overflow-hidden bg-white dark:bg-[#181b23] border transition cursor-pointer ${
                    !isViewingLive && idx === safeIdx
                      ? "border-2 border-[#1a73e8] dark:border-blue-400"
                      : "border-gray-200/80 dark:border-white/10 hover:border-gray-300"
                  }`}
                >
                  <img
                    src={it.thumb_url || it.url}
                    alt={it.filename}
                    loading="lazy"
                    className="w-full h-full object-contain"
                  />
                  <span className="absolute bottom-1.5 right-1.5 rounded bg-black/55 px-1.5 py-0.5 text-[10px] font-mono text-white">
                    #{idx + 1}
                  </span>
                </button>
              ))}

              {hasLiveSlot && (
                <button
                  type="button"
                  onClick={() => {
                    onSelectSlot("live");
                    setGridView(false);
                  }}
                  className={`group relative aspect-[2/3] rounded-xl overflow-hidden bg-white dark:bg-[#181b23] border transition cursor-pointer flex items-center justify-center ${
                    isViewingLive
                      ? "border-2 border-[#1a73e8] dark:border-blue-400"
                      : "border-blue-300/70 dark:border-blue-500/30 hover:border-[#1a73e8]"
                  }`}
                >
                  {livePreviewEnabled && progress?.preview_url ? (
                    <img
                      src={progress.preview_url}
                      alt="Live"
                      className="w-full h-full object-contain opacity-90"
                    />
                  ) : (
                    <Sparkles className="w-5 h-5 text-[#1a73e8] animate-pulse" />
                  )}
                  <span className="absolute bottom-1.5 right-1.5 inline-flex items-center gap-1 rounded bg-[#1a73e8]/90 px-1.5 py-0.5 text-[10px] font-mono text-white">
                    <span className="w-1.5 h-1.5 rounded-full bg-white animate-pulse" />
                    #{items.length + 1}
                  </span>
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            <div
              onPointerDown={(e) => {
                downRef.current = { x: e.clientX, y: e.clientY };
              }}
              onTouchStart={(e) => {
                if (e.touches.length === 1) {
                  swipeRef.current = {
                    x: e.touches[0].clientX,
                    y: e.touches[0].clientY,
                    swiped: false,
                  };
                } else {
                  swipeRef.current = null;
                }
              }}
              onTouchEnd={(e) => {
                const sw = swipeRef.current;
                if (sw && e.changedTouches.length === 1 && displayCount > 1) {
                  const dx = e.changedTouches[0].clientX - sw.x;
                  const dy = e.changedTouches[0].clientY - sw.y;
                  if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.5) {
                    sw.swiped = true;
                    stepSlot(dx < 0 ? 1 : -1);
                  }
                }
              }}
              onMouseMove={handleStageMouseMove}
              onMouseLeave={() => setHoverZone("middle")}
              onClick={handleStageClick}
              className={`relative flex-1 min-h-0 w-full flex items-center justify-center p-1.5 ${
                hoverZone === "middle"
                  ? current
                    ? "cursor-zoom-in"
                    : "cursor-default"
                  : displayCount > 1
                  ? "cursor-pointer"
                  : "cursor-default"
              }`}
            >
              {/* Background Left / Right Arrows (z-0, naturally occluded by the rendered image at z-[1]) */}
              {displayCount > 1 && (
                <div
                  aria-hidden="true"
                  className="absolute inset-0 z-0 pointer-events-none flex items-center justify-between"
                >
                  <div className="w-1/4 h-full flex items-center justify-center">
                    <ChevronLeft
                      className={`w-8 h-8 transition-colors duration-150 ${
                        hoverZone === "left"
                          ? "text-gray-400 dark:text-gray-500"
                          : "text-gray-300/85 dark:text-white/14"
                      }`}
                    />
                  </div>
                  <div className="w-1/4 h-full flex items-center justify-center">
                    <ChevronRight
                      className={`w-8 h-8 transition-colors duration-150 ${
                        hoverZone === "right"
                          ? "text-gray-400 dark:text-gray-500"
                          : "text-gray-300/85 dark:text-white/14"
                      }`}
                    />
                  </div>
                </div>
              )}

              {isViewingLive ? (
                livePreviewEnabled && progress?.preview_url ? (
                  <img
                    src={progress.preview_url}
                    alt="Live Preview"
                    className="relative z-[1] w-full h-full object-contain rounded-lg opacity-95"
                  />
                ) : (
                  <div className="relative z-[1] flex flex-col items-center justify-center text-gray-400 gap-2">
                    <Sparkles className="w-5 h-5 text-[#1a73e8] animate-pulse" />
                    {!livePreviewEnabled && (
                      <span className="text-xs text-gray-400 dark:text-gray-500">
                        {t("实时预览已关闭", "Live preview off")}
                      </span>
                    )}
                  </div>
                )
              ) : (
                current && (
                  <img
                    src={current.url}
                    alt={current.filename}
                    style={{ WebkitTouchCallout: "default" } as React.CSSProperties}
                    className="relative z-[1] w-full h-full object-contain"
                  />
                )
              )}
            </div>

            {/* Filmstrip including Finished Images + Selectable Live-Generating Slot */}
            {displayCount > 1 && (
              <div
                ref={stripRef}
                className="relative h-14 px-2.5 py-1.5 border-t border-gray-200/70 dark:border-white/8 bg-white/70 dark:bg-[#161922]/80 flex items-center gap-2 overflow-x-auto"
              >
                {items.map((it, idx) => {
                  const isActive = !isViewingLive && idx === safeIdx;
                  return (
                    <button
                      key={`${it.filename}-strip-${idx}`}
                      type="button"
                      data-active={isActive ? "true" : undefined}
                      onClick={() => onSelectSlot(idx)}
                      className={`h-10 w-10 flex-shrink-0 rounded-lg overflow-hidden border transition cursor-pointer ${
                        isActive
                          ? "border-2 border-[#1a73e8] scale-105"
                          : "border-gray-200 dark:border-white/10 opacity-70 hover:opacity-100"
                      }`}
                    >
                      <img
                        src={it.thumb_url || it.url}
                        alt=""
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                    </button>
                  );
                })}

                {hasLiveSlot && (
                  <button
                    type="button"
                    data-active={isViewingLive ? "true" : undefined}
                    onClick={() => onSelectSlot("live")}
                    title={`${t("正在生成", "Generating")} #${items.length + 1}`}
                    className={`relative h-10 w-10 flex-shrink-0 rounded-lg overflow-hidden border transition cursor-pointer flex items-center justify-center bg-white dark:bg-[#1b2030] ${
                      isViewingLive
                        ? "border-2 border-[#1a73e8] scale-105"
                        : "border-blue-300 dark:border-blue-500/40 opacity-85 hover:opacity-100"
                    }`}
                  >
                    {livePreviewEnabled && progress?.preview_url ? (
                      <img
                        src={progress.preview_url}
                        alt=""
                        className="w-full h-full object-cover opacity-90"
                      />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5 text-[#1a73e8] animate-pulse" />
                    )}
                    <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-[#1a73e8] ring-1 ring-white dark:ring-[#161922] animate-pulse" />
                  </button>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {/* Action Toolbar for Completed Image (Auto-hides Copy & Download when container is narrow to prevent 2-row wrap) */}
      {current && (
        <div className="flex items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            {onSendToImg2Img && (
              <button
                type="button"
                onClick={() => onSendToImg2Img(current)}
                className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-xs font-medium text-gray-700 dark:text-gray-200 transition cursor-pointer"
              >
                <ImageIcon className="w-3.5 h-3.5 text-gray-500" />
                <span>{t("图生图", "img2img")}</span>
              </button>
            )}
            {onSendToInpaint && (
              <button
                type="button"
                onClick={() => onSendToInpaint(current)}
                className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-xs font-medium text-gray-700 dark:text-gray-200 transition cursor-pointer"
              >
                <Paintbrush className="w-3.5 h-3.5 text-gray-500" />
                <span>{t("局部重绘", "Inpaint")}</span>
              </button>
            )}
            {onSendToUpscale && (
              <button
                type="button"
                onClick={() => onSendToUpscale(current)}
                className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-xs font-medium text-gray-700 dark:text-gray-200 transition cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5 text-gray-500" />
                <span>{t("超分", "Upscale")}</span>
              </button>
            )}
            {onFavorite && current.path && (
              <button
                type="button"
                onClick={() => onFavorite(current)}
                className={`inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border text-xs font-medium transition cursor-pointer ${
                  current.is_favorite
                    ? "border-amber-300 dark:border-amber-500/40 bg-amber-50/85 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-gray-700 dark:text-gray-200"
                }`}
              >
                <Star
                  className={`w-3.5 h-3.5 ${
                    current.is_favorite
                      ? "fill-amber-400 text-amber-500"
                      : "text-gray-500"
                  }`}
                />
                <span>
                  {current.is_favorite
                    ? t("已收藏", "Favorited")
                    : t("收藏", "Favorite")}
                </span>
              </button>
            )}
          </div>

          <div className="hidden @[560px]:flex items-center gap-1.5 flex-shrink-0">
            {current.infotext && (
              <button
                type="button"
                onClick={copyInfotext}
                className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-xs font-medium text-gray-700 dark:text-gray-200 transition cursor-pointer"
              >
                {copiedInfo ? (
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-gray-500" />
                )}
                <span>{copiedInfo ? t("已复制参数", "Copied") : t("复制参数", "Copy Params")}</span>
              </button>
            )}
            <a
              href={`${current.url}${current.url.includes("?") ? "&" : "?"}download=1`}
              download={current.filename}
              className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-[#e5e7eb] dark:border-[#282e3c] bg-white dark:bg-[#171a22] hover:bg-[#f4f5f7] dark:hover:bg-[#202430] text-xs font-medium text-gray-700 dark:text-gray-200 transition"
            >
              <Download className="w-3.5 h-3.5 text-gray-500" />
              <span>{t("原图", "Original")}</span>
            </a>
          </div>
        </div>
      )}

      {/* Compact Telemetry */}
      {telemetryText && (
        <div className="text-xs text-gray-500 dark:text-gray-400 font-mono flex flex-wrap items-center gap-1.5 px-0.5">
          {telemetryText}
        </div>
      )}
    </div>
  );
};
