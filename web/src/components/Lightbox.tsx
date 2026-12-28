import React, { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Download, Minimize2, ScanSearch, Star, X } from "lucide-react";
import { useI18n } from "../i18n";

export interface LightboxItemMeta {
  url: string;
  path?: string;
  filename?: string;
  is_favorite?: boolean;
}

interface LightboxProps {
  urls: string[];
  items?: LightboxItemMeta[];
  initialIndex: number;
  onIndexChange?: (idx: number) => void;
  onToggleFavorite?: (idx: number) => void;
  onClose: () => void;
}

export const Lightbox: React.FC<LightboxProps> = ({
  urls,
  items,
  initialIndex,
  onIndexChange,
  onToggleFavorite,
  onClose,
}) => {
  const { t } = useI18n();
  const [curIdx, setCurIdx] = useState(() =>
    Math.min(Math.max(0, initialIndex), Math.max(0, urls.length - 1))
  );
  const [hoverZone, setHoverZone] = useState<"left" | "middle" | "right">("middle");
  const [natSize, setNatSize] = useState({ w: 0, h: 0 });
  const [transform, setTransform] = useState({ scale: 1, fitScale: 1, x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef(transform);
  stateRef.current = transform;
  const natRef = useRef(natSize);
  natRef.current = natSize;

  const closeTimerRef = useRef<number | null>(null);
  const lastTapRef = useRef({ time: 0, x: 0, y: 0 });
  const lastTouchTsRef = useRef(0);
  const mouseRef = useRef({ down: false, moved: false, sx: 0, sy: 0, px: 0, py: 0 });
  const touchRef = useRef<{
    sx: number;
    sy: number;
    px: number;
    py: number;
    time: number;
    moved: boolean;
    multi: boolean;
    pinchDist: number;
    pinchScale: number;
    midX: number;
    midY: number;
  } | null>(null);

  const clearCloseTimer = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const fitToScreen = useCallback((w: number, h: number) => {
    const el = stageRef.current;
    const vw = el?.clientWidth || window.innerWidth;
    const vh = el?.clientHeight || window.innerHeight;
    if (!w || !h) return;
    const fs = Math.min(vw / w, vh / h) || 1;
    setTransform({
      scale: fs,
      fitScale: fs,
      x: (vw - w * fs) * 0.5,
      y: (vh - h * fs) * 0.5,
    });
  }, []);

  const zoomAt = useCallback((targetScale: number, cx: number, cy: number) => {
    const { scale, fitScale, x, y } = stateRef.current;
    if (!natRef.current.w) return;
    const minS = fitScale * 0.5;
    const maxS = Math.max(fitScale * 8, 5);
    const nextS = Math.min(Math.max(targetScale, minS), maxS);
    setTransform({
      scale: nextS,
      fitScale,
      x: cx - ((cx - x) / scale) * nextS,
      y: cy - ((cy - y) / scale) * nextS,
    });
  }, []);

  const toggleDetailZoom = useCallback(
    (cx: number, cy: number) => {
      const { scale, fitScale } = stateRef.current;
      if (scale > fitScale * 1.08) {
        fitToScreen(natRef.current.w, natRef.current.h);
      } else {
        // Jump to exact 1:1 (100% native pixels); if image is already smaller than viewport, zoom 2x
        const target = fitScale >= 0.92 ? fitScale * 2.0 : 1.0;
        zoomAt(target, cx, cy);
      }
    },
    [fitToScreen, zoomAt]
  );

  const onIndexChangeRef = useRef(onIndexChange);
  onIndexChangeRef.current = onIndexChange;

  useEffect(() => {
    onIndexChangeRef.current?.(curIdx);
  }, [curIdx]);

  const stepImage = useCallback(
    (delta: number) => {
      if (urls.length <= 1) return;
      clearCloseTimer();
      setCurIdx((p) => (p + delta + urls.length) % urls.length);
    },
    [urls.length]
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepImage(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepImage(1);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => {
      clearCloseTimer();
      window.removeEventListener("keydown", onKey, true);
    };
  }, [onClose, stepImage]);

  const handleCleanTap = useCallback(
    (cx: number, cy: number) => {
      const { scale, fitScale, x, y } = stateRef.current;
      const { w, h } = natRef.current;
      const vw = stageRef.current?.clientWidth || window.innerWidth;
      const relX = vw > 0 ? cx / vw : 0.5;
      const isAtFit = scale <= fitScale * 1.08;
      const inside = cx >= x && cx <= x + w * scale && cy >= y && cy <= y + h * scale;

      // At fit scale: Left 1/4 = Prev, Right 1/4 = Next, Middle 1/2 = Exit Fullscreen (double-tap = 2.4x zoom)
      if (isAtFit) {
        if (relX < 0.25) {
          if (urls.length > 1) {
            stepImage(-1);
          } else if (!inside) {
            onClose();
          }
          return;
        }
        if (relX > 0.75) {
          if (urls.length > 1) {
            stepImage(1);
          } else if (!inside) {
            onClose();
          }
          return;
        }
        if (!inside) {
          onClose();
          return;
        }
        const now = Date.now();
        if (
          now - lastTapRef.current.time < 250 &&
          Math.hypot(cx - lastTapRef.current.x, cy - lastTapRef.current.y) < 36
        ) {
          clearCloseTimer();
          lastTapRef.current = { time: 0, x: 0, y: 0 };
          toggleDetailZoom(cx, cy);
          return;
        }
        lastTapRef.current = { time: now, x: cx, y: cy };
        clearCloseTimer();
        closeTimerRef.current = window.setTimeout(() => {
          closeTimerRef.current = null;
          onClose();
        }, 210);
        return;
      }

      // When zoomed in (>1.08x): tapping backdrop closes, double-tapping image resets fit
      if (!inside) {
        onClose();
        return;
      }
      const now = Date.now();
      if (
        now - lastTapRef.current.time < 250 &&
        Math.hypot(cx - lastTapRef.current.x, cy - lastTapRef.current.y) < 36
      ) {
        clearCloseTimer();
        lastTapRef.current = { time: 0, x: 0, y: 0 };
        toggleDetailZoom(cx, cy);
        return;
      }
      lastTapRef.current = { time: now, x: cx, y: cy };
    },
    [onClose, stepImage, toggleDetailZoom, urls.length]
  );

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
      zoomAt(stateRef.current.scale * factor, e.clientX, e.clientY);
    };

    const onTouchStart = (e: TouchEvent) => {
      lastTouchTsRef.current = Date.now();
      if (e.touches.length >= 2) {
        // Two-finger pinch: prevent browser viewport zoom, cancel any pending single-tap close
        if (e.cancelable) e.preventDefault();
        clearCloseTimer();
        const t0 = e.touches[0];
        const t1 = e.touches[1];
        touchRef.current = {
          sx: 0,
          sy: 0,
          px: stateRef.current.x,
          py: stateRef.current.y,
          time: Date.now(),
          moved: true,
          multi: true,
          pinchDist: Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY) || 1,
          pinchScale: stateRef.current.scale,
          midX: (t0.clientX + t1.clientX) * 0.5,
          midY: (t0.clientY + t1.clientY) * 0.5,
        };
      } else if (e.touches.length === 1) {
        // Single-finger touch: DO NOT call preventDefault() here so iOS Safari native long-press "Save to Photos" works!
        const t = e.touches[0];
        touchRef.current = {
          sx: t.clientX,
          sy: t.clientY,
          px: stateRef.current.x,
          py: stateRef.current.y,
          time: Date.now(),
          moved: false,
          multi: false,
          pinchDist: 1,
          pinchScale: stateRef.current.scale,
          midX: 0,
          midY: 0,
        };
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      lastTouchTsRef.current = Date.now();
      const tr = touchRef.current;
      if (!tr) return;
      if (e.touches.length >= 2) {
        if (e.cancelable) e.preventDefault();
        tr.multi = true;
        const t0 = e.touches[0];
        const t1 = e.touches[1];
        const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY) || 1;
        const { fitScale } = stateRef.current;
        const nextS = Math.min(
          Math.max(tr.pinchScale * (dist / tr.pinchDist), fitScale * 0.5),
          Math.max(fitScale * 8, 5)
        );
        const curMidX = (t0.clientX + t1.clientX) * 0.5;
        const curMidY = (t0.clientY + t1.clientY) * 0.5;
        const ax = (tr.midX - tr.px) / tr.pinchScale;
        const ay = (tr.midY - tr.py) / tr.pinchScale;
        setTransform({
          scale: nextS,
          fitScale,
          x: curMidX - ax * nextS,
          y: curMidY - ay * nextS,
        });
      } else if (e.touches.length === 1 && !tr.multi) {
        const t = e.touches[0];
        const dx = t.clientX - tr.sx;
        const dy = t.clientY - tr.sy;
        // Allow <=10px thumb tremor without cancelling iOS native long-press callout
        if (Math.hypot(dx, dy) > 10) {
          tr.moved = true;
        }
        if (tr.moved) {
          if (e.cancelable) e.preventDefault();
          if (stateRef.current.scale > stateRef.current.fitScale * 1.04) {
            setTransform((prev) => ({ ...prev, x: tr.px + dx, y: tr.py + dy }));
          }
        }
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      lastTouchTsRef.current = Date.now();
      const tr = touchRef.current;
      if (e.touches.length === 0 && tr) {
        if (tr.multi) {
          if (e.cancelable) e.preventDefault();
          if (stateRef.current.scale < stateRef.current.fitScale) {
            fitToScreen(natRef.current.w, natRef.current.h);
          }
        } else if (e.changedTouches.length === 1) {
          const ct = e.changedTouches[0];
          const dx = ct.clientX - tr.sx;
          const dy = ct.clientY - tr.sy;
          const elapsed = Date.now() - tr.time;
          // Only treat quick taps (<300ms) as tap/double-tap; long-press (>=300ms) stays open for iOS image save sheet
          if (!tr.moved && elapsed < 300) {
            if (e.cancelable) e.preventDefault();
            handleCleanTap(ct.clientX, ct.clientY);
          } else if (
            tr.moved &&
            stateRef.current.scale <= stateRef.current.fitScale * 1.05 &&
            urls.length > 1 &&
            Math.abs(dx) > 64 &&
            Math.abs(dx) > Math.abs(dy) * 1.7
          ) {
            if (e.cancelable) e.preventDefault();
            stepImage(dx < 0 ? 1 : -1);
          }
        }
        touchRef.current = null;
      }
    };

    const onTouchCancel = () => {
      // Fired by iOS Safari when native "Save to Photos" preview sheet takes over the touch
      lastTouchTsRef.current = Date.now();
      clearCloseTimer();
      touchRef.current = null;
    };

    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("touchstart", onTouchStart, { passive: false });
    el.addEventListener("touchmove", onTouchMove, { passive: false });
    el.addEventListener("touchend", onTouchEnd, { passive: false });
    el.addEventListener("touchcancel", onTouchCancel);
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("touchstart", onTouchStart);
      el.removeEventListener("touchmove", onTouchMove);
      el.removeEventListener("touchend", onTouchEnd);
      el.removeEventListener("touchcancel", onTouchCancel);
    };
  }, [fitToScreen, handleCleanTap, stepImage, urls.length, zoomAt]);

  const currentUrl = urls[curIdx] || "";
  const curMeta = items?.[curIdx];
  const canFavorite = Boolean(onToggleFavorite && curMeta?.path);
  const isFavorited = Boolean(curMeta?.is_favorite);
  const downloadUrl = currentUrl
    ? `${currentUrl}${currentUrl.includes("?") ? "&" : "?"}download=1`
    : "";
  const isZoomed = transform.scale > transform.fitScale * 1.08;
  const pct = Math.round(transform.scale * 100);

  return (
    <div className="fixed inset-0 z-[100] bg-black/92 backdrop-blur-md overscroll-none overflow-hidden">
      {/* Top Floating HUD */}
      <div className="absolute top-3 left-3.5 right-3.5 z-10 flex items-center justify-between pointer-events-none select-none">
        <div className="pointer-events-auto rounded-full bg-white/12 backdrop-blur-md border border-white/15 px-3 py-1 text-xs font-mono text-white/90">
          {urls.length > 1 ? `${curIdx + 1}/${urls.length} · ` : ""}
          {natSize.w > 0 ? `${natSize.w}×${natSize.h} · ` : ""}
          {pct}%
        </div>
        <div className="pointer-events-auto flex items-center gap-2">
          <button
            type="button"
            onClick={() =>
              toggleDetailZoom(
                (stageRef.current?.clientWidth || window.innerWidth) * 0.5,
                (stageRef.current?.clientHeight || window.innerHeight) * 0.5
              )
            }
            title={
              isZoomed
                ? t("恢复适应屏幕", "Fit to screen")
                : t("按 1:1 原始像素查看", "View 1:1 actual pixels")
            }
            className="inline-flex items-center gap-1.5 h-9 px-3 rounded-full bg-white/14 hover:bg-white/24 border border-white/20 text-xs font-medium text-white transition cursor-pointer"
          >
            {isZoomed ? (
              <>
                <Minimize2 className="w-3.5 h-3.5" />
                <span>{t("适配", "Fit")}</span>
              </>
            ) : (
              <>
                <ScanSearch className="w-3.5 h-3.5" />
                <span className="font-mono">1:1</span>
              </>
            )}
          </button>
          {canFavorite && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onToggleFavorite?.(curIdx);
              }}
              title={
                isFavorited
                  ? t("已收藏（点击取消收藏）", "Favorited (click to remove)")
                  : t("收藏图片", "Save to Favorites")
              }
              className={`inline-flex items-center justify-center w-9 h-9 rounded-full border transition cursor-pointer ${
                isFavorited
                  ? "bg-amber-500/28 hover:bg-amber-500/38 border-amber-400/55 text-amber-300"
                  : "bg-white/14 hover:bg-white/24 border-white/20 text-white"
              }`}
            >
              <Star
                className={`w-4 h-4 ${
                  isFavorited ? "fill-amber-400 text-amber-400" : ""
                }`}
              />
            </button>
          )}
          <a
            href={downloadUrl}
            download
            onClick={(e) => e.stopPropagation()}
            className="inline-flex items-center justify-center w-9 h-9 rounded-full bg-white/14 hover:bg-white/24 border border-white/20 text-white transition"
            title={t("下载原图 PNG", "Download original PNG")}
          >
            <Download className="w-4 h-4" />
          </a>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center justify-center w-9 h-9 rounded-full bg-white/14 hover:bg-white/24 border border-white/20 text-white transition cursor-pointer"
            title={t("关闭 (Esc)", "Close (Esc)")}
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Prev / Next Navigation */}
      {urls.length > 1 && (
        <>
          <button
            type="button"
            onClick={() => stepImage(-1)}
            className="absolute left-3 top-1/2 -translate-y-1/2 z-10 w-10 h-10 rounded-full bg-white/14 hover:bg-white/25 border border-white/18 flex items-center justify-center text-white transition cursor-pointer select-none"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <button
            type="button"
            onClick={() => stepImage(1)}
            className="absolute right-3 top-1/2 -translate-y-1/2 z-10 w-10 h-10 rounded-full bg-white/14 hover:bg-white/25 border border-white/18 flex items-center justify-center text-white transition cursor-pointer select-none"
          >
            <ChevronRight className="w-5 h-5" />
          </button>
        </>
      )}

      {/* Interactive Zoom Stage (iOS native long-press callout preserved on <img>!) */}
      <div
        ref={stageRef}
        className={`absolute inset-0 w-full h-full overflow-hidden overscroll-none ${
          dragging
            ? "cursor-grabbing"
            : isZoomed
            ? "cursor-grab"
            : hoverZone === "middle"
            ? "cursor-zoom-out"
            : urls.length > 1
            ? "cursor-pointer"
            : "cursor-zoom-out"
        }`}
        onMouseDown={(e) => {
          if (Date.now() - lastTouchTsRef.current < 1200 || e.button !== 0) return;
          e.preventDefault();
          mouseRef.current = {
            down: true,
            moved: false,
            sx: e.clientX,
            sy: e.clientY,
            px: transform.x,
            py: transform.y,
          };
          setDragging(true);
        }}
        onMouseMove={(e) => {
          const vw = e.currentTarget.clientWidth || window.innerWidth;
          if (vw > 0) {
            const relX = e.clientX / vw;
            if (relX >= 0.25 && relX <= 0.75) setHoverZone("middle");
            else if (relX < 0.25) setHoverZone("left");
            else setHoverZone("right");
          }
          const m = mouseRef.current;
          if (!m.down) return;
          const dx = e.clientX - m.sx;
          const dy = e.clientY - m.sy;
          if (Math.hypot(dx, dy) > 6) m.moved = true;
          if (m.moved) {
            setTransform((prev) => ({ ...prev, x: m.px + dx, y: m.py + dy }));
          }
        }}
        onMouseUp={(e) => {
          const m = mouseRef.current;
          if (!m.down) return;
          m.down = false;
          setDragging(false);
          if (!m.moved) handleCleanTap(e.clientX, e.clientY);
        }}
      >
        <img
          src={currentUrl}
          alt="Output"
          draggable={false}
          onLoad={(e) => {
            const im = e.currentTarget;
            const w = im.naturalWidth || 1024;
            const h = im.naturalHeight || 1536;
            setNatSize({ w, h });
            fitToScreen(w, h);
          }}
          style={
            {
              width: natSize.w > 0 ? `${natSize.w}px` : "auto",
              height: natSize.h > 0 ? `${natSize.h}px` : "auto",
              maxWidth: "none",
              maxHeight: "none",
              transformOrigin: "0 0",
              transform: `translate3d(${transform.x}px, ${transform.y}px, 0) scale(${transform.scale})`,
              WebkitTouchCallout: "default",
            } as React.CSSProperties
          }
          className="absolute left-0 top-0 pointer-events-auto rounded shadow-2xl"
        />
      </div>
    </div>
  );
};
