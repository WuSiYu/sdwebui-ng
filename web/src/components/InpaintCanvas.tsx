import React, { useCallback, useEffect, useRef, useState } from "react";
import { Brush, Eraser, Hand, Maximize, Trash2, Undo2, Upload } from "lucide-react";
import { useI18n } from "../i18n";

interface InpaintCanvasProps {
  backgroundUrl: string | null;
  onBackgroundUpload: (dataUrl: string, width: number, height: number) => void;
  onMaskChange: (binaryMaskDataUrl: string | null) => void;
}

export const InpaintCanvas: React.FC<InpaintCanvasProps> = ({
  backgroundUrl,
  onBackgroundUpload,
  onMaskChange,
}) => {
  const { t } = useI18n();
  const [tool, setTool] = useState<"brush" | "eraser" | "pan">("brush");
  const [brushSize, setBrushSize] = useState(48);
  const [maskOpacity, setMaskOpacity] = useState(55);
  const [imgDim, setImgDim] = useState({ w: 0, h: 0 });
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 });

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const bgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const viewRef = useRef(view);
  viewRef.current = view;
  const dimRef = useRef(imgDim);
  dimRef.current = imgDim;
  const toolRef = useRef(tool);
  toolRef.current = tool;
  const brushRef = useRef(brushSize);
  brushRef.current = brushSize;

  const undoStackRef = useRef<ImageData[]>([]);
  const loadedUrlRef = useRef<string | null>(null);

  const fitToViewport = useCallback((w: number, h: number) => {
    const vp = viewportRef.current;
    if (!vp || !w || !h) return;
    const rect = vp.getBoundingClientRect();
    const vw = rect.width || 600;
    const vh = rect.height || 460;
    const sc = Math.max(0.08, Math.min((vw - 16) / w, (vh - 16) / h, 1.5));
    setView({
      scale: sc,
      x: (vw - w * sc) * 0.5,
      y: (vh - h * sc) * 0.5,
    });
  }, []);

  const exportBinaryMask = useCallback(() => {
    const { w, h } = dimRef.current;
    const mCanvas = maskCanvasRef.current;
    if (!w || !h || !mCanvas) {
      onMaskChange(null);
      return;
    }
    const mCtx = mCanvas.getContext("2d", { willReadFrequently: true });
    if (!mCtx) return;
    const src = mCtx.getImageData(0, 0, w, h).data;
    const bin = document.createElement("canvas");
    bin.width = w;
    bin.height = h;
    const bCtx = bin.getContext("2d");
    if (!bCtx) return;
    const outImg = bCtx.createImageData(w, h);
    const dst = outImg.data;
    let anyWhite = false;
    for (let i = 0; i < src.length; i += 4) {
      const v = src[i + 3] > 16 ? 255 : 0;
      if (v) anyWhite = true;
      dst[i] = v;
      dst[i + 1] = v;
      dst[i + 2] = v;
      dst[i + 3] = 255;
    }
    if (!anyWhite) {
      onMaskChange(null);
      return;
    }
    bCtx.putImageData(outImg, 0, 0);
    onMaskChange(bin.toDataURL("image/png"));
  }, [onMaskChange]);

  const pushUndo = useCallback(() => {
    const { w, h } = dimRef.current;
    const mCtx = maskCanvasRef.current?.getContext("2d", { willReadFrequently: true });
    if (!w || !h || !mCtx) return;
    if (undoStackRef.current.length >= 12) undoStackRef.current.shift();
    undoStackRef.current.push(mCtx.getImageData(0, 0, w, h));
  }, []);

  const paintSegment = useCallback((p0: { x: number; y: number }, p1: { x: number; y: number }) => {
    const { w, h } = dimRef.current;
    const mCtx = maskCanvasRef.current?.getContext("2d", { willReadFrequently: true });
    if (!w || !h || !mCtx) return;
    mCtx.save();
    mCtx.lineCap = "round";
    mCtx.lineJoin = "round";
    mCtx.lineWidth = brushRef.current;
    if (toolRef.current === "eraser") {
      mCtx.globalCompositeOperation = "destination-out";
      mCtx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      mCtx.globalCompositeOperation = "source-over";
      mCtx.strokeStyle = "#1a73e8";
    }
    mCtx.beginPath();
    mCtx.moveTo(p0.x, p0.y);
    mCtx.lineTo(p1.x, p1.y);
    mCtx.stroke();
    mCtx.restore();
  }, []);

  const clientToImage = useCallback((cx: number, cy: number) => {
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    const { scale, x, y } = viewRef.current;
    return {
      x: (cx - rect.left - x) / scale,
      y: (cy - rect.top - y) / scale,
    };
  }, []);

  useEffect(() => {
    if (!backgroundUrl || backgroundUrl === loadedUrlRef.current) return;
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      const w = im.naturalWidth;
      const h = im.naturalHeight;
      if (!w || !h) return;
      loadedUrlRef.current = backgroundUrl;
      setImgDim({ w, h });
      if (bgCanvasRef.current && maskCanvasRef.current) {
        bgCanvasRef.current.width = w;
        bgCanvasRef.current.height = h;
        maskCanvasRef.current.width = w;
        maskCanvasRef.current.height = h;
        const bCtx = bgCanvasRef.current.getContext("2d");
        const mCtx = maskCanvasRef.current.getContext("2d");
        bCtx?.clearRect(0, 0, w, h);
        bCtx?.drawImage(im, 0, 0);
        mCtx?.clearRect(0, 0, w, h);
      }
      undoStackRef.current = [];
      onMaskChange(null);
      requestAnimationFrame(() => fitToViewport(w, h));
    };
    im.src = backgroundUrl;
  }, [backgroundUrl, fitToViewport, onMaskChange]);

  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp) return;

    let drawing = false;
    let panning = false;
    let lastPt: { x: number; y: number } | null = null;
    let panStart: { x: number; y: number } | null = null;
    let pendingTimer: number | null = null;
    let pinch: {
      dist: number;
      scale: number;
      midX: number;
      midY: number;
      px: number;
      py: number;
    } | null = null;

    const onWheel = (e: WheelEvent) => {
      if (!dimRef.current.w) return;
      e.preventDefault();
      const rect = vp.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      const { scale, x, y } = viewRef.current;
      const nextS = Math.min(Math.max(scale * factor, 0.08), 10);
      setView({
        scale: nextS,
        x: mx - ((mx - x) / scale) * nextS,
        y: my - ((my - y) / scale) * nextS,
      });
    };

    const onMouseDown = (e: MouseEvent) => {
      if (!dimRef.current.w) return;
      if (e.button === 1 || e.button === 2 || toolRef.current === "pan") {
        e.preventDefault();
        panning = true;
        panStart = { x: e.clientX - viewRef.current.x, y: e.clientY - viewRef.current.y };
        return;
      }
      if (e.button !== 0) return;
      e.preventDefault();
      pushUndo();
      drawing = true;
      lastPt = clientToImage(e.clientX, e.clientY);
      paintSegment(lastPt, lastPt);
    };

    const onMouseMove = (e: MouseEvent) => {
      if (panning && panStart) {
        const ps = panStart;
        setView((prev) => ({ ...prev, x: e.clientX - ps.x, y: e.clientY - ps.y }));
        return;
      }
      if (!drawing || !lastPt) return;
      const pt = clientToImage(e.clientX, e.clientY);
      paintSegment(lastPt, pt);
      lastPt = pt;
    };

    const onMouseUp = () => {
      if (drawing) {
        drawing = false;
        lastPt = null;
        exportBinaryMask();
      }
      panning = false;
      panStart = null;
    };

    const onTouchStart = (e: TouchEvent) => {
      if (!dimRef.current.w) return;
      e.preventDefault();
      if (e.touches.length >= 2) {
        if (pendingTimer !== null) {
          window.clearTimeout(pendingTimer);
          pendingTimer = null;
        }
        if (drawing && undoStackRef.current.length > 0) {
          const prev = undoStackRef.current.pop();
          if (prev) maskCanvasRef.current?.getContext("2d")?.putImageData(prev, 0, 0);
        }
        drawing = false;
        panning = false;
        const t0 = e.touches[0];
        const t1 = e.touches[1];
        const rect = vp.getBoundingClientRect();
        pinch = {
          dist: Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY) || 1,
          scale: viewRef.current.scale,
          midX: (t0.clientX + t1.clientX) * 0.5 - rect.left,
          midY: (t0.clientY + t1.clientY) * 0.5 - rect.top,
          px: viewRef.current.x,
          py: viewRef.current.y,
        };
        return;
      }

      if (e.touches.length === 1) {
        const t = e.touches[0];
        if (toolRef.current === "pan") {
          panning = true;
          panStart = { x: t.clientX - viewRef.current.x, y: t.clientY - viewRef.current.y };
          return;
        }
        const sx = t.clientX;
        const sy = t.clientY;
        pendingTimer = window.setTimeout(() => {
          pendingTimer = null;
          pushUndo();
          drawing = true;
          lastPt = clientToImage(sx, sy);
          paintSegment(lastPt, lastPt);
        }, 18);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (!dimRef.current.w) return;
      e.preventDefault();
      if (e.touches.length >= 2 && pinch) {
        const t0 = e.touches[0];
        const t1 = e.touches[1];
        const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY) || 1;
        const nextS = Math.min(Math.max(pinch.scale * (dist / pinch.dist), 0.08), 10);
        const rect = vp.getBoundingClientRect();
        const curMidX = (t0.clientX + t1.clientX) * 0.5 - rect.left;
        const curMidY = (t0.clientY + t1.clientY) * 0.5 - rect.top;
        const ax = (pinch.midX - pinch.px) / pinch.scale;
        const ay = (pinch.midY - pinch.py) / pinch.scale;
        setView({ scale: nextS, x: curMidX - ax * nextS, y: curMidY - ay * nextS });
        return;
      }

      if (e.touches.length === 1) {
        const t = e.touches[0];
        if (panning && panStart) {
          const ps = panStart;
          setView((prev) => ({ ...prev, x: t.clientX - ps.x, y: t.clientY - ps.y }));
          return;
        }
        if (pendingTimer !== null) {
          window.clearTimeout(pendingTimer);
          pendingTimer = null;
          pushUndo();
          drawing = true;
          lastPt = clientToImage(t.clientX, t.clientY);
        }
        if (drawing && lastPt) {
          const pt = clientToImage(t.clientX, t.clientY);
          paintSegment(lastPt, pt);
          lastPt = pt;
        }
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      if (pendingTimer !== null) {
        window.clearTimeout(pendingTimer);
        pendingTimer = null;
        if (e.changedTouches.length === 1 && toolRef.current !== "pan") {
          pushUndo();
          const ct = e.changedTouches[0];
          const pt = clientToImage(ct.clientX, ct.clientY);
          paintSegment(pt, pt);
          exportBinaryMask();
        }
      }
      if (drawing && e.touches.length === 0) {
        drawing = false;
        lastPt = null;
        exportBinaryMask();
      }
      if (e.touches.length < 2) pinch = null;
      if (e.touches.length === 0) {
        panning = false;
        panStart = null;
      }
    };

    vp.addEventListener("wheel", onWheel, { passive: false });
    vp.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    vp.addEventListener("touchstart", onTouchStart, { passive: false });
    vp.addEventListener("touchmove", onTouchMove, { passive: false });
    vp.addEventListener("touchend", onTouchEnd, { passive: false });
    return () => {
      vp.removeEventListener("wheel", onWheel);
      vp.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
      vp.removeEventListener("touchstart", onTouchStart);
      vp.removeEventListener("touchmove", onTouchMove);
      vp.removeEventListener("touchend", onTouchEnd);
    };
  }, [clientToImage, exportBinaryMask, paintSegment, pushUndo]);

  const handleUndo = () => {
    if (!imgDim.w || undoStackRef.current.length === 0) return;
    const prev = undoStackRef.current.pop();
    if (prev) {
      maskCanvasRef.current?.getContext("2d")?.putImageData(prev, 0, 0);
      exportBinaryMask();
    }
  };

  const handleClear = () => {
    if (!imgDim.w) return;
    pushUndo();
    maskCanvasRef.current?.getContext("2d")?.clearRect(0, 0, imgDim.w, imgDim.h);
    onMaskChange(null);
  };

  return (
    <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-white dark:bg-[#14171f] overflow-hidden select-none">
      {/* Monochrome Vector Toolbar */}
      <div className="flex flex-wrap items-center gap-1.5 px-3 py-2 bg-[#f8f9fa] dark:bg-[#181c25] border-b border-[#e6e8ee] dark:border-[#242936]">
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#1f2430] hover:bg-gray-50 text-xs font-medium text-gray-700 dark:text-gray-200 transition cursor-pointer"
        >
          <Upload className="w-3.5 h-3.5" />
          <span>{t("载入图片", "Load Image")}</span>
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (!f) return;
            const r = new FileReader();
            r.onload = () => {
              const url = String(r.result || "");
              const im = new Image();
              im.onload = () => {
                loadedUrlRef.current = null;
                onBackgroundUpload(url, im.naturalWidth, im.naturalHeight);
              };
              im.src = url;
            };
            r.readAsDataURL(f);
            e.target.value = "";
          }}
        />

        <div className="inline-flex items-center rounded-lg bg-gray-200/70 dark:bg-black/30 p-0.5">
          {(
            [
              ["brush", t("画笔", "Brush"), Brush],
              ["eraser", t("橡皮", "Eraser"), Eraser],
              ["pan", t("拖动", "Pan"), Hand],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTool(id)}
              className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-md text-xs font-medium transition cursor-pointer ${
                tool === id
                  ? "bg-white dark:bg-[#2a3142] text-[#1a73e8] dark:text-blue-400 shadow-2xs"
                  : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={handleUndo}
          className="inline-flex items-center gap-1 h-8 px-2 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/8 text-xs text-gray-600 dark:text-gray-300 transition cursor-pointer"
          title={t("撤销", "Undo")}
        >
          <Undo2 className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{t("撤销", "Undo")}</span>
        </button>
        <button
          type="button"
          onClick={handleClear}
          className="inline-flex items-center gap-1 h-8 px-2 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/8 text-xs text-gray-600 dark:text-gray-300 transition cursor-pointer"
          title={t("清空蒙版", "Clear mask")}
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{t("清空", "Clear")}</span>
        </button>
        <button
          type="button"
          onClick={() => fitToViewport(imgDim.w, imgDim.h)}
          className="inline-flex items-center gap-1 h-8 px-2 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/8 text-xs text-gray-600 dark:text-gray-300 transition cursor-pointer"
          title={t("适配窗口", "Fit to view")}
        >
          <Maximize className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{t("适配", "Fit")}</span>
        </button>

        <div className="flex items-center gap-2 ml-auto text-xs text-gray-500 dark:text-gray-400">
          <span>
            {t("笔刷", "Brush")} {brushSize}px
          </span>
          <input
            type="range"
            min={4}
            max={260}
            value={brushSize}
            onChange={(e) => setBrushSize(Number(e.target.value))}
            className="agy-range w-20"
          />
          <span className="hidden sm:inline ml-1">{t("透明度", "Opacity")}</span>
          <input
            type="range"
            min={20}
            max={90}
            value={maskOpacity}
            onChange={(e) => setMaskOpacity(Number(e.target.value))}
            className="agy-range w-14 hidden sm:block"
          />
        </div>
      </div>

      {/* Dual-Canvas Touch Stage */}
      <div
        ref={viewportRef}
        style={{ touchAction: "none" }}
        className="relative w-full h-[420px] sm:h-[480px] bg-[#f3f4f6] dark:bg-[#101218] overflow-hidden flex items-center justify-center"
      >
        {!imgDim.w && (
          <div className="text-center px-6 text-xs text-gray-400 dark:text-gray-500 pointer-events-none z-10">
            <p className="font-medium text-gray-500 dark:text-gray-400">
              {t("请先载入原图", "Load a source image first")}
            </p>
          </div>
        )}
        <div
          style={{
            width: imgDim.w ? `${imgDim.w}px` : 0,
            height: imgDim.h ? `${imgDim.h}px` : 0,
            transformOrigin: "0 0",
            transform: `translate3d(${view.x}px, ${view.y}px, 0) scale(${view.scale})`,
          }}
          className="absolute left-0 top-0"
        >
          <canvas ref={bgCanvasRef} className="absolute left-0 top-0 block" />
          <canvas
            ref={maskCanvasRef}
            style={{ opacity: maskOpacity / 100 }}
            className="absolute left-0 top-0 block"
          />
        </div>
      </div>
    </div>
  );
};
