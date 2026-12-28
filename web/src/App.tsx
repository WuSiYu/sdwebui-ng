import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  Check,
  Copy,
  Cpu,
  FileSearch,
  Image as ImageIcon,
  Languages,
  LayoutGrid,
  Maximize2,
  Menu,
  Moon,
  Paintbrush,
  PanelLeft,
  PanelRight,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Upload,
  X,
  Zap,
} from "lucide-react";
import { studioApi } from "./api";
import { useI18n } from "./i18n";
import { Composer } from "./components/Composer";
import { GalleryView } from "./components/GalleryView";
import { InpaintCanvas } from "./components/InpaintCanvas";
import { Lightbox, type LightboxItemMeta } from "./components/Lightbox";
import { OutputStage, type StageSlot } from "./components/OutputStage";
import { ParamsPanel } from "./components/ParamsPanel";
import { ResolutionInput } from "./components/ResolutionInput";
import {
  SettingsView,
  getEnginePresetDescription,
  getEnginePresetLabel,
} from "./components/SettingsView";
import type {
  BootstrapData,
  GalleryItem,
  GeneratedItem,
  Img2ImgState,
  ProgressState,
  QueueCompletedTask,
  QueueSnapshot,
  TabId,
  Txt2ImgState,
} from "./types";
import {
  applyParsedToImg2Img,
  applyParsedToTxt2Img,
  extractPngTextParameters,
  fileToDataUrl,
  snapTo8,
} from "./utils/prompt";

const PRIMARY_NAV_SPECS: { id: TabId; zh: string; en: string; Icon: React.FC<any> }[] = [
  { id: "txt2img", zh: "文生图", en: "txt2img", Icon: Sparkles },
  { id: "img2img", zh: "图生图 · 重绘", en: "img2img · Inpaint", Icon: Paintbrush },
  { id: "gallery", zh: "图库", en: "Gallery", Icon: LayoutGrid },
  { id: "upscale", zh: "超分放大", en: "Upscale", Icon: Maximize2 },
  { id: "inspector", zh: "图片信息", en: "PNG Info", Icon: FileSearch },
];

function formatUpscalerLabel(u: string): string {
  return u === "SwinIR_4x.v2" ? "SwinIR v2" : u;
}

function getEnginePresetShortCode(presetId: string): string {
  switch (presetId) {
    case "fast":
      return "F";
    case "fast_plus":
      return "F+";
    case "turbo":
      return "T";
    case "turbo_plus":
      return "T+";
    case "slow":
      return "S";
    default:
      return "C";
  }
}

const VALID_TABS: readonly TabId[] = [
  "txt2img",
  "img2img",
  "gallery",
  "upscale",
  "inspector",
  "settings",
];

const DEFAULT_T2I_STATE: Txt2ImgState = {
  prompt: "",
  negative_prompt: "",
  steps: 25,
  sampler_name: "DPM++ 2M",
  scheduler: "Automatic",
  cfg_scale: 8.0,
  cfg_rescale: 0.0,
  seed: -1,
  subseed: -1,
  subseed_strength: 0.0,
  width: 1024,
  height: 1536,
  batch_count: 1,
  batch_size: 1,
  clip_skip: 2,
  enable_hr: false,
  hr_scale: 2.0,
  hr_upscaler: "SwinIR_4x.v2",
  hr_second_pass_steps: 0,
  hr_resize_x: 0,
  hr_resize_y: 0,
  denoising_strength: 0.5,
};

const DEFAULT_I2I_STATE: Img2ImgState = {
  mode: "img2img",
  maskSourceMode: "sketch",
  init_image: null,
  init_path: null,
  mask_image: null,
  sketch_image: null,
  sketch_alpha: 0.85,
  sketch_inpaint_only: true,
  mask_blur: 4,
  inpaint_mask_invert: false,
  inpainting_fill: 1,
  inpaint_full_res: false,
  inpaint_full_res_padding: 64,
  inpaint_region_cache: true,
  resize_mode: 0,
  prompt: "",
  negative_prompt: "",
  steps: 20,
  sampler_name: "DPM++ 2M",
  scheduler: "Karras",
  cfg_scale: 7.0,
  cfg_rescale: 0.0,
  denoising_strength: 0.75,
  seed: -1,
  subseed: -1,
  subseed_strength: 0.0,
  width: 1024,
  height: 1536,
  batch_count: 1,
  batch_size: 1,
  clip_skip: 2,
};

function loadDraftFromStorage<T extends Record<string, any>>(key: string, defaults: T): { state: T; found: boolean } {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return { state: defaults, found: false };
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object") {
      return { state: { ...defaults, ...parsed }, found: true };
    }
  } catch {
    // ignore corrupt localStorage
  }
  return { state: defaults, found: false };
}

function buildStudioFileUrl(filePath: string): string {
  const parts = filePath.split(/[/\\]/);
  const name = parts[parts.length - 1] || "image.png";
  return `/api/studio/file/${encodeURIComponent(name)}?path=${encodeURIComponent(filePath)}`;
}

export const App: React.FC = () => {
  const { lang, toggleLang, t } = useI18n();
  const navItems = PRIMARY_NAV_SPECS.map((n) => ({
    id: n.id,
    label: t(n.zh, n.en),
    Icon: n.Icon,
  }));
  const settingsNavItem = {
    id: "settings" as TabId,
    label: t("更多设置", "More Settings"),
    Icon: SlidersHorizontal,
  };
  // Theme (Default Antigravity Daylight Light Mode!)
  const [dark, setDark] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("sdng-agy-theme") === "dark";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    document.body.classList.toggle("dark", dark);
    try {
      window.localStorage.setItem("sdng-agy-theme", dark ? "dark" : "light");
    } catch {
      // ignore
    }
  }, [dark]);

  const [tab, setTab] = useState<TabId>(() => {
    try {
      const saved = window.localStorage.getItem("sdng-active-tab") as TabId | null;
      if (saved && VALID_TABS.includes(saved)) return saved;
    } catch {
      // ignore
    }
    return "txt2img";
  });
  useEffect(() => {
    try {
      window.localStorage.setItem("sdng-active-tab", tab);
    } catch {
      // ignore
    }
  }, [tab]);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    try {
      const v = window.localStorage.getItem("sdng-sidebar-open");
      return v === null ? true : v === "1";
    } catch {
      return true;
    }
  });
  useEffect(() => {
    try {
      window.localStorage.setItem("sdng-sidebar-open", sidebarOpen ? "1" : "0");
    } catch {
      // ignore
    }
  }, [sidebarOpen]);

  const [stageCompact, setStageCompact] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("sdng-stage-compact") === "1";
    } catch {
      return false;
    }
  });
  const toggleStageCompact = useCallback(() => {
    setStageCompact((v) => {
      const next = !v;
      try {
        window.localStorage.setItem("sdng-stage-compact", next ? "1" : "0");
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [railPresetOpen, setRailPresetOpen] = useState(false);
  const railPresetRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!railPresetOpen) return;
    const onDocDown = (e: MouseEvent) => {
      if (railPresetRef.current && !railPresetRef.current.contains(e.target as Node)) {
        setRailPresetOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocDown);
    return () => document.removeEventListener("mousedown", onDocDown);
  }, [railPresetOpen]);

  const [livePreviewEnabled, setLivePreviewEnabled] = useState<boolean>(() => {
    try {
      const v = window.localStorage.getItem("sdng-live-preview");
      return v === null ? true : v === "1";
    } catch {
      return true;
    }
  });
  const livePreviewRef = useRef<boolean>(livePreviewEnabled);
  useEffect(() => {
    livePreviewRef.current = livePreviewEnabled;
  }, [livePreviewEnabled]);

  const toggleLivePreview = useCallback(() => {
    setLivePreviewEnabled((prev) => {
      const next = !prev;
      livePreviewRef.current = next;
      try {
        window.localStorage.setItem("sdng-live-preview", next ? "1" : "0");
      } catch {
        // ignore
      }
      studioApi
        .updateOptions({ live_previews_enable: next })
        .then((res) => {
          setBoot((p) => (p ? { ...p, status: res.status, options: res.options } : p));
        })
        .catch(() => {
          // ignore
        });
      return next;
    });
  }, []);

  const [isXlViewport, setIsXlViewport] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1280 : true
  );
  useEffect(() => {
    const mql = window.matchMedia("(min-width: 1280px)");
    const onChange = (ev: MediaQueryListEvent) => setIsXlViewport(ev.matches);
    setIsXlViewport(mql.matches);
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, []);

  const [paramsDrawerOpen, setParamsDrawerOpen] = useState<boolean>(() => {
    try {
      const v = window.localStorage.getItem("sdng-params-drawer");
      return v === null ? true : v === "1";
    } catch {
      return true;
    }
  });
  const [mobileParamsOpen, setMobileParamsOpen] = useState(false);
  const effectiveParamsOpen = isXlViewport ? paramsDrawerOpen : mobileParamsOpen;

  const toggleParamsDrawer = () => {
    if (!isXlViewport) {
      setMobileParamsOpen((v) => !v);
    } else {
      setParamsDrawerOpen((v) => {
        const next = !v;
        try {
          window.localStorage.setItem("sdng-params-drawer", next ? "1" : "0");
        } catch {
          // ignore
        }
        return next;
      });
    }
  };

  const [boot, setBoot] = useState<BootstrapData | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 2800);
  }, []);

  // Lightbox State (source-linked + live index & favorite sync back to stage/gallery!)
  const [lightbox, setLightbox] = useState<{
    source: "txt2img" | "img2img" | "static";
    urls: string[];
    items?: LightboxItemMeta[];
    index: number;
    onIndexChange?: (idx: number) => void;
    onToggleFavorite?: (idx: number) => Promise<boolean | undefined> | void;
  } | null>(null);

  // Generation, Server-Backed Queue & Reconnect Recovery State
  const [isGenerating, setIsGenerating] = useState(false);
  const [stoppingAfterCurrent, setStoppingAfterCurrent] = useState(false);
  const [genTarget, setGenTarget] = useState<"txt2img" | "img2img" | null>(null);
  const [progress, setProgress] = useState<ProgressState | null>(null);
  const [queueSnap, setQueueSnap] = useState<QueueSnapshot | null>(null);
  const activeGenTargetRef = useRef<"txt2img" | "img2img" | null>(null);
  const streamedCountRef = useRef<number>(0);
  const activeJobIdRef = useRef<number>(-1);
  const activeTaskIdRef = useRef<number>(-1);
  const lastFinishedTaskIdRef = useRef<number>(0);

  // Real-time localStorage Draft Persistence Flags
  const hadT2iDraftRef = useRef<boolean>(false);
  const hadI2iDraftRef = useRef<boolean>(false);
  const hadUpscaleDraftRef = useRef<boolean>(false);

  // txt2img State (Restored from browser localStorage if available)
  const [t2i, setT2i] = useState<Txt2ImgState>(() => {
    const res = loadDraftFromStorage("sdng-draft-t2i", DEFAULT_T2I_STATE);
    hadT2iDraftRef.current = res.found;
    return res.state;
  });
  useEffect(() => {
    try {
      window.localStorage.setItem("sdng-draft-t2i", JSON.stringify(t2i));
    } catch {
      // ignore storage quota errors
    }
  }, [t2i]);

  const [t2iOutputs, setT2iOutputs] = useState<GeneratedItem[]>([]);
  const [t2iSelSlot, setT2iSelSlot] = useState<StageSlot>(0);
  const [t2iTelemetry, setT2iTelemetry] = useState("");
  const [t2iLastSeed, setT2iLastSeed] = useState(-1);

  // img2img / Inpaint State (Restored from browser localStorage if available)
  const [i2i, setI2i] = useState<Img2ImgState>(() => {
    const res = loadDraftFromStorage("sdng-draft-i2i", DEFAULT_I2I_STATE);
    hadI2iDraftRef.current = res.found;
    return res.state;
  });
  const [i2iPreviewUrl, setI2iPreviewUrl] = useState<string | null>(() => {
    if (i2i.init_image) return i2i.init_image;
    if (i2i.init_path) return buildStudioFileUrl(i2i.init_path);
    return null;
  });
  const [i2iNaturalSize, setI2iNaturalSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const i2iLoadSeqRef = useRef<number>(0);

  // Probe natural dimensions if i2i source image was restored from localStorage
  useEffect(() => {
    if (!i2iPreviewUrl) return;
    const im = new Image();
    im.onload = () => {
      if (im.naturalWidth > 0 && im.naturalHeight > 0) {
        setI2iNaturalSize((prev) =>
          prev.w === 0 && prev.h === 0 ? { w: im.naturalWidth, h: im.naturalHeight } : prev
        );
      }
    };
    im.src = i2iPreviewUrl;
    // Only probe once on mount for restored preview
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    try {
      const MAX_B64 = 524288;
      const safePayload: Img2ImgState = {
        ...i2i,
        init_image:
          i2i.init_image && i2i.init_image.length <= MAX_B64 ? i2i.init_image : null,
        mask_image:
          i2i.mask_image && i2i.mask_image.length <= MAX_B64 ? i2i.mask_image : null,
        sketch_image:
          i2i.sketch_image && i2i.sketch_image.length <= MAX_B64 ? i2i.sketch_image : null,
      };
      window.localStorage.setItem("sdng-draft-i2i", JSON.stringify(safePayload));
    } catch {
      try {
        window.localStorage.setItem(
          "sdng-draft-i2i",
          JSON.stringify({ ...i2i, init_image: null, mask_image: null, sketch_image: null })
        );
      } catch {
        // ignore
      }
    }
  }, [i2i]);

  const [i2iOutputs, setI2iOutputs] = useState<GeneratedItem[]>([]);
  const [i2iSelSlot, setI2iSelSlot] = useState<StageSlot>(0);
  const [i2iTelemetry, setI2iTelemetry] = useState("");
  const [i2iLastSeed, setI2iLastSeed] = useState(-1);

  // Upscale (Extras) State — Default SwinIR v2 (SwinIR_4x.v2) @ 2.0x, persisted in localStorage
  const [extSrcUrl, setExtSrcUrl] = useState<string | null>(null);
  const [extSrcData, setExtSrcData] = useState<{ dataUrl?: string; path?: string }>({});
  const [extSrcSize, setExtSrcSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const initialUpscaleDraft = useRef(
    loadDraftFromStorage("sdng-draft-upscale", {
      scale: 2.0,
      up1: "SwinIR_4x.v2",
      up2: "None",
      up2Vis: 0.0,
    })
  );
  hadUpscaleDraftRef.current = initialUpscaleDraft.current.found;
  const [extScale, setExtScale] = useState<number>(initialUpscaleDraft.current.state.scale);
  const [extUp1, setExtUp1] = useState<string>(initialUpscaleDraft.current.state.up1);
  const [extUp2, setExtUp2] = useState<string>(initialUpscaleDraft.current.state.up2);
  const [extUp2Vis, setExtUp2Vis] = useState<number>(initialUpscaleDraft.current.state.up2Vis);
  useEffect(() => {
    try {
      window.localStorage.setItem(
        "sdng-draft-upscale",
        JSON.stringify({ scale: extScale, up1: extUp1, up2: extUp2, up2Vis: extUp2Vis })
      );
    } catch {
      // ignore
    }
  }, [extScale, extUp1, extUp2, extUp2Vis]);
  const [extOut, setExtOut] = useState<{
    url: string;
    path?: string;
    width: number;
    height: number;
    info: string;
  } | null>(null);
  const [extBusy, setExtBusy] = useState(false);

  // PNG Inspector State
  const [inspImgUrl, setInspImgUrl] = useState<string | null>(null);
  const [inspRaw, setInspRaw] = useState("");
  const [inspParsed, setInspParsed] = useState<Record<string, any>>({});
  const [inspCopied, setInspCopied] = useState(false);

  const applyCompletedTaskResult = useCallback(
    (ft: QueueCompletedTask, settleSlot = true) => {
      if (ft.status === "failed") {
        showToast(ft.error || t("队列任务生成失败", "Queued generation failed"));
        return;
      }
      if (ft.status !== "completed" || !ft.items.length) return;

      if (ft.mode === "txt2img") {
        setT2iOutputs(ft.items);
        if (settleSlot) {
          setT2iSelSlot((prev) =>
            prev === "live"
              ? Math.max(0, ft.items.length - 1)
              : Math.min(prev, Math.max(0, ft.items.length - 1))
          );
        }
        if (ft.items[0]) setT2iLastSeed(ft.items[0].seed);
        const unetMs = ft.timings_ms?.unet_ms || 0;
        const stepsDone = ft.done_steps || 25 * Math.max(1, ft.items.length);
        const its = unetMs > 0 ? (stepsDone / (unetMs / 1000)).toFixed(1) : "-";
        setT2iTelemetry(
          `${ft.elapsed_sec.toFixed(2)}s (${ft.items.length}${t("张", " img")}) · UNet ${Math.round(
            unetMs
          )}ms (${its} it/s) · VAE ${Math.round(ft.timings_ms?.vae_and_dma_ms || 0)}ms · Seed ${
            ft.items[0]?.seed ?? -1
          }`
        );
      } else if (ft.mode === "img2img") {
        setI2iOutputs(ft.items);
        if (settleSlot) {
          setI2iSelSlot((prev) =>
            prev === "live"
              ? Math.max(0, ft.items.length - 1)
              : Math.min(prev, Math.max(0, ft.items.length - 1))
          );
        }
        if (ft.items[0]) setI2iLastSeed(ft.items[0].seed);
        setI2iTelemetry(
          `img2img · ${ft.elapsed_sec.toFixed(2)}s (${ft.items.length}${t("张", " img")}) · Seed ${
            ft.items[0]?.seed ?? -1
          }`
        );
      }
    },
    [showToast, t]
  );

  // Sync live/recoverable server session state (called on bootstrap + mobile screen wake / network reconnect)
  const syncServerQueueSession = useCallback(
    async (initialQueue?: QueueSnapshot) => {
      try {
        const pr = await studioApi.progress(
          0,
          !livePreviewRef.current,
          lastFinishedTaskIdRef.current
        );
        const q = pr.queue || initialQueue;
        if (q) {
          setQueueSnap(q);
          if (q.finished_tasks?.length) {
            for (const ft of q.finished_tasks) {
              if (ft.task_id > lastFinishedTaskIdRef.current) {
                lastFinishedTaskIdRef.current = ft.task_id;
                applyCompletedTaskResult(ft);
              }
            }
          } else if (q.last_finished_task_id > lastFinishedTaskIdRef.current) {
            lastFinishedTaskIdRef.current = q.last_finished_task_id;
          }
        }

        const activeTask = q?.active_task || null;
        const fallbackMode: "txt2img" | "img2img" =
          pr.job === "img2img" || pr.job === "inpaint" ? "img2img" : "txt2img";
        const effMode = activeTask?.mode || fallbackMode;

        if (pr.busy || activeTask || (q?.queued_count ?? 0) > 0) {
          const isNewAttach = activeTask
            ? activeTaskIdRef.current !== activeTask.task_id
            : activeJobIdRef.current !== pr.job_id;
          if (activeTask) {
            activeTaskIdRef.current = activeTask.task_id;
          }
          activeGenTargetRef.current = effMode;
          activeJobIdRef.current = pr.job_id;
          streamedCountRef.current = pr.completed_images;
          setGenTarget(effMode);
          setProgress(pr);
          setStoppingAfterCurrent(Boolean(pr.stop_after_current));
          const currentItems = pr.new_items || [];
          if (effMode === "txt2img") {
            setT2iOutputs(currentItems);
            if (isNewAttach) setT2iSelSlot("live");
            if (currentItems[0]) setT2iLastSeed(currentItems[0].seed);
          } else {
            setI2iOutputs(currentItems);
            if (isNewAttach) setI2iSelSlot("live");
            if (currentItems[0]) setI2iLastSeed(currentItems[0].seed);
          }
          setIsGenerating(true);
        }
      } catch {
        // ignore offline check error
      }
    },
    [applyCompletedTaskResult]
  );

  // Initial Bootstrap + Session Recovery on Page Reload
  useEffect(() => {
    studioApi
      .bootstrap()
      .then((data) => {
        setBoot(data);
        if (typeof data.options?.CLIP_stop_at_last_layers === "number") {
          const cs = data.options.CLIP_stop_at_last_layers;
          if (!hadT2iDraftRef.current) {
            setT2i((p) => ({ ...p, clip_skip: cs }));
          }
          if (!hadI2iDraftRef.current) {
            setI2i((p) => ({ ...p, clip_skip: cs }));
          }
        }
        try {
          const storedPreview = window.localStorage.getItem("sdng-live-preview");
          if (storedPreview !== null) {
            const want = storedPreview === "1";
            if (Boolean(data.options?.live_previews_enable) !== want) {
              studioApi.updateOptions({ live_previews_enable: want }).catch(() => {});
            }
          } else if (typeof data.options?.live_previews_enable === "boolean") {
            setLivePreviewEnabled(data.options.live_previews_enable);
          }
        } catch {
          // ignore
        }
        if (data.pixel_upscalers?.length) {
          const pref = data.pixel_upscalers.includes("SwinIR_4x.v2")
            ? "SwinIR_4x.v2"
            : data.pixel_upscalers[0];
          if (!hadUpscaleDraftRef.current) {
            setExtUp1(pref);
          } else {
            setExtUp1((cur) => (data.pixel_upscalers.includes(cur) ? cur : pref));
          }
          setT2i((p) => ({
            ...p,
            hr_upscaler: data.upscalers.includes(p.hr_upscaler)
              ? p.hr_upscaler
              : data.upscalers.includes("SwinIR_4x.v2")
              ? "SwinIR_4x.v2"
              : "Latent",
          }));
        }

        // Restore most recent completed outputs & attach to any active/queued server job!
        if (data.queue) {
          lastFinishedTaskIdRef.current = data.queue.last_finished_task_id || 0;
          setQueueSnap(data.queue);
          const activeMode = data.queue.active_task?.mode;
          if (data.queue.latest_completed?.txt2img && activeMode !== "txt2img") {
            applyCompletedTaskResult(data.queue.latest_completed.txt2img);
          }
          if (data.queue.latest_completed?.img2img && activeMode !== "img2img") {
            applyCompletedTaskResult(data.queue.latest_completed.img2img);
          }
          if (data.queue.active_task || data.queue.queued_count > 0) {
            syncServerQueueSession(data.queue);
          }
        } else {
          syncServerQueueSession();
        }
      })
      .catch((err) =>
        showToast(`${t("连接后端失败", "Backend connection failed")}: ${err.message}`)
      );
  }, [applyCompletedTaskResult, showToast, syncServerQueueSession, t]);

  // Auto-recover when mobile screen wakes up or Wi-Fi reconnects
  useEffect(() => {
    const onResume = () => {
      if (document.visibilityState === "visible") {
        syncServerQueueSession();
      }
    };
    window.addEventListener("online", onResume);
    document.addEventListener("visibilitychange", onResume);
    return () => {
      window.removeEventListener("online", onResume);
      document.removeEventListener("visibilitychange", onResume);
    };
  }, [syncServerQueueSession]);

  // Poll Progress & Multi-Task Queue Stream while busy (0% idle polling, survives task transitions & disconnects!)
  useEffect(() => {
    if (!isGenerating) {
      setProgress(null);
      return;
    }
    let cancelled = false;
    let inFlight = false;

    const pollOnce = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      try {
        const since = streamedCountRef.current;
        const pr = await studioApi.progress(
          since,
          !livePreviewRef.current,
          lastFinishedTaskIdRef.current
        );
        if (cancelled) return;
        setProgress(pr);
        if (pr.queue) {
          setQueueSnap(pr.queue);
        }
        setStoppingAfterCurrent(Boolean(pr.stop_after_current));

        // 1. Deliver any tasks that finished since last poll
        if (pr.queue?.finished_tasks?.length) {
          for (const ft of pr.queue.finished_tasks) {
            if (ft.task_id > lastFinishedTaskIdRef.current) {
              lastFinishedTaskIdRef.current = ft.task_id;
              applyCompletedTaskResult(ft);
            }
          }
          studioApi
            .status()
            .then((st) => setBoot((prev) => (prev ? { ...prev, status: st } : prev)))
            .catch(() => {});
        }

        // 2. Detect transition onto next queued task
        const activeTask = pr.queue?.active_task || null;
        if (activeTask && activeTaskIdRef.current !== activeTask.task_id) {
          activeTaskIdRef.current = activeTask.task_id;
          activeGenTargetRef.current = activeTask.mode;
          activeJobIdRef.current = -1;
          streamedCountRef.current = 0;
          setGenTarget(activeTask.mode);
          setStoppingAfterCurrent(false);
          if (activeTask.mode === "txt2img") {
            setT2iOutputs([]);
            setT2iSelSlot("live");
            setT2iTelemetry("");
          } else {
            setI2iOutputs([]);
            setI2iSelSlot("live");
            setI2iTelemetry("");
          }
          return;
        }

        // 3. Stream live images of the currently running job
        if (pr.busy && pr.job_id > 0) {
          if (activeJobIdRef.current !== pr.job_id) {
            activeJobIdRef.current = pr.job_id;
            streamedCountRef.current = 0;
            if (since > 0) return;
          }
          if (
            pr.new_items &&
            pr.new_items.length > 0 &&
            pr.completed_images > streamedCountRef.current
          ) {
            streamedCountRef.current = pr.completed_images;
            const target = activeGenTargetRef.current;
            if (target === "txt2img") {
              setT2iOutputs((prev) => [...prev.slice(0, since), ...pr.new_items]);
              if (since === 0 && pr.new_items[0]) {
                setT2iLastSeed(pr.new_items[0].seed);
              }
            } else if (target === "img2img") {
              setI2iOutputs((prev) => [...prev.slice(0, since), ...pr.new_items]);
              if (since === 0 && pr.new_items[0]) {
                setI2iLastSeed(pr.new_items[0].seed);
              }
            }
          }
        }

        // 4. Exit polling cleanly once queue & GPU are both idle
        const stillWorking =
          pr.busy ||
          Boolean(pr.queue?.active_task) ||
          (pr.queue?.queued_count ?? 0) > 0;
        if (!stillWorking) {
          activeTaskIdRef.current = -1;
          activeGenTargetRef.current = null;
          setGenTarget(null);
          setStoppingAfterCurrent(false);
          setIsGenerating(false);
        }
      } catch {
        // Keep isGenerating=true across transient Wi-Fi drops so polling auto-recovers on reconnect!
      } finally {
        inFlight = false;
      }
    };

    pollOnce();
    const timer = window.setInterval(pollOnce, 220);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [applyCompletedTaskResult, isGenerating]);

  // Handlers: Generation & Queueing (All studio runs go through persistent server queue!)
  const submitTxt2Img = async (asQueue = false) => {
    const wasBusy = isGenerating;
    try {
      const res = await studioApi.enqueueTxt2Img({ ...t2i, batch_size: 1 });
      setQueueSnap(res.queue);
      if (!wasBusy) {
        activeTaskIdRef.current = res.task_id;
        activeGenTargetRef.current = "txt2img";
        streamedCountRef.current = 0;
        activeJobIdRef.current = -1;
        setGenTarget("txt2img");
        setT2iOutputs([]);
        setT2iSelSlot("live");
        setT2iTelemetry("");
        setStoppingAfterCurrent(false);
        setIsGenerating(true);
      } else if (asQueue) {
        showToast(
          t(
            `已加入生成队列（等待中 ${res.queue.queued_count} 项）`,
            `Added to queue (${res.queue.queued_count} waiting)`
          )
        );
      }
    } catch (err: any) {
      showToast(err?.message || t("提交任务失败", "Failed to enqueue generation"));
    }
  };

  const submitImg2Img = async (asQueue = false) => {
    if (!i2i.init_image && !i2i.init_path) {
      showToast(t("请先上传或载入原图", "Load a source image first"));
      return;
    }
    const wasBusy = isGenerating;
    try {
      const res = await studioApi.enqueueImg2Img({ ...i2i, batch_size: 1 });
      setQueueSnap(res.queue);
      if (!wasBusy) {
        activeTaskIdRef.current = res.task_id;
        activeGenTargetRef.current = "img2img";
        streamedCountRef.current = 0;
        activeJobIdRef.current = -1;
        setGenTarget("img2img");
        setI2iOutputs([]);
        setI2iSelSlot("live");
        setI2iTelemetry("");
        setStoppingAfterCurrent(false);
        setIsGenerating(true);
      } else if (asQueue) {
        showToast(
          t(
            `已加入生成队列（等待中 ${res.queue.queued_count} 项）`,
            `Added to queue (${res.queue.queued_count} waiting)`
          )
        );
      }
    } catch (err: any) {
      showToast(err?.message || t("提交重绘任务失败", "Failed to enqueue generation"));
    }
  };

  const handleCancelQueueTask = async (taskId: number) => {
    try {
      const res = await studioApi.cancelQueue({ task_id: taskId });
      setQueueSnap(res.queue);
      showToast(t("已从队列移除", "Removed from queue"));
    } catch (err: any) {
      showToast(err?.message || t("取消队列任务失败", "Failed to cancel queued task"));
    }
  };

  const handleClearQueue = async () => {
    try {
      const res = await studioApi.cancelQueue({ clear_all: true });
      setQueueSnap(res.queue);
      showToast(t("已清空等待队列", "Cleared pending queue"));
    } catch (err: any) {
      showToast(err?.message || t("清空队列失败", "Failed to clear queue"));
    }
  };

  const syncFavoriteAcrossOutputs = useCallback((filename: string, favorited: boolean) => {
    setT2iOutputs((prev) =>
      prev.some((x) => x.filename === filename)
        ? prev.map((x) => (x.filename === filename ? { ...x, is_favorite: favorited } : x))
        : prev
    );
    setI2iOutputs((prev) =>
      prev.some((x) => x.filename === filename)
        ? prev.map((x) => (x.filename === filename ? { ...x, is_favorite: favorited } : x))
        : prev
    );
  }, []);

  const handleToggleOutputFavorite = useCallback(
    async (it: GeneratedItem) => {
      if (!it.path) return;
      try {
        const res = await studioApi.favoriteImage(it.path);
        syncFavoriteAcrossOutputs(res.filename, res.favorited);
        showToast(
          res.favorited
            ? t(`已收藏 ${res.filename}`, `Saved to Favorites: ${res.filename}`)
            : t(`已取消收藏 ${res.filename}`, `Removed from Favorites: ${res.filename}`)
        );
      } catch (err: any) {
        showToast(err?.message || t("收藏操作失败", "Favorite toggle failed"));
      }
    },
    [showToast, syncFavoriteAcrossOutputs, t]
  );

  const handleInterrupt = async () => {
    try {
      const res = await studioApi.interrupt();
      if (res.status === "stop_after_current") {
        setStoppingAfterCurrent(true);
        showToast(
          t(
            "将在当前图片完成后停止（再点一次立即中断）",
            "Stopping after current image finishes (click again to abort now)"
          )
        );
      } else {
        setStoppingAfterCurrent(true);
        showToast(
          t(
            "已立即中断生成，正在保存已完成图片...",
            "Aborted immediately, saving completed images..."
          )
        );
      }
    } catch {
      // ignore
    }
  };

  // Unified PNG File Parameter Import (Local <1ms binary reader + server fallback)
  const importPngParams = async (file: File, target: "txt2img" | "img2img") => {
    try {
      const buf = await file.arrayBuffer();
      const rawText = extractPngTextParameters(buf);
      let parsed: Record<string, any> = {};
      let found = false;

      if (rawText.trim()) {
        const res = await studioApi.parseParams(rawText);
        found = res.found;
        parsed = res.parsed;
      } else {
        const dataUrl = await fileToDataUrl(file);
        const res = await studioApi.inspectPng(dataUrl);
        found = res.found;
        parsed = res.parsed;
      }

      if (!found) {
        showToast(
          t(
            "该图片中未检出 A1111 生成参数元数据",
            "No A1111 generation metadata found in this image"
          )
        );
        return;
      }

      if (target === "txt2img") {
        setT2i((prev) => applyParsedToTxt2Img(parsed, prev, boot));
      } else {
        setI2i((prev) =>
          applyParsedToImg2Img(parsed, prev, boot, { preserveSize: i2iNaturalSize.w > 0 })
        );
      }
      showToast(
        t(
          `已从 ${file.name} 导入全部生成参数与 Seed`,
          `Imported parameters and Seed from ${file.name}`
        )
      );
    } catch (err: any) {
      showToast(err?.message || t("读取图片参数失败", "Failed to read image metadata"));
    }
  };

  // Load Last Generated Image Parameters from Server / Disk for the Specific Mode (Excluding Seed)
  const loadLastGeneratedParams = async (target: "txt2img" | "img2img") => {
    try {
      const res = await studioApi.lastParams(target);
      if (!res.found) {
        showToast(t("暂未找到历史生成记录", "No historical generation found"));
        return;
      }
      if (target === "txt2img") {
        setT2i((prev) => applyParsedToTxt2Img(res.parsed, prev, boot, { includeSeed: false }));
      } else {
        setI2i((prev) =>
          applyParsedToImg2Img(res.parsed, prev, boot, {
            includeSeed: false,
            preserveSize: i2iNaturalSize.w > 0,
          })
        );
      }
      showToast(
        res.filename
          ? t(
              `已载入 ${res.filename} 的生成参数（不含 Seed）`,
              `Loaded parameters from ${res.filename} (excluding Seed)`
            )
          : t("已载入上次生成参数（不含 Seed）", "Loaded last parameters (excluding Seed)")
      );
    } catch (err: any) {
      showToast(err?.message || t("载入上次参数失败", "Failed to load last parameters"));
    }
  };

  // Auto-recognize & parse pasted A1111 generation parameter text on Prompt Paste
  const handleAutoParsePaste = async (
    pastedText: string,
    target: "txt2img" | "img2img",
    fallbackInsert: () => void
  ) => {
    try {
      const res = await studioApi.parseParams(pastedText);
      const p = res.parsed || {};
      const hasCoreKeys =
        res.found &&
        ("Steps" in p ||
          "Negative prompt" in p ||
          "Sampler" in p ||
          "Seed" in p ||
          "CFG scale" in p ||
          "Size-1" in p);
      if (!hasCoreKeys) {
        fallbackInsert();
        return;
      }
      if (target === "txt2img") {
        setT2i((prev) => applyParsedToTxt2Img(p, prev, boot));
      } else {
        setI2i((prev) =>
          applyParsedToImg2Img(p, prev, boot, { preserveSize: i2iNaturalSize.w > 0 })
        );
      }
      showToast(t("已自动识别并填入生成参数", "Auto-detected and applied generation parameters"));
    } catch {
      fallbackInsert();
    }
  };

  // Cross-Workspace Image Routing Helpers (Always uses REAL pixel resolution of source image!)
  const loadIntoImg2Img = async (
    src: { url: string; path?: string; infotext?: string; width?: number; height?: number },
    targetMode: "img2img" | "inpaint" | "inpaint_sketch"
  ) => {
    const seq = ++i2iLoadSeqRef.current;
    let parsed: Record<string, any> = {};
    if (src.infotext) {
      try {
        const r = await studioApi.parseParams(src.infotext);
        if (r.found) parsed = r.parsed;
      } catch {
        // ignore
      }
    }
    if (i2iLoadSeqRef.current !== seq) return;

    const knownW = src.width && src.width > 0 ? src.width : 0;
    const knownH = src.height && src.height > 0 ? src.height : 0;
    setI2iPreviewUrl(src.url);
    if (knownW > 0 && knownH > 0) {
      setI2iNaturalSize({ w: knownW, h: knownH });
    }

    setI2i((prev) => {
      const base = Object.keys(parsed).length ? applyParsedToImg2Img(parsed, prev, boot) : prev;
      return {
        ...base,
        ...(knownW > 0 && knownH > 0
          ? { width: snapTo8(knownW), height: snapTo8(knownH) }
          : {}),
        mode: targetMode,
        maskSourceMode: "sketch",
        init_path: src.path || null,
        init_image: src.path ? null : src.url,
        mask_image: null,
        sketch_image: null,
      };
    });

    const im = new Image();
    im.onload = () => {
      if (i2iLoadSeqRef.current !== seq) return;
      const nw = im.naturalWidth;
      const nh = im.naturalHeight;
      if (nw > 0 && nh > 0) {
        setI2iNaturalSize({ w: nw, h: nh });
        setI2i((prev) => ({
          ...prev,
          width: snapTo8(nw),
          height: snapTo8(nh),
        }));
      }
    };
    im.src = src.url;

    setTab("img2img");
  };

  const loadIntoUpscale = (src: { url: string; path?: string; width?: number; height?: number }) => {
    setExtSrcUrl(src.url);
    setExtSrcData(src.path ? { path: src.path } : { dataUrl: src.url });
    if (src.width && src.height) {
      setExtSrcSize({ w: src.width, h: src.height });
    } else {
      const im = new Image();
      im.onload = () => setExtSrcSize({ w: im.naturalWidth, h: im.naturalHeight });
      im.src = src.url;
    }
    setTab("upscale");
  };

  const sendGalleryToTxt2Img = (item: GalleryItem) => {
    if (item.parsed && Object.keys(item.parsed).length > 0) {
      setT2i((prev) => applyParsedToTxt2Img(item.parsed, prev, boot));
      showToast(t("已将图片全部参数与 Seed 填入文生图", "Applied parameters and Seed to txt2img"));
    } else if (item.infotext) {
      setT2i((prev) => ({ ...prev, prompt: item.infotext }));
    }
    setTab("txt2img");
  };

  // Model / VAE / Preset Switchers
  const handleCheckpointChange = async (ckpt: string) => {
    showToast(t(`正在切换模型 ${ckpt} ...`, `Loading checkpoint ${ckpt} ...`));
    try {
      const res = await studioApi.updateOptions({ sd_model_checkpoint: ckpt });
      setBoot((p) => (p ? { ...p, status: res.status, options: res.options } : p));
      showToast(t(`已载入 ${res.status.model_name}`, `Loaded ${res.status.model_name}`));
    } catch (err: any) {
      showToast(err?.message || t("切换模型失败", "Failed to switch checkpoint"));
    }
  };

  const handleVaeChange = async (vae: string) => {
    try {
      const res = await studioApi.updateOptions({ sd_vae: vae });
      setBoot((p) => (p ? { ...p, status: res.status, options: res.options } : p));
      showToast(t(`VAE 已切换为 ${vae}`, `VAE switched to ${vae}`));
    } catch (err: any) {
      showToast(err?.message || t("切换 VAE 失败", "Failed to switch VAE"));
    }
  };

  const handlePresetChange = async (presetId: string) => {
    try {
      const res = await studioApi.setPreset(presetId);
      setBoot((p) => (p ? { ...p, status: res.status, options: res.options } : p));
      const label =
        getEnginePresetLabel(presetId, boot?.presets.find((x) => x.id === presetId)?.label);
      showToast(t(`加速档位已切换至 ${label}`, `Preset switched to ${label}`));
    } catch (err: any) {
      showToast(err?.message || t("切换加速档位失败", "Failed to switch preset"));
    }
  };

  const handleRefreshModels = async () => {
    try {
      const res = await studioApi.refresh();
      setBoot((p) =>
        p
          ? {
              ...p,
              checkpoints: res.checkpoints,
              vaes: res.vaes,
              loras: res.loras,
              status: res.status,
              options: res.options || p.options,
            }
          : p
      );
      showToast(t("模型与 LoRA 列表已刷新", "Refreshed models and LoRAs"));
    } catch (err: any) {
      showToast(err?.message || t("刷新失败", "Refresh failed"));
    }
  };

  const activeNav =
    tab === "settings" ? settingsNavItem : navItems.find((n) => n.id === tab) || navItems[0];
  const showRightParams = tab === "txt2img" || tab === "img2img";

  const renderSidebarContent = (onItemClick?: () => void) => (
    <div className="h-full flex flex-col p-3 select-none overflow-y-auto overscroll-contain">
      {/* Top Group: Brand + Primary Nav + Models & Engine */}
      <div className="space-y-4">
        {/* Brand Row */}
        <div className="flex items-center justify-between pl-1.5 pr-0.5 pt-0.5">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-lg bg-[#eef3fe] dark:bg-blue-500/20 flex items-center justify-center text-[#1a73e8] dark:text-blue-400">
              <Sparkles className="w-3.5 h-3.5" />
            </div>
            <span className="text-[13.5px] font-semibold tracking-tight text-gray-900 dark:text-white">
              sdwebui-ng
            </span>
          </div>
          {onItemClick ? (
            <button
              type="button"
              onClick={onItemClick}
              className="w-7 h-7 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/10 flex items-center justify-center text-gray-500"
            >
              <X className="w-4 h-4" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              title={t("收起侧边栏", "Collapse sidebar")}
              className="w-7 h-7 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/10 flex items-center justify-center text-gray-500 cursor-pointer"
            >
              <PanelLeft className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Navigation Links */}
        <nav className="space-y-0.5">
          {navItems.map(({ id, label, Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setTab(id);
                  onItemClick?.();
                }}
                className={`w-full flex items-center gap-2.5 h-9 px-2.5 rounded-xl text-[13px] transition cursor-pointer ${
                  active
                    ? "bg-[#e8eaed] dark:bg-white/10 text-gray-900 dark:text-white font-semibold"
                    : "text-gray-600 dark:text-gray-400 hover:bg-gray-200/50 dark:hover:bg-white/6 hover:text-gray-900 dark:hover:text-gray-100 font-medium"
                }`}
              >
                <Icon className="w-4 h-4 flex-shrink-0" />
                <span className="truncate">{label}</span>
              </button>
            );
          })}
        </nav>

        {/* Model & Engine Profile Stack */}
        <div className="pt-3 border-t border-[#e6e8ee] dark:border-white/8 space-y-2.5">
          <div className="flex items-center justify-between px-0.5 text-[11px] font-semibold uppercase tracking-wider text-gray-400">
            <span>Models & Engine</span>
            <button
              type="button"
              onClick={handleRefreshModels}
              title={t("刷新模型列表", "Refresh models")}
              className="p-1 rounded hover:bg-gray-200/60 dark:hover:bg-white/10 text-gray-500 cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
            </button>
          </div>

          <div className="space-y-1">
            <label className="block px-0.5 text-[11px] text-gray-500 dark:text-gray-400">
              SDXL Checkpoint
            </label>
            <select
              value={boot?.status.checkpoint || ""}
              disabled={(boot?.checkpoints || []).length === 0}
              onChange={(e) => {
                if (e.target.value) handleCheckpointChange(e.target.value);
              }}
              className="w-full h-8.5 px-2.5 rounded-xl bg-white dark:bg-[#191d27] border border-[#e3e6ec] dark:border-white/10 text-xs text-gray-800 dark:text-gray-100 outline-none truncate disabled:opacity-60"
            >
              {(boot?.checkpoints || []).length === 0 ? (
                <option value="">{t("未发现模型", "No checkpoint found")}</option>
              ) : (
                (boot?.checkpoints || []).map((ck) => (
                  <option key={ck} value={ck}>
                    {ck}
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="space-y-1">
            <label className="block px-0.5 text-[11px] text-gray-500 dark:text-gray-400">
              SD VAE
            </label>
            <select
              value={boot?.status.vae || "Automatic"}
              onChange={(e) => handleVaeChange(e.target.value)}
              className="w-full h-8.5 px-2.5 rounded-xl bg-white dark:bg-[#191d27] border border-[#e3e6ec] dark:border-white/10 text-xs text-gray-800 dark:text-gray-100 outline-none"
            >
              {(boot?.vaes || ["Automatic", "None"]).map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <label className="flex items-center gap-1 px-0.5 text-[11px] text-gray-500 dark:text-gray-400">
              <Zap className="w-3 h-3 text-[#1a73e8]" />
              <span>{t("加速档位", "Engine Preset")}</span>
            </label>
            <select
              value={boot?.status.preset_id || "fast"}
              onChange={(e) => {
                if (e.target.value !== "custom") {
                  handlePresetChange(e.target.value);
                }
              }}
              className="w-full h-8.5 px-2.5 rounded-xl bg-white dark:bg-[#191d27] border border-[#e3e6ec] dark:border-white/10 text-xs font-medium text-gray-800 dark:text-gray-100 outline-none"
            >
              {boot?.status.preset_id === "custom" && (
                <option value="custom" disabled>
                  {t("自定义 (Custom)", "Custom")}
                </option>
              )}
              {(boot?.presets || []).map((pr) => (
                <option key={pr.id} value={pr.id}>
                  {getEnginePresetLabel(pr.id, pr.label)}
                </option>
              ))}
            </select>
            <p className="px-0.5 text-[10.5px] text-gray-400 leading-snug pt-0.5">
              {boot?.status.preset_id === "custom"
                ? boot.status.engine_flags.slice(1).join(" · ") || t("自定义加速组合", "Custom acceleration flags")
                : getEnginePresetDescription(
                    boot?.status.preset_id || "fast",
                    t,
                    true,
                    boot?.presets,
                    boot?.status
                  )}
            </p>
          </div>
        </div>
      </div>

      {/* Bottom Group (flex gap sits between Engine Preset above and More Settings below!) */}
      <div className="mt-auto pt-4 space-y-2.5">
        <button
          type="button"
          onClick={() => {
            setTab("settings");
            onItemClick?.();
          }}
          className={`w-full flex items-center gap-2.5 h-9 px-2.5 rounded-xl text-[13px] transition cursor-pointer ${
            tab === "settings"
              ? "bg-[#e8eaed] dark:bg-white/10 text-gray-900 dark:text-white font-semibold"
              : "text-gray-600 dark:text-gray-400 hover:bg-gray-200/50 dark:hover:bg-white/6 hover:text-gray-900 dark:hover:text-gray-100 font-medium"
          }`}
        >
          <SlidersHorizontal className="w-4 h-4 flex-shrink-0" />
          <span className="truncate">{settingsNavItem.label}</span>
        </button>

        <div className="pt-2.5 border-t border-[#e6e8ee] dark:border-white/8 space-y-2">
          {boot?.status && (
            <div className="rounded-xl bg-white dark:bg-[#181c26] border border-[#e6e8ee] dark:border-white/8 p-2.5 text-[11px] space-y-1">
              <div className="flex items-center justify-between font-medium text-gray-700 dark:text-gray-200">
                <span className="inline-flex items-center gap-1.5 truncate">
                  <Cpu className="w-3.5 h-3.5 text-[#1a73e8]" />
                  <span className="truncate">{boot.status.gpu_name.replace("NVIDIA GeForce ", "")}</span>
                </span>
                <span className="font-mono text-[10.5px] text-gray-500">
                  {boot.status.vram_allocated_gb}G
                </span>
              </div>
              <div className="flex flex-wrap gap-1">
                {boot.status.engine_flags.map((fl) => (
                  <span
                    key={fl}
                    className="px-1.5 py-0.2 rounded bg-[#eef3fe] dark:bg-blue-500/15 text-[10px] font-mono text-[#1967d2] dark:text-blue-300"
                  >
                    {fl}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-1">
            <button
              type="button"
              onClick={toggleLang}
              title={t("切换界面语言", "Switch language")}
              className="flex items-center justify-center gap-1.5 h-8 px-2 rounded-xl hover:bg-gray-200/50 dark:hover:bg-white/8 text-xs font-medium text-gray-600 dark:text-gray-300 transition cursor-pointer"
            >
              <Languages className="w-3.5 h-3.5 flex-shrink-0" />
              <span className="truncate">{lang === "en" ? "English" : "中文"}</span>
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              title={dark ? t("切换浅色模式", "Switch to Light Mode") : t("切换深色模式", "Switch to Dark Mode")}
              className="flex items-center justify-center gap-1.5 h-8 px-2 rounded-xl hover:bg-gray-200/50 dark:hover:bg-white/8 text-xs font-medium text-gray-600 dark:text-gray-300 transition cursor-pointer"
            >
              {dark ? (
                <Sun className="w-3.5 h-3.5 flex-shrink-0" />
              ) : (
                <Moon className="w-3.5 h-3.5 flex-shrink-0" />
              )}
              <span className="truncate">
                {dark ? t("浅色", "Light") : t("深色", "Dark")}
              </span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="h-dvh w-screen overflow-hidden flex bg-white dark:bg-[#0e1015] text-[#111827] dark:text-gray-100">
      {/* Floating Toast */}
      {toast && (
        <div className="fixed top-3.5 left-1/2 -translate-x-1/2 z-[110] rounded-full bg-gray-900/92 dark:bg-white/95 text-white dark:text-gray-900 px-4 py-1.5 text-xs font-medium shadow-lg backdrop-blur-md pointer-events-none">
          {toast}
        </div>
      )}

      {/* Full-Screen Pinch-Zoom Lightbox (live-updates URL list, favorite status & syncs flipped index!) */}
      {lightbox && (
        <Lightbox
          urls={
            lightbox.source === "txt2img" && t2iOutputs.length > 0
              ? t2iOutputs.map((x) => x.url)
              : lightbox.source === "img2img" && i2iOutputs.length > 0
              ? i2iOutputs.map((x) => x.url)
              : lightbox.urls
          }
          items={
            lightbox.source === "txt2img" && t2iOutputs.length > 0
              ? t2iOutputs
              : lightbox.source === "img2img" && i2iOutputs.length > 0
              ? i2iOutputs
              : lightbox.items
          }
          initialIndex={lightbox.index}
          onIndexChange={lightbox.onIndexChange}
          onToggleFavorite={
            lightbox.source === "txt2img"
              ? (idx) => {
                  const target = t2iOutputs[idx];
                  if (target) handleToggleOutputFavorite(target);
                }
              : lightbox.source === "img2img"
              ? (idx) => {
                  const target = i2iOutputs[idx];
                  if (target) handleToggleOutputFavorite(target);
                }
              : lightbox.onToggleFavorite
              ? async (idx) => {
                  const nextFav = await lightbox.onToggleFavorite?.(idx);
                  if (typeof nextFav === "boolean") {
                    setLightbox((prev) =>
                      prev && prev.items
                        ? {
                            ...prev,
                            items: prev.items.map((it, i) =>
                              i === idx ? { ...it, is_favorite: nextFav } : it
                            ),
                          }
                        : prev
                    );
                  }
                }
              : undefined
          }
          onClose={() => setLightbox(null)}
        />
      )}

      {/* Desktop / Tablet Left Sidebar: Full 232px Panel OR 52px Single-Icon Quick-Switch Rail */}
      {sidebarOpen ? (
        <aside className="hidden sm:block w-[232px] flex-shrink-0 bg-[#f8f9fa] dark:bg-[#12151c] border-r border-[#eaecef] dark:border-[#202430]">
          {renderSidebarContent()}
        </aside>
      ) : (
        <aside className="hidden sm:flex w-[52px] flex-shrink-0 bg-[#f8f9fa] dark:bg-[#12151c] border-r border-[#eaecef] dark:border-[#202430] flex-col items-center justify-between py-2.5 select-none z-30">
          <div className="flex flex-col items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              title={t("展开侧边栏", "Expand sidebar")}
              className="w-9 h-9 rounded-xl hover:bg-gray-200/60 dark:hover:bg-white/10 flex items-center justify-center text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white transition mb-1 cursor-pointer"
            >
              <PanelLeft className="w-4 h-4" />
            </button>

            <div className="w-5 h-px bg-[#e5e7eb] dark:bg-white/10 mb-0.5" />

            {navItems.map(({ id, label, Icon }) => {
              const active = tab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  title={label}
                  className={`group relative w-9 h-9 rounded-xl flex items-center justify-center transition ${
                    active
                      ? "bg-[#e8eaed] dark:bg-white/12 text-[#1a73e8] dark:text-blue-400 shadow-2xs"
                      : "text-gray-500 dark:text-gray-400 hover:bg-gray-200/55 dark:hover:bg-white/8 hover:text-gray-900 dark:hover:text-gray-100"
                  }`}
                >
                  <Icon className="w-[17px] h-[17px]" />
                  <span className="pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity absolute left-12 px-2.5 py-1 rounded-lg bg-gray-900 dark:bg-white text-white dark:text-gray-900 text-[11.5px] font-medium whitespace-nowrap shadow-md z-50">
                    {label}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="flex flex-col items-center gap-1.5">
            {/* Compact Engine Preset Switcher (e.g. F, F+, T, T+, S) when Sidebar is Collapsed */}
            <div ref={railPresetRef} className="relative">
              <button
                type="button"
                onClick={() => setRailPresetOpen((v) => !v)}
                title={`${t("加速档位", "Engine Preset")}: ${getEnginePresetLabel(
                  boot?.status.preset_id || "fast"
                )}`}
                className={`w-9 h-9 rounded-xl flex items-center justify-center font-mono text-[11.5px] font-bold transition cursor-pointer ${
                  railPresetOpen
                    ? "bg-[#1a73e8] text-white shadow-sm"
                    : "bg-[#eef3fe] dark:bg-blue-500/18 text-[#1967d2] dark:text-blue-300 hover:bg-[#dce8fd] dark:hover:bg-blue-500/28"
                }`}
              >
                {getEnginePresetShortCode(boot?.status.preset_id || "fast")}
              </button>

              {railPresetOpen && (
                <div className="absolute left-12 bottom-0 z-50 w-64 rounded-2xl bg-white dark:bg-[#181c26] border border-[#e3e7ef] dark:border-[#2a3142] shadow-xl p-2 space-y-1 text-left">
                  <div className="flex items-center justify-between px-2 py-1 text-[11px] font-semibold text-gray-500 dark:text-gray-400">
                    <span className="inline-flex items-center gap-1">
                      <Zap className="w-3 h-3 text-[#1a73e8]" />
                      <span>{t("加速档位", "Engine Preset")}</span>
                    </span>
                    <button
                      type="button"
                      onClick={() => setRailPresetOpen(false)}
                      className="w-5 h-5 rounded-md hover:bg-gray-100 dark:hover:bg-white/10 flex items-center justify-center text-gray-400 cursor-pointer"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                  {(boot?.presets || []).map((pr) => {
                    const active = boot?.status.preset_id === pr.id;
                    return (
                      <button
                        key={pr.id}
                        type="button"
                        onClick={() => {
                          setRailPresetOpen(false);
                          handlePresetChange(pr.id);
                        }}
                        className={`w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-xl text-xs transition cursor-pointer ${
                          active
                            ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                            : "text-gray-700 dark:text-gray-200 hover:bg-gray-100 dark:hover:bg-white/8"
                        }`}
                      >
                        <span className="inline-flex items-center gap-2 min-w-0">
                          <span className="w-6 text-center font-mono text-[11px] font-bold px-1 py-0.5 rounded bg-black/5 dark:bg-white/10 flex-shrink-0">
                            {getEnginePresetShortCode(pr.id)}
                          </span>
                          <span className="truncate">
                            {getEnginePresetLabel(pr.id, pr.label)}
                          </span>
                        </span>
                        {active && <Check className="w-3.5 h-3.5 flex-shrink-0" />}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setTab("settings")}
              title={settingsNavItem.label}
              className={`group relative w-9 h-9 rounded-xl flex items-center justify-center transition cursor-pointer ${
                tab === "settings"
                  ? "bg-[#e8eaed] dark:bg-white/12 text-[#1a73e8] dark:text-blue-400 shadow-2xs"
                  : "text-gray-500 dark:text-gray-400 hover:bg-gray-200/55 dark:hover:bg-white/8 hover:text-gray-900 dark:hover:text-white"
              }`}
            >
              <SlidersHorizontal className="w-[17px] h-[17px]" />
              <span className="pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity absolute left-12 px-2.5 py-1 rounded-lg bg-gray-900 dark:bg-white text-white dark:text-gray-900 text-[11.5px] font-medium whitespace-nowrap shadow-md z-50">
                {settingsNavItem.label}
              </span>
            </button>
            <div className="w-5 h-px bg-[#e5e7eb] dark:bg-white/10 my-0.5" />
            <button
              type="button"
              onClick={toggleLang}
              title={t("切换为英文 (EN)", "Switch to 中文")}
              className="w-9 h-9 rounded-xl hover:bg-gray-200/55 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white transition cursor-pointer"
            >
              <Languages className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              title={dark ? t("切换浅色模式", "Light Mode") : t("切换深色模式", "Dark Mode")}
              className="w-9 h-9 rounded-xl hover:bg-gray-200/55 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white transition cursor-pointer"
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </aside>
      )}

      {/* Mobile (<640px) Slide-Over Sidebar */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 sm:hidden flex">
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-2xs"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-[264px] max-w-[82vw] h-full bg-[#f8f9fa] dark:bg-[#12151c] border-r border-[#eaecef] dark:border-[#202430] shadow-2xl">
            {renderSidebarContent(() => setMobileMenuOpen(false))}
          </aside>
        </div>
      )}

      {/* Main Content Area (Top bar hidden on >=640px where left sidebar or collapsed rail is shown!) */}
      <div className="flex-1 min-w-0 flex flex-col h-full">
        {/* Mobile-Only (<640px) Compact Header */}
        <header className="sm:hidden h-11 flex-shrink-0 px-3 border-b border-[#efefef] dark:border-[#1e222d] flex items-center justify-between gap-2 bg-white/90 dark:bg-[#0e1015]/90 backdrop-blur-md">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="w-8 h-8 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-gray-600 dark:text-gray-300"
            >
              <Menu className="w-4 h-4" />
            </button>
            <span className="text-[13px] font-semibold text-gray-900 dark:text-white truncate">
              {activeNav.label}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={toggleLang}
              className="h-8 px-2 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-xs font-mono text-gray-600 dark:text-gray-300"
              title={t("切换语言", "Switch language")}
            >
              {lang === "en" ? "中文" : "EN"}
            </button>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="w-8 h-8 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-gray-600 dark:text-gray-300"
              title={t("切换深浅色", "Toggle theme")}
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>

            {showRightParams && (
              <button
                type="button"
                onClick={toggleParamsDrawer}
                className={`inline-flex items-center gap-1 h-7.5 px-2.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                  effectiveParamsOpen
                    ? "border-[#dce3f0] dark:border-blue-500/30 bg-[#f4f7fd] dark:bg-blue-500/12 text-[#1967d2] dark:text-blue-300"
                    : "border-gray-200 dark:border-white/10 text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-white/8"
                }`}
              >
                <PanelRight className="w-3.5 h-3.5" />
                <span>{t("参数栏", "Parameters")}</span>
              </button>
            )}
          </div>
        </header>

        {/* Workspace Body + Optional Right Pinned Parameter Drawer */}
        <div className="flex-1 min-h-0 flex overflow-hidden">
          {/* Primary Scrollable Workspace */}
          <main
            className={`flex-1 min-w-0 h-full ${
              tab === "gallery"
                ? "overflow-hidden p-2.5 sm:p-4"
                : "overflow-y-auto overscroll-contain p-2.5 sm:p-4"
            }`}
          >
            {/* ==================== TAB 1: 文生图 ==================== */}
            {tab === "txt2img" && (
              <div className="max-w-5xl mx-auto space-y-3 pb-8">
                <OutputStage
                  items={t2iOutputs}
                  selectedSlot={t2iSelSlot}
                  onSelectSlot={setT2iSelSlot}
                  progress={genTarget === "txt2img" ? progress : null}
                  isGenerating={isGenerating && genTarget === "txt2img"}
                  livePreviewEnabled={livePreviewEnabled}
                  onToggleLivePreview={toggleLivePreview}
                  compactHeight={stageCompact}
                  onToggleCompactHeight={toggleStageCompact}
                  telemetryText={t2iTelemetry}
                  onOpenLightbox={(urls, index) =>
                    setLightbox({
                      source: "txt2img",
                      urls,
                      index,
                      onIndexChange: (idx) => setT2iSelSlot(idx),
                    })
                  }
                  onSendToImg2Img={(it) => loadIntoImg2Img(it, "img2img")}
                  onSendToInpaint={(it) => loadIntoImg2Img(it, "inpaint")}
                  onSendToUpscale={(it) => loadIntoUpscale(it)}
                  onFavorite={handleToggleOutputFavorite}
                />

                <Composer
                  mode="txt2img"
                  state={t2i}
                  onChange={(patch) => setT2i((p) => ({ ...p, ...patch }))}
                  boot={boot}
                  lastSeed={t2iLastSeed}
                  isGenerating={isGenerating}
                  stoppingAfterCurrent={stoppingAfterCurrent}
                  queuedTasks={queueSnap?.queued_tasks || []}
                  paramsOpen={effectiveParamsOpen}
                  onToggleParams={toggleParamsDrawer}
                  onGenerate={() => submitTxt2Img(false)}
                  onEnqueue={() => submitTxt2Img(true)}
                  onCancelQueueTask={handleCancelQueueTask}
                  onClearQueue={handleClearQueue}
                  onInterrupt={handleInterrupt}
                  onImportPngFile={(f) => importPngParams(f, "txt2img")}
                  onAutoParsePaste={(txt, fb) => handleAutoParsePaste(txt, "txt2img", fb)}
                  onLoadLastParams={() => loadLastGeneratedParams("txt2img")}
                />
              </div>
            )}

            {/* ==================== TAB 2: 图生图 · 局部重绘 ==================== */}
            {tab === "img2img" && (
              <div className="max-w-6xl mx-auto space-y-3.5 pb-8">
                {/* Mode Segmented Pill Bar */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex flex-wrap rounded-xl bg-[#f2f4f7] dark:bg-[#171a23] p-1 border border-[#e6e8ee] dark:border-white/8">
                    {(
                      [
                        ["img2img", "sketch", t("图生图", "img2img")],
                        ["inpaint", "sketch", t("蒙版重绘", "Inpaint")],
                        ["inpaint_sketch", "sketch", t("涂色重绘", "Inpaint Sketch")],
                        ["inpaint", "upload", t("上传蒙版", "Upload Mask")],
                      ] as const
                    ).map(([m, mSrc, label]) => {
                      const active =
                        i2i.mode === m &&
                        (m === "img2img" || m === "inpaint_sketch" || i2i.maskSourceMode === mSrc);
                      return (
                        <button
                          key={label}
                          type="button"
                          onClick={() => setI2i((p) => ({ ...p, mode: m, maskSourceMode: mSrc }))}
                          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                            active
                              ? "bg-white dark:bg-[#252b3b] text-[#1a73e8] dark:text-blue-400 shadow-2xs font-semibold"
                              : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
                          }`}
                        >
                          {label}
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {i2i.mode === "inpaint_sketch" && (
                      <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#f8f9fb] dark:bg-[#171a23] border border-[#e6e8ee] dark:border-white/8 text-xs text-gray-700 dark:text-gray-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={i2i.sketch_inpaint_only}
                          onChange={(e) =>
                            setI2i((p) => ({ ...p, sketch_inpaint_only: e.target.checked }))
                          }
                          className="rounded accent-[#1a73e8]"
                        />
                        <span>
                          {t("仅重绘涂色区域", "Mask painted strokes only")}
                        </span>
                      </label>
                    )}

                    {(i2i.mode === "inpaint" ||
                      (i2i.mode === "inpaint_sketch" && i2i.sketch_inpaint_only)) &&
                      !i2i.inpaint_full_res && (
                        <label
                          title={t(
                            "全图重绘时隔步复用未遮罩区背景特征，仅计算蒙版邻域以加速采样",
                            "Cache unmasked background features across steps during whole-picture inpainting"
                          )}
                          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#f8f9fb] dark:bg-[#171a23] border border-[#e6e8ee] dark:border-white/8 text-xs text-gray-700 dark:text-gray-200 cursor-pointer"
                        >
                          <input
                            type="checkbox"
                            checked={i2i.inpaint_region_cache}
                            onChange={(e) =>
                              setI2i((p) => ({ ...p, inpaint_region_cache: e.target.checked }))
                            }
                            className="rounded accent-[#1a73e8]"
                          />
                          <span>
                            {t("隔步缓存（小局部inpaint加速）", "Step Cache (Small-Region Inpaint)")}
                          </span>
                        </label>
                      )}
                  </div>
                </div>

                {/* Source Canvas + Output Stage Two-Column Grid */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                  {/* Left: Source Image or Dual-Canvas Touch Inpaint / Color-Sketch Painter */}
                  <div className="space-y-3">
                    {(i2i.mode === "inpaint" && i2i.maskSourceMode === "sketch") ||
                    i2i.mode === "inpaint_sketch" ? (
                      <InpaintCanvas
                        canvasMode={i2i.mode === "inpaint_sketch" ? "color_sketch" : "mask"}
                        sketchAlpha={i2i.sketch_alpha}
                        onSketchAlphaChange={(alpha) =>
                          setI2i((p) => ({ ...p, sketch_alpha: alpha }))
                        }
                        backgroundUrl={i2iPreviewUrl}
                        onBackgroundUpload={(dataUrl, w, h) => {
                          i2iLoadSeqRef.current += 1;
                          setI2iPreviewUrl(dataUrl);
                          setI2iNaturalSize({ w, h });
                          setI2i((p) => ({
                            ...p,
                            ...(w > 0 && h > 0
                              ? { width: snapTo8(w), height: snapTo8(h) }
                              : {}),
                            init_image: dataUrl,
                            init_path: null,
                            mask_image: null,
                            sketch_image: null,
                          }));
                        }}
                        onMaskChange={(maskDataUrl) =>
                          setI2i((p) => ({ ...p, mask_image: maskDataUrl }))
                        }
                        onSketchChange={(sketchDataUrl) =>
                          setI2i((p) => ({ ...p, sketch_image: sketchDataUrl }))
                        }
                      />
                    ) : (
                      <div className="space-y-3">
                        <label className="relative flex flex-col items-center justify-center w-full h-[380px] sm:h-[440px] rounded-2xl border border-dashed border-[#cfd5e0] dark:border-[#2e3547] bg-[#f8f9fb] dark:bg-[#141720] hover:border-[#1a73e8] overflow-hidden cursor-pointer transition">
                          {i2iPreviewUrl ? (
                            <img
                              src={i2iPreviewUrl}
                              alt="Source"
                              className="w-full h-full object-contain"
                            />
                          ) : (
                            <div className="text-center px-4 text-xs text-gray-400 space-y-1.5">
                              <Upload className="w-6 h-6 mx-auto text-gray-400" />
                              <p className="font-medium text-gray-500 dark:text-gray-400">
                                {t("点击或拖入原图", "Click or drop source image")}
                              </p>
                            </div>
                          )}
                          <input
                            type="file"
                            accept="image/*"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (!f) return;
                              const seq = ++i2iLoadSeqRef.current;
                              const url = await fileToDataUrl(f);
                              const im = new Image();
                              im.onload = () => {
                                if (i2iLoadSeqRef.current !== seq) return;
                                const nw = im.naturalWidth;
                                const nh = im.naturalHeight;
                                setI2iNaturalSize({ w: nw, h: nh });
                                if (nw > 0 && nh > 0) {
                                  setI2i((p) => ({
                                    ...p,
                                    width: snapTo8(nw),
                                    height: snapTo8(nh),
                                  }));
                                }
                              };
                              im.src = url;
                              setI2iPreviewUrl(url);
                              setI2i((p) => ({
                                ...p,
                                init_image: url,
                                init_path: null,
                                mask_image: null,
                                sketch_image: null,
                              }));
                              e.target.value = "";
                            }}
                          />
                        </label>

                        {i2i.mode === "inpaint" && i2i.maskSourceMode === "upload" && (
                          <label className="relative flex flex-col items-center justify-center w-full h-44 rounded-2xl border border-dashed border-[#cfd5e0] dark:border-[#2e3547] bg-[#f8f9fb] dark:bg-[#141720] hover:border-[#1a73e8] overflow-hidden cursor-pointer transition">
                            {i2i.mask_image ? (
                              <img
                                src={i2i.mask_image}
                                alt="Mask"
                                className="w-full h-full object-contain"
                              />
                            ) : (
                              <div className="text-center px-4 text-xs text-gray-400">
                                <p className="font-medium text-gray-500 dark:text-gray-400">
                                  {t("点击上传黑白蒙版", "Click to upload binary mask")}
                                </p>
                              </div>
                            )}
                            <input
                              type="file"
                              accept="image/*"
                              className="hidden"
                              onChange={async (e) => {
                                const f = e.target.files?.[0];
                                if (!f) return;
                                const url = await fileToDataUrl(f);
                                setI2i((p) => ({ ...p, mask_image: url }));
                                e.target.value = "";
                              }}
                            />
                          </label>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Right: Read-Only Portrait Output Stage */}
                  <OutputStage
                    items={i2iOutputs}
                    selectedSlot={i2iSelSlot}
                    onSelectSlot={setI2iSelSlot}
                    progress={genTarget === "img2img" ? progress : null}
                    isGenerating={isGenerating && genTarget === "img2img"}
                    livePreviewEnabled={livePreviewEnabled}
                    onToggleLivePreview={toggleLivePreview}
                    compactHeight={stageCompact}
                    onToggleCompactHeight={toggleStageCompact}
                    telemetryText={i2iTelemetry}
                    onOpenLightbox={(urls, index) =>
                      setLightbox({
                        source: "img2img",
                        urls,
                        index,
                        onIndexChange: (idx) => setI2iSelSlot(idx),
                      })
                    }
                    onSendToImg2Img={(it) => loadIntoImg2Img(it, "img2img")}
                    onSendToInpaint={(it) => loadIntoImg2Img(it, "inpaint")}
                    onSendToUpscale={(it) => loadIntoUpscale(it)}
                    onFavorite={handleToggleOutputFavorite}
                  />
                </div>

                {/* Inline Key Img2Img / Inpaint Controls Bar (Denoising always upfront + Resize / Mask params) */}
                <div className="rounded-2xl bg-[#f8f9fb] dark:bg-[#151821] border border-[#e5e8ef] dark:border-[#262c3b] px-3.5 py-2.5 flex flex-wrap items-center gap-x-4 gap-y-2.5 text-xs">
                  {/* Key Parameter: Denoising Strength (Always visible for both img2img and inpaint!) */}
                  <div className="flex items-center gap-2">
                    <span className="font-medium text-gray-700 dark:text-gray-200 whitespace-nowrap">
                      {t("重绘幅度", "Denoising")}
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      value={i2i.denoising_strength}
                      onChange={(e) =>
                        setI2i((p) => ({ ...p, denoising_strength: Number(e.target.value) }))
                      }
                      className="agy-range w-24 sm:w-28"
                    />
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.01}
                      value={i2i.denoising_strength}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (Number.isFinite(v)) {
                          setI2i((p) => ({
                            ...p,
                            denoising_strength: Math.min(1, Math.max(0, Number(v.toFixed(2)))),
                          }));
                        }
                      }}
                      className="w-14 h-6.5 px-1.5 rounded-md bg-white dark:bg-[#1d2230] border border-[#e5e7ed] dark:border-white/10 text-right font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 outline-none focus:border-[#1a73e8]"
                    />
                  </div>

                  {!(
                    i2i.mode === "inpaint" ||
                    (i2i.mode === "inpaint_sketch" && i2i.sketch_inpaint_only)
                  ) ? (
                    <div className="flex items-center gap-1.5">
                      <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                        {t("缩放模式", "Resize mode")}
                      </span>
                      <div className="inline-flex rounded-lg bg-white dark:bg-[#1d2230] p-0.5 border border-[#e5e7ed] dark:border-white/10">
                        {([t("拉伸", "Resize"), t("裁剪", "Crop"), t("填充", "Fill")] as const).map(
                          (lbl, idx) => (
                            <button
                              key={idx}
                              type="button"
                              onClick={() => setI2i((p) => ({ ...p, resize_mode: idx }))}
                              className={`px-2.5 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                                i2i.resize_mode === idx
                                  ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                                  : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
                              }`}
                            >
                              {lbl}
                            </button>
                          )
                        )}
                      </div>
                    </div>
                  ) : (
                    <>
                    {/* Mask Mode */}
                    <div className="flex items-center gap-1.5">
                      <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                        {t("蒙版模式", "Mask mode")}
                      </span>
                      <div className="inline-flex rounded-lg bg-white dark:bg-[#1d2230] p-0.5 border border-[#e5e7ed] dark:border-white/10">
                        {(
                          [
                            [false, t("重绘蒙版", "Inpaint masked")],
                            [true, t("重绘非蒙版", "Inpaint not masked")],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={String(val)}
                            type="button"
                            onClick={() => setI2i((p) => ({ ...p, inpaint_mask_invert: val }))}
                            className={`px-2.5 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                              i2i.inpaint_mask_invert === val
                                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                                : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Masked Content Fill */}
                    <div className="flex items-center gap-1.5">
                      <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                        {t("蒙版内容", "Masked content")}
                      </span>
                      <div className="inline-flex rounded-lg bg-white dark:bg-[#1d2230] p-0.5 border border-[#e5e7ed] dark:border-white/10">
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
                            onClick={() => setI2i((p) => ({ ...p, inpainting_fill: idx }))}
                            className={`px-2 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                              i2i.inpainting_fill === idx
                                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                                : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Inpaint Area */}
                    <div className="flex items-center gap-1.5">
                      <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                        {t("重绘区域", "Inpaint area")}
                      </span>
                      <div className="inline-flex rounded-lg bg-white dark:bg-[#1d2230] p-0.5 border border-[#e5e7ed] dark:border-white/10">
                        {(
                          [
                            [false, t("全图", "Whole picture")],
                            [true, t("仅蒙版区域", "Only masked")],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={String(val)}
                            type="button"
                            onClick={() => setI2i((p) => ({ ...p, inpaint_full_res: val }))}
                            className={`px-2.5 py-1 rounded-md text-[11.5px] font-medium transition cursor-pointer ${
                              i2i.inpaint_full_res === val
                                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                                : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Edge Transition / Mask Blur */}
                    <div className="flex items-center gap-2">
                      <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                        {t("边缘过渡", "Mask blur")}
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={64}
                        value={Math.min(64, Math.max(0, i2i.mask_blur))}
                        onChange={(e) => setI2i((p) => ({ ...p, mask_blur: Number(e.target.value) }))}
                        className="agy-range w-20"
                      />
                      <ResolutionInput
                        value={i2i.mask_blur}
                        min={0}
                        max={128}
                        step={1}
                        ariaLabel={t("边缘过渡", "Mask blur")}
                        onChange={(v) => setI2i((p) => ({ ...p, mask_blur: v }))}
                      />
                    </div>

                    {/* Only-Masked Padding */}
                    {i2i.inpaint_full_res && (
                      <div className="flex items-center gap-2">
                        <span className="text-gray-500 dark:text-gray-400 whitespace-nowrap">
                          {t("局部边距", "Padding")}
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={256}
                          step={4}
                          value={Math.min(256, Math.max(0, i2i.inpaint_full_res_padding))}
                          onChange={(e) =>
                            setI2i((p) => ({ ...p, inpaint_full_res_padding: Number(e.target.value) }))
                          }
                          className="agy-range w-20"
                        />
                        <ResolutionInput
                          value={i2i.inpaint_full_res_padding}
                          min={0}
                          max={512}
                          step={4}
                          ariaLabel={t("局部边距", "Padding")}
                          onChange={(v) => setI2i((p) => ({ ...p, inpaint_full_res_padding: v }))}
                        />
                      </div>
                    )}
                    </>
                  )}
                </div>

                <Composer
                  mode="img2img"
                  state={i2i}
                  onChange={(patch) => setI2i((p) => ({ ...p, ...patch }))}
                  boot={boot}
                  lastSeed={i2iLastSeed}
                  naturalSize={i2iNaturalSize}
                  isGenerating={isGenerating}
                  stoppingAfterCurrent={stoppingAfterCurrent}
                  queuedTasks={queueSnap?.queued_tasks || []}
                  paramsOpen={effectiveParamsOpen}
                  onToggleParams={toggleParamsDrawer}
                  onGenerate={() => submitImg2Img(false)}
                  onEnqueue={() => submitImg2Img(true)}
                  onCancelQueueTask={handleCancelQueueTask}
                  onClearQueue={handleClearQueue}
                  onInterrupt={handleInterrupt}
                  onImportPngFile={(f) => importPngParams(f, "img2img")}
                  onAutoParsePaste={(txt, fb) => handleAutoParsePaste(txt, "img2img", fb)}
                  onLoadLastParams={() => loadLastGeneratedParams("img2img")}
                />
              </div>
            )}

            {/* ==================== TAB 3: 图库 ==================== */}
            {tab === "gallery" && (
              <GalleryView
                sources={boot?.browser_sources || ["New: All"]}
                onOpenLightbox={(urls, index, onIndexChange, items, onToggleFavorite) =>
                  setLightbox({
                    source: "static",
                    urls,
                    items,
                    index,
                    onIndexChange,
                    onToggleFavorite,
                  })
                }
                onSendToTxt2Img={sendGalleryToTxt2Img}
                onSendToImg2Img={(it) => loadIntoImg2Img(it, "img2img")}
                onSendToInpaint={(it) => loadIntoImg2Img(it, "inpaint")}
                onSendToUpscale={(it) => loadIntoUpscale(it)}
                onFavoriteToggled={syncFavoriteAcrossOutputs}
                onToast={showToast}
              />
            )}

            {/* ==================== TAB 4: 超分放大 ==================== */}
            {tab === "upscale" && (
              <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-5 pb-10">
                <div className="space-y-4 text-xs">
                  <label className="relative flex flex-col items-center justify-center w-full h-[380px] rounded-2xl border border-dashed border-[#cfd5e0] dark:border-[#2e3547] bg-[#f8f9fb] dark:bg-[#141720] hover:border-[#1a73e8] overflow-hidden cursor-pointer transition">
                    {extSrcUrl ? (
                      <img src={extSrcUrl} alt="Source" className="w-full h-full object-contain" />
                    ) : (
                      <div className="text-center px-6 text-gray-400 space-y-1.5">
                        <Upload className="w-6 h-6 mx-auto" />
                        <p className="font-medium text-gray-600 dark:text-gray-300">
                          {t("点击或拖入需要超分放大的图片", "Click or drop an image to upscale")}
                        </p>
                      </div>
                    )}
                    <input
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={async (e) => {
                        const f = e.target.files?.[0];
                        if (!f) return;
                        const url = await fileToDataUrl(f);
                        setExtSrcUrl(url);
                        setExtSrcData({ dataUrl: url });
                        const im = new Image();
                        im.onload = () => setExtSrcSize({ w: im.naturalWidth, h: im.naturalHeight });
                        im.src = url;
                        e.target.value = "";
                      }}
                    />
                  </label>

                  <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-4 space-y-3.5">
                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-gray-500">{t("放大倍率", "Scale by")}</span>
                        <span className="inline-flex items-center rounded-md bg-white dark:bg-[#191d27] border border-gray-200 dark:border-white/12 px-1.5 h-6.5">
                          <input
                            type="number"
                            min={1}
                            max={8}
                            step={0.05}
                            value={extScale}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (Number.isFinite(v) && v >= 1 && v <= 8) {
                                setExtScale(v);
                              }
                            }}
                            className="w-12 bg-transparent text-right font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 outline-none"
                          />
                          <span className="ml-0.5 text-[11px] font-mono text-gray-400">×</span>
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={8}
                        step={0.05}
                        value={Math.min(8, Math.max(1, extScale))}
                        onChange={(e) => setExtScale(Number(e.target.value))}
                        className="agy-range w-full"
                      />
                      {extSrcSize.w > 0 && extSrcSize.h > 0 && (
                        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[11.5px] text-gray-500">
                          <span>
                            {t("目标分辨率", "Target size")} ({extSrcSize.w}×{extSrcSize.h} →)
                          </span>
                          <div className="flex items-center gap-1.5">
                            <ResolutionInput
                              value={Math.round(extSrcSize.w * extScale)}
                              min={extSrcSize.w}
                              max={extSrcSize.w * 8}
                              step={1}
                              suffix=""
                              ariaLabel={t("超分目标宽度", "Upscale target width")}
                              onChange={(w) => {
                                const sc = Math.min(8, Math.max(1, Number((w / extSrcSize.w).toFixed(3))));
                                setExtScale(sc);
                              }}
                            />
                            <span className="text-gray-400">×</span>
                            <ResolutionInput
                              value={Math.round(extSrcSize.h * extScale)}
                              min={extSrcSize.h}
                              max={extSrcSize.h * 8}
                              step={1}
                              suffix="px"
                              ariaLabel={t("超分目标高度", "Upscale target height")}
                              onChange={(h) => {
                                const sc = Math.min(8, Math.max(1, Number((h / extSrcSize.h).toFixed(3))));
                                setExtScale(sc);
                              }}
                            />
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="block text-gray-500 mb-1">
                          {t("主放大器", "Upscaler 1")}
                        </label>
                        <select
                          value={extUp1}
                          onChange={(e) => setExtUp1(e.target.value)}
                          className="w-full h-8.5 px-2.5 rounded-lg bg-white dark:bg-[#191d27] border border-gray-200 dark:border-white/10 outline-none"
                        >
                          {(boot?.pixel_upscalers || ["SwinIR_4x.v2", "Lanczos"]).map((u) => (
                            <option key={u} value={u}>
                              {formatUpscalerLabel(u)}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="block text-gray-500 mb-1">
                          {t("混合副放大器", "Upscaler 2")}
                        </label>
                        <select
                          value={extUp2}
                          onChange={(e) => setExtUp2(e.target.value)}
                          className="w-full h-8.5 px-2.5 rounded-lg bg-white dark:bg-[#191d27] border border-gray-200 dark:border-white/10 outline-none"
                        >
                          {["None", ...(boot?.pixel_upscalers || [])].map((u) => (
                            <option key={u} value={u}>
                              {formatUpscalerLabel(u)}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    {extUp2 !== "None" && (
                      <div>
                        <div className="flex justify-between mb-1">
                          <span className="text-gray-500">
                            {t("副放大器混合比例", "Upscaler 2 visibility")}
                          </span>
                          <span className="font-mono font-semibold">{extUp2Vis}</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={extUp2Vis}
                          onChange={(e) => setExtUp2Vis(Number(e.target.value))}
                          className="agy-range w-full"
                        />
                      </div>
                    )}

                    <button
                      type="button"
                      disabled={extBusy}
                      onClick={async () => {
                        if (!extSrcData.dataUrl && !extSrcData.path) {
                          showToast(t("请先选择原图", "Select an input image first"));
                          return;
                        }
                        setExtBusy(true);
                        try {
                          const r = await studioApi.upscale({
                            image: extSrcData.dataUrl || null,
                            image_path: extSrcData.path || null,
                            scale_by: extScale,
                            upscaler_1: extUp1,
                            upscaler_2: extUp2,
                            upscaler_2_visibility: extUp2Vis,
                          });
                          setExtOut({
                            url: r.url,
                            path: r.path || undefined,
                            width: r.width,
                            height: r.height,
                            info: `${r.src_width}×${r.src_height} → ${r.width}×${r.height} (${formatUpscalerLabel(extUp1)})`,
                          });
                        } catch (err: any) {
                          showToast(err?.message || t("超分失败", "Upscale failed"));
                        } finally {
                          setExtBusy(false);
                        }
                      }}
                      className="w-full h-9 rounded-full bg-[#1a73e8] hover:bg-[#1557b0] text-white font-semibold shadow-sm transition cursor-pointer"
                    >
                      {extBusy ? t("正在超分放大...", "Upscaling...") : t("开始超分放大", "Upscale")}
                    </button>
                  </div>
                </div>

                <div className="space-y-2">
                  <div
                    onClick={() =>
                      extOut && setLightbox({ source: "static", urls: [extOut.url], index: 0 })
                    }
                    className={`w-full h-[540px] sm:h-[620px] rounded-2xl bg-[#f7f8fa] dark:bg-[#13161d] border border-[#e6e8ee] dark:border-[#242936] overflow-hidden flex items-center justify-center ${
                      extOut ? "cursor-zoom-in" : ""
                    }`}
                  >
                    {extOut ? (
                      <img src={extOut.url} alt="Upscaled" className="w-full h-full object-contain" />
                    ) : (
                      <span className="text-xs text-gray-400">
                        {t("暂无输出图像", "No output image")}
                      </span>
                    )}
                  </div>
                  {extOut && (
                    <div className="flex flex-wrap items-center justify-between gap-2 px-1">
                      <p className="text-xs font-mono text-gray-500">{extOut.info}</p>
                      <div className="flex items-center gap-1.5 text-xs">
                        <button
                          type="button"
                          onClick={() =>
                            loadIntoImg2Img(
                              {
                                url: extOut.url,
                                path: extOut.path,
                                width: extOut.width,
                                height: extOut.height,
                              },
                              "img2img"
                            )
                          }
                          className="inline-flex items-center gap-1 h-7 px-2.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#191d27] hover:bg-gray-50 text-gray-700 dark:text-gray-200 cursor-pointer"
                        >
                          <ImageIcon className="w-3.5 h-3.5" />
                          <span>{t("送到图生图", "Send to img2img")}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            loadIntoImg2Img(
                              {
                                url: extOut.url,
                                path: extOut.path,
                                width: extOut.width,
                                height: extOut.height,
                              },
                              "inpaint"
                            )
                          }
                          className="inline-flex items-center gap-1 h-7 px-2.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#191d27] hover:bg-gray-50 text-gray-700 dark:text-gray-200 cursor-pointer"
                        >
                          <Paintbrush className="w-3.5 h-3.5" />
                          <span>{t("局部重绘", "Inpaint")}</span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ==================== TAB 5: 参数检视 ==================== */}
            {tab === "inspector" && (
              <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-5 pb-10 text-xs">
                <label className="relative flex flex-col items-center justify-center w-full h-[460px] rounded-2xl border border-dashed border-[#cfd5e0] dark:border-[#2e3547] bg-[#f8f9fb] dark:bg-[#141720] hover:border-[#1a73e8] overflow-hidden cursor-pointer transition">
                  {inspImgUrl ? (
                    <img src={inspImgUrl} alt="Inspect" className="w-full h-full object-contain" />
                  ) : (
                    <div className="text-center px-6 text-gray-400 space-y-1.5">
                      <FileSearch className="w-6 h-6 mx-auto" />
                      <p className="font-medium text-gray-500 dark:text-gray-400">
                        {t("点击或拖入 PNG 图片", "Click or drop a PNG image")}
                      </p>
                    </div>
                  )}
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const url = await fileToDataUrl(f);
                      setInspImgUrl(url);
                      try {
                        const r = await studioApi.inspectPng(url);
                        setInspRaw(r.raw_infotext);
                        setInspParsed(r.parsed);
                        if (!r.found)
                          showToast(
                            t(
                              "该图片不含 parameters 元数据",
                              "No parameters metadata found in this image"
                            )
                          );
                      } catch (err: any) {
                        showToast(err?.message || t("解析失败", "Failed to inspect image"));
                      }
                      e.target.value = "";
                    }}
                  />
                </label>

                <div className="rounded-2xl border border-[#e6e8ee] dark:border-[#242936] bg-[#f9fafb] dark:bg-[#151821] p-4 flex flex-col gap-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-gray-700 dark:text-gray-200">
                      {t("生成参数", "Generation Parameters")}
                    </span>
                    {inspRaw && (
                      <button
                        type="button"
                        onClick={async () => {
                          await navigator.clipboard.writeText(inspRaw);
                          setInspCopied(true);
                          setTimeout(() => setInspCopied(false), 1400);
                        }}
                        className="inline-flex items-center gap-1 text-[#1a73e8] cursor-pointer"
                      >
                        {inspCopied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                        <span>{inspCopied ? t("已复制", "Copied") : t("复制", "Copy")}</span>
                      </button>
                    )}
                  </div>

                  <textarea
                    rows={8}
                    readOnly
                    value={inspRaw}
                    placeholder={t(
                      "上传 PNG 后在此显示完整参数文本...",
                      "Generation parameters will appear here after loading a PNG..."
                    )}
                    className="w-full p-3 rounded-xl bg-white dark:bg-[#10131a] border border-[#e6e8ee] dark:border-white/8 font-mono text-[11.5px] outline-none"
                  />

                  {Object.keys(inspParsed).length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      <button
                        type="button"
                        onClick={() => {
                          setT2i((prev) => applyParsedToTxt2Img(inspParsed, prev, boot));
                          setTab("txt2img");
                          showToast(t("已将参数填入文生图", "Applied parameters to txt2img"));
                        }}
                        className="inline-flex items-center gap-1.5 h-8.5 px-3.5 rounded-lg bg-[#1a73e8] text-white font-medium cursor-pointer"
                      >
                        <ArrowUpRight className="w-3.5 h-3.5" />
                        <span>{t("填入文生图", "Send to txt2img")}</span>
                      </button>
                      {inspImgUrl && (
                        <>
                          <button
                            type="button"
                            onClick={() =>
                              loadIntoImg2Img({ url: inspImgUrl, infotext: inspRaw }, "img2img")
                            }
                            className="inline-flex items-center gap-1.5 h-8.5 px-3 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#191d27] cursor-pointer"
                          >
                            <ImageIcon className="w-3.5 h-3.5" />
                            <span>{t("送到图生图", "Send to img2img")}</span>
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              loadIntoImg2Img({ url: inspImgUrl, infotext: inspRaw }, "inpaint")
                            }
                            className="inline-flex items-center gap-1.5 h-8.5 px-3 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#191d27] cursor-pointer"
                          >
                            <Paintbrush className="w-3.5 h-3.5" />
                            <span>{t("局部重绘", "Inpaint")}</span>
                          </button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* ==================== TAB 6: 引擎与设置 ==================== */}
            {tab === "settings" && boot && (
              <SettingsView
                options={boot.options}
                presets={boot.presets}
                status={boot.status}
                onSave={async (updates) => {
                  try {
                    const res = await studioApi.updateOptions(updates);
                    setBoot((p) => (p ? { ...p, status: res.status, options: res.options } : p));
                    if (typeof updates.live_previews_enable === "boolean") {
                      setLivePreviewEnabled(updates.live_previews_enable);
                      try {
                        window.localStorage.setItem(
                          "sdng-live-preview",
                          updates.live_previews_enable ? "1" : "0"
                        );
                      } catch {
                        // ignore
                      }
                    }
                  } catch (err: any) {
                    showToast(err?.message || t("保存配置失败", "Failed to save settings"));
                    throw err;
                  }
                }}
              />
            )}
          </main>

          {/* Desktop Right Pinned Parameter Inspector Drawer */}
          {showRightParams && paramsDrawerOpen && (
            <aside className="hidden xl:flex w-[310px] flex-shrink-0 border-l border-[#efefef] dark:border-[#1e222d] bg-[#fbfcfd] dark:bg-[#11141b] flex-col overflow-hidden">
              <div className="flex-shrink-0 px-4 py-2.5 border-b border-[#eef0f4] dark:border-white/8 flex items-center justify-between">
                <span className="text-xs font-semibold text-gray-700 dark:text-gray-200">
                  {t("参数栏", "Parameters")}
                </span>
                <button
                  type="button"
                  onClick={toggleParamsDrawer}
                  title={t("收起参数栏", "Collapse parameters")}
                  className="w-7 h-7 rounded-lg hover:bg-gray-200/60 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 cursor-pointer"
                >
                  <PanelRight className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="flex-1 min-h-0 p-4 overflow-y-auto overscroll-contain">
                <ParamsPanel
                  mode={tab === "img2img" ? "img2img" : "txt2img"}
                  state={tab === "img2img" ? i2i : t2i}
                  onChange={(patch) =>
                    tab === "img2img"
                      ? setI2i((p) => ({ ...p, ...patch }))
                      : setT2i((p) => ({ ...p, ...patch }))
                  }
                  boot={boot}
                  lastSeed={tab === "img2img" ? i2iLastSeed : t2iLastSeed}
                  naturalSize={tab === "img2img" ? i2iNaturalSize : undefined}
                  onMatchImageSize={
                    tab === "img2img"
                      ? () => {
                          if (i2iNaturalSize.w > 0) {
                            setI2i((p) => ({
                              ...p,
                              width: snapTo8(i2iNaturalSize.w),
                              height: snapTo8(i2iNaturalSize.h),
                            }));
                            showToast(
                              t(
                                `已恢复原生分辨率 ${snapTo8(i2iNaturalSize.w)}×${snapTo8(i2iNaturalSize.h)}`,
                                `Restored native resolution ${snapTo8(i2iNaturalSize.w)}×${snapTo8(i2iNaturalSize.h)}`
                              )
                            );
                          } else {
                            showToast(t("请先载入原图", "Load a source image first"));
                          }
                        }
                      : undefined
                  }
                />
              </div>
            </aside>
          )}

          {/* Mobile / Tablet Slide-Over Parameter Drawer */}
          {showRightParams && mobileParamsOpen && (
            <div className="fixed inset-0 z-50 xl:hidden flex justify-end">
              <div
                className="fixed inset-0 bg-black/40 backdrop-blur-2xs"
                onClick={() => setMobileParamsOpen(false)}
              />
              <aside className="relative z-10 w-[320px] max-w-[88vw] h-full bg-white dark:bg-[#13161e] border-l border-[#e6e8ee] dark:border-[#242936] p-4 overflow-y-auto overscroll-contain shadow-2xl">
                <div className="flex items-center justify-between pb-3 mb-3 border-b border-[#eef0f4] dark:border-white/8">
                  <span className="text-xs font-semibold">
                    {t("参数面板", "Parameters")}
                  </span>
                  <button
                    type="button"
                    onClick={() => setMobileParamsOpen(false)}
                    className="w-7 h-7 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <ParamsPanel
                  mode={tab === "img2img" ? "img2img" : "txt2img"}
                  state={tab === "img2img" ? i2i : t2i}
                  onChange={(patch) =>
                    tab === "img2img"
                      ? setI2i((p) => ({ ...p, ...patch }))
                      : setT2i((p) => ({ ...p, ...patch }))
                  }
                  boot={boot}
                  lastSeed={tab === "img2img" ? i2iLastSeed : t2iLastSeed}
                  naturalSize={tab === "img2img" ? i2iNaturalSize : undefined}
                  onMatchImageSize={
                    tab === "img2img"
                      ? () => {
                          if (i2iNaturalSize.w > 0) {
                            setI2i((p) => ({
                              ...p,
                              width: snapTo8(i2iNaturalSize.w),
                              height: snapTo8(i2iNaturalSize.h),
                            }));
                            showToast(
                              t(
                                `已恢复原生分辨率 ${snapTo8(i2iNaturalSize.w)}×${snapTo8(i2iNaturalSize.h)}`,
                                `Restored native resolution ${snapTo8(i2iNaturalSize.w)}×${snapTo8(i2iNaturalSize.h)}`
                              )
                            );
                          }
                        }
                      : undefined
                  }
                />
              </aside>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
