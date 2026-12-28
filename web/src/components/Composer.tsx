import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeftRight,
  ArrowUp,
  Check,
  ChevronDown,
  Code2,
  History,
  ImageUp,
  ListPlus,
  PanelRight,
  Plus,
  RotateCcw,
  Scan,
  Shuffle,
  Sparkles,
  Square,
  Trash2,
  Wand2,
  X,
} from "lucide-react";
import type {
  BootstrapData,
  Img2ImgState,
  QueueTaskSummary,
  Txt2ImgState,
} from "../types";
import { useI18n } from "../i18n";
import {
  adjustPromptWeightOnTextarea,
  looksLikeGenerationParams,
  snapTo8,
} from "../utils/prompt";
import {
  analyzePromptSyntax,
  applyAllUnescapedTagParenFixes,
  type PromptSpecialContext,
} from "../utils/promptSyntax";
import { BatchCountSelector } from "./BatchCountSelector";
import { PromptEditor } from "./PromptEditor";
import { ResolutionInput } from "./ResolutionInput";

const SIZE_PRESETS = [
  { label: "1024 × 1536", tag: "2:3", w: 1024, h: 1536 },
  { label: "832 × 1216", tag: "2:3", w: 832, h: 1216 },
  { label: "1536 × 2304", tag: "2:3", w: 1536, h: 2304 },
  { label: "1024 × 1024", tag: "1:1", w: 1024, h: 1024 },
  { label: "1536 × 1024", tag: "3:2", w: 1536, h: 1024 },
];

type PopoverId = "size" | "sampling" | "batch" | "seed" | "hires" | "lora" | null;

interface ComposerProps {
  mode: "txt2img" | "img2img";
  state: Txt2ImgState | Img2ImgState;
  onChange: (patch: Partial<Txt2ImgState & Img2ImgState>) => void;
  boot: BootstrapData | null;
  lastSeed: number;
  naturalSize?: { w: number; h: number };
  isGenerating: boolean;
  stoppingAfterCurrent?: boolean;
  queuedTasks?: QueueTaskSummary[];
  paramsOpen?: boolean;
  onToggleParams?: () => void;
  onGenerate: () => void;
  onEnqueue: () => void;
  onCancelQueueTask?: (taskId: number) => void;
  onClearQueue?: () => void;
  onInterrupt: () => void;
  onImportPngFile: (file: File) => void;
  onAutoParsePaste: (rawText: string, fallbackInsert: () => void) => void;
  onLoadLastParams: () => void;
}

const PROMPT_MONO_KEY = "sdng-prompt-mono";
const PROMPT_MONO_EVENT = "sdng-prompt-mono-change";

function getSpecialBadgeColors(kind: PromptSpecialContext["kind"]): string {
  switch (kind) {
    case "alternate":
    case "scheduled":
      return "bg-teal-500/12 dark:bg-teal-400/16 text-teal-700 dark:text-teal-300 border-teal-500/25";
    case "lora":
      return "bg-purple-500/12 dark:bg-purple-400/16 text-purple-700 dark:text-purple-300 border-purple-500/25";
    case "break":
      return "bg-indigo-500/12 dark:bg-indigo-400/16 text-indigo-700 dark:text-indigo-300 border-indigo-500/25";
    case "emphasis":
      return "bg-[#eef3fe] dark:bg-blue-500/18 text-[#1967d2] dark:text-blue-300 border-[#1a73e8]/25";
    case "deemphasis":
      return "bg-slate-500/10 dark:bg-white/8 text-slate-600 dark:text-slate-300 border-slate-400/25";
    case "escaped":
    case "comment":
    default:
      return "bg-gray-100 dark:bg-white/8 text-gray-600 dark:text-gray-300 border-gray-300/40 dark:border-white/10";
  }
}

export const Composer: React.FC<ComposerProps> = ({
  mode,
  state,
  onChange,
  boot,
  lastSeed,
  naturalSize,
  isGenerating,
  stoppingAfterCurrent = false,
  queuedTasks = [],
  paramsOpen = false,
  onToggleParams,
  onGenerate,
  onEnqueue,
  onCancelQueueTask,
  onClearQueue,
  onInterrupt,
  onImportPngFile,
  onAutoParsePaste,
  onLoadLastParams,
}) => {
  const { t } = useI18n();
  const [openPop, setOpenPop] = useState<PopoverId>(null);
  const popTitles: Record<Exclude<PopoverId, null>, string> = {
    size: t("画布尺寸", "Canvas Size"),
    sampling: t("采样参数", "Sampling"),
    batch: t("生成张数", "Batch Count"),
    seed: t("随机种子", "Seed"),
    hires: t("高清修复", "Hires. fix"),
    lora: t("插入 LoRA", "Insert LoRA"),
  };
  const [dragOver, setDragOver] = useState(false);
  const [loraWeight, setLoraWeight] = useState(0.8);
  const [loraFilter, setLoraFilter] = useState("");
  const [monospace, setMonospace] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(PROMPT_MONO_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [activeField, setActiveField] = useState<"prompt" | "negative_prompt" | null>(null);
  const [posCursor, setPosCursor] = useState<number | null>(null);
  const [negCursor, setNegCursor] = useState<number | null>(null);
  const [diagIdx, setDiagIdx] = useState(0);

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const posRef = useRef<HTMLTextAreaElement | null>(null);
  const negRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const onMonoSync = () => {
      try {
        setMonospace(window.localStorage.getItem(PROMPT_MONO_KEY) === "1");
      } catch {
        // ignore
      }
    };
    window.addEventListener(PROMPT_MONO_EVENT, onMonoSync);
    window.addEventListener("storage", onMonoSync);
    return () => {
      window.removeEventListener(PROMPT_MONO_EVENT, onMonoSync);
      window.removeEventListener("storage", onMonoSync);
    };
  }, []);

  const toggleMonospace = () => {
    const next = !monospace;
    setMonospace(next);
    try {
      window.localStorage.setItem(PROMPT_MONO_KEY, next ? "1" : "0");
      window.dispatchEvent(new Event(PROMPT_MONO_EVENT));
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (!openPop) return;
    const onDocDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpenPop(null);
      }
    };
    document.addEventListener("mousedown", onDocDown);
    return () => document.removeEventListener("mousedown", onDocDown);
  }, [openPop]);

  const handleKeyDown = (
    e: React.KeyboardEvent<HTMLTextAreaElement>,
    field: "prompt" | "negative_prompt"
  ) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (isGenerating) onEnqueue();
      else onGenerate();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      const delta = e.key === "ArrowUp" ? 0.1 : -0.1;
      adjustPromptWeightOnTextarea(e.currentTarget, delta, (nextVal) =>
        onChange({ [field]: nextVal })
      );
    }
  };

  const t2i = state as Txt2ImgState;
  const i2i = state as Img2ImgState;
  const enableHrFlag = mode === "txt2img" && Boolean(t2i.enable_hr);
  const knownLoras = boot ? boot.loras : undefined;

  const posAnalysis = useMemo(
    () =>
      analyzePromptSyntax(state.prompt, {
        knownLoras,
        steps: state.steps,
        enableHr: enableHrFlag,
        cursorOffset: activeField === "prompt" ? posCursor : null,
      }),
    [state.prompt, knownLoras, state.steps, enableHrFlag, activeField, posCursor]
  );

  const negAnalysis = useMemo(
    () =>
      analyzePromptSyntax(state.negative_prompt, {
        knownLoras,
        steps: state.steps,
        enableHr: enableHrFlag,
        cursorOffset: activeField === "negative_prompt" ? negCursor : null,
      }),
    [state.negative_prompt, knownLoras, state.steps, enableHrFlag, activeField, negCursor]
  );

  const allDiagnostics = useMemo(() => {
    const list = [
      ...posAnalysis.diagnostics.map((d) => ({ ...d, field: "prompt" as const })),
      ...negAnalysis.diagnostics.map((d) => ({ ...d, field: "negative_prompt" as const })),
    ];
    list.sort((a, b) => {
      if (a.severity !== b.severity) return a.severity === "error" ? -1 : 1;
      if (a.field !== b.field) return a.field === "prompt" ? -1 : 1;
      return a.start - b.start;
    });
    return list;
  }, [posAnalysis.diagnostics, negAnalysis.diagnostics]);

  const totalTagParenFixes =
    posAnalysis.unescapedTagParenFixes.length + negAnalysis.unescapedTagParenFixes.length;

  const handleEscapeAllTagParens = () => {
    const patch: Partial<Txt2ImgState & Img2ImgState> = {};
    if (posAnalysis.unescapedTagParenFixes.length > 0) {
      patch.prompt = applyAllUnescapedTagParenFixes(
        state.prompt,
        posAnalysis.unescapedTagParenFixes
      );
    }
    if (negAnalysis.unescapedTagParenFixes.length > 0) {
      patch.negative_prompt = applyAllUnescapedTagParenFixes(
        state.negative_prompt,
        negAnalysis.unescapedTagParenFixes
      );
    }
    onChange(patch);
  };

  const activeDiag =
    allDiagnostics.length > 0 ? allDiagnostics[diagIdx % allDiagnostics.length] : null;

  const focusDiagnostic = () => {
    if (!allDiagnostics.length) return;
    const idx = diagIdx % allDiagnostics.length;
    const d = allDiagnostics[idx];
    const targetEl = d.field === "prompt" ? posRef.current : negRef.current;
    if (targetEl) {
      targetEl.focus();
      targetEl.setSelectionRange(d.start, d.end);
      if (d.field === "prompt") setPosCursor(d.start);
      else setNegCursor(d.start);
    }
    if (allDiagnostics.length > 1) {
      setDiagIdx((idx + 1) % allDiagnostics.length);
    }
  };

  const activeCursorInfo =
    activeField === "prompt"
      ? posAnalysis.cursorInfo
      : activeField === "negative_prompt"
      ? negAnalysis.cursorInfo
      : null;

  const hasNativeSize = mode === "img2img" && Boolean(naturalSize && naturalSize.w > 0 && naturalSize.h > 0);
  const nativeW = hasNativeSize && naturalSize ? snapTo8(naturalSize.w) : 0;
  const nativeH = hasNativeSize && naturalSize ? snapTo8(naturalSize.h) : 0;
  const isNativeActive = hasNativeSize && state.width === nativeW && state.height === nativeH;

  const handlePromptPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const plain = e.clipboardData?.getData("text/plain") || "";
    if (!plain.trim()) {
      const imgFile = Array.from(e.clipboardData?.files || []).find((f) =>
        f.type.startsWith("image/")
      );
      if (imgFile) {
        e.preventDefault();
        onImportPngFile(imgFile);
      }
      return;
    }
    if (!looksLikeGenerationParams(plain)) {
      return;
    }
    e.preventDefault();
    const el = e.currentTarget;
    const selStart = el.selectionStart ?? state.prompt.length;
    const selEnd = el.selectionEnd ?? state.prompt.length;
    const curVal = state.prompt;
    const fallbackInsert = () => {
      const merged = curVal.slice(0, selStart) + plain + curVal.slice(selEnd);
      onChange({ prompt: merged });
    };
    onAutoParsePaste(plain, fallbackInsert);
  };

  const loras = (boot?.loras || []).filter((l) =>
    l.toLowerCase().includes(loraFilter.trim().toLowerCase())
  );

  const insertLoraTag = (name: string) => {
    const tag = `<lora:${name}:${Number(loraWeight.toFixed(2))}>`;
    const nextPrompt = `${state.prompt.trimEnd()} ${tag}`.trim();
    onChange({ prompt: nextPrompt });
    setOpenPop(null);
  };

  return (
    <div
      ref={wrapRef}
      onDragOver={(e) => {
        if (Array.from(e.dataTransfer?.types || []).includes("Files")) {
          e.preventDefault();
          setDragOver(true);
        }
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        setDragOver(false);
        const f = e.dataTransfer?.files?.[0];
        if (f && f.type.startsWith("image/")) {
          e.preventDefault();
          onImportPngFile(f);
        }
      }}
      className={`@container relative rounded-[22px] bg-white dark:bg-[#151821] border transition-all duration-200 px-4 pt-2.5 pb-3 ${
        dragOver
          ? "border-[#1a73e8] shadow-[0_8px_30px_rgba(26,115,232,0.18)]"
          : "border-[#dce3f0] dark:border-[#283044] shadow-[0_4px_24px_rgba(37,99,235,0.06),0_1px_2px_rgba(15,23,42,0.03)] focus-within:border-[#93c5fd] dark:focus-within:border-blue-500/60 focus-within:shadow-[0_8px_30px_rgba(37,99,235,0.12)]"
      }`}
    >
      {/* Top Action & Quick Parameter Bar (Fixed above auto-growing prompts so Generate never jumps) */}
      <div className="flex flex-wrap items-center gap-1.5 pb-2.5 mb-2 border-b border-[#f0f2f6] dark:border-white/8">
        <input
          ref={fileRef}
          type="file"
          accept="image/png,image/webp,image/jpeg,image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onImportPngFile(f);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          onClick={onLoadLastParams}
          title={t(
            "载入最后一张生成图片的参数（不含 Seed）",
            "Load parameters from last generated image (excluding Seed)"
          )}
          className="inline-flex items-center justify-center gap-1 h-7 px-2 rounded-lg text-xs font-medium text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white hover:bg-gray-100 dark:hover:bg-white/8 transition cursor-pointer"
        >
          <History className="w-3.5 h-3.5 flex-shrink-0" />
          <span className="hidden @[620px]:inline">{t("上次参数", "Last Params")}</span>
        </button>

        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          title={t("从 PNG 读取参数", "Import parameters from PNG")}
          className="inline-flex items-center justify-center gap-1 h-7 px-2 rounded-lg text-xs font-medium text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white hover:bg-gray-100 dark:hover:bg-white/8 transition cursor-pointer"
        >
          <ImageUp className="w-3.5 h-3.5 flex-shrink-0" />
          <span className="hidden @[620px]:inline">{t("导图", "Import PNG")}</span>
        </button>

        <button
          type="button"
          onClick={toggleMonospace}
          title={
            monospace
              ? t("切换回默认比例字体", "Switch to default proportional font")
              : t("切换提示词为等宽字体 (Monospace)", "Switch prompt inputs to monospace font")
          }
          className={`inline-flex items-center justify-center gap-1 h-7 px-2 rounded-lg text-xs font-medium transition cursor-pointer ${
            monospace
              ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
              : "text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white hover:bg-gray-100 dark:hover:bg-white/8"
          }`}
        >
          <Code2 className="w-3.5 h-3.5 flex-shrink-0" />
          <span className="hidden @[620px]:inline">{t("等宽", "Mono")}</span>
        </button>

        {(state.prompt || state.negative_prompt) && (
          <button
            type="button"
            onClick={() => onChange({ prompt: "", negative_prompt: "" })}
            title={t("清空提示词", "Clear prompts")}
            className="inline-flex items-center justify-center w-7 h-7 rounded-lg text-gray-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10 transition cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        )}

        <span className="h-3.5 w-px bg-gray-200 dark:bg-white/10 mx-0.5 hidden sm:inline-block" />

        {/* Parameters toggle comes first among parameter pills when top mobile header (<640px) is hidden (`sm:inline-flex`) */}
        {onToggleParams && (
          <button
            type="button"
            onClick={onToggleParams}
            title={
              paramsOpen
                ? t("收起右侧参数栏", "Close right parameters panel")
                : t("展开右侧参数栏", "Open right parameters panel")
            }
            className={`hidden sm:inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
              paramsOpen
                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                : "bg-[#f4f6f9] dark:bg-white/6 text-gray-600 dark:text-gray-400 hover:bg-gray-200/70 dark:hover:bg-white/10"
            }`}
          >
            <PanelRight className="w-3.5 h-3.5" />
            <span>{t("参数栏", "Parameters")}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => setOpenPop((p) => (p === "size" ? null : "size"))}
          className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
            openPop === "size"
              ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
              : "bg-[#f4f6f9] dark:bg-white/6 text-gray-700 dark:text-gray-300 hover:bg-gray-200/70 dark:hover:bg-white/10"
          }`}
        >
          <span>
            {state.width}×{state.height}
          </span>
          <ChevronDown className="w-3 h-3 opacity-65" />
        </button>

        <button
          type="button"
          onClick={() => setOpenPop((p) => (p === "seed" ? null : "seed"))}
          className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
            openPop === "seed" || state.seed !== -1
              ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
              : "bg-[#f4f6f9] dark:bg-white/6 text-gray-700 dark:text-gray-300 hover:bg-gray-200/70 dark:hover:bg-white/10"
          }`}
        >
          <span className="font-mono max-w-[130px] truncate">
            {state.seed === -1 ? "Seed" : `Seed ${state.seed}`}
          </span>
          <ChevronDown className="w-3 h-3 opacity-65" />
        </button>

        <button
          type="button"
          onClick={() => setOpenPop((p) => (p === "sampling" ? null : "sampling"))}
          className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
            openPop === "sampling"
              ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
              : "bg-[#f4f6f9] dark:bg-white/6 text-gray-700 dark:text-gray-300 hover:bg-gray-200/70 dark:hover:bg-white/10"
          }`}
        >
          <span>
            {state.sampler_name} · {state.steps} · CFG {state.cfg_scale}
            {mode === "img2img" ? ` · ${t("重绘", "Denoise")} ${i2i.denoising_strength}` : ""}
          </span>
          <ChevronDown className="w-3 h-3 opacity-65" />
        </button>

        {mode === "txt2img" && (
          <button
            type="button"
            onClick={() => setOpenPop((p) => (p === "hires" ? null : "hires"))}
            className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
              t2i.enable_hr || openPop === "hires"
                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
                : "bg-[#f4f6f9] dark:bg-white/6 text-gray-600 dark:text-gray-400 hover:bg-gray-200/70"
            }`}
          >
            <Sparkles className="w-3 h-3" />
            <span>{t2i.enable_hr ? `Hires ${t2i.hr_scale}×` : "Hires"}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => setOpenPop((p) => (p === "lora" ? null : "lora"))}
          className={`inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium transition cursor-pointer ${
            openPop === "lora"
              ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
              : "bg-[#f4f6f9] dark:bg-white/6 text-gray-600 dark:text-gray-400 hover:bg-gray-200/70"
          }`}
        >
          <span>LoRA</span>
          <ChevronDown className="w-3 h-3 opacity-65" />
        </button>

        {/* Right-Aligned Action Group: Batch Count (xN) Tight Next to Queue / Stop / Generate */}
        <div className="ml-auto flex items-center gap-1.5 flex-shrink-0">
          <button
            type="button"
            onClick={() => setOpenPop((p) => (p === "batch" ? null : "batch"))}
            title={t("生成张数", "Batch count")}
            className={`inline-flex items-center gap-1 h-8 px-2.5 rounded-full font-mono text-xs font-semibold transition cursor-pointer ${
              openPop === "batch" || state.batch_count > 1
                ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300"
                : "bg-[#f4f6f9] dark:bg-white/6 text-gray-700 dark:text-gray-300 hover:bg-gray-200/70 dark:hover:bg-white/10"
            }`}
          >
            <span>x{state.batch_count}</span>
            <ChevronDown className="w-3 h-3 opacity-65" />
          </button>

          {isGenerating ? (
            <>
              <button
                type="button"
                onClick={onEnqueue}
                title={t(
                  "不中断当前任务，将当前参数加入生成队列 (Ctrl+Enter)",
                  "Add current parameters to generation queue without interrupting (Ctrl+Enter)"
                )}
                className="inline-flex items-center gap-1.5 h-8 px-3 rounded-full bg-[#1a73e8] hover:bg-[#1557b0] dark:bg-[#3b82f6] dark:hover:bg-[#2563eb] text-white text-xs font-semibold shadow-2xs transition cursor-pointer"
              >
                <ListPlus className="w-3.5 h-3.5" />
                <span>
                  {t("队列", "Queue")}
                  {queuedTasks.length > 0 ? ` (${queuedTasks.length})` : ""}
                </span>
              </button>

              <button
                type="button"
                onClick={onInterrupt}
                title={
                  stoppingAfterCurrent
                    ? t("再次点击立即中断当前图片", "Click again to abort current image immediately")
                    : t(
                        "点击后等待当前图片完成即停止；点第二下立即中断",
                        "Click once to stop after current image; click twice to abort now"
                      )
                }
                className={`inline-flex items-center gap-1.5 h-8 px-3.5 rounded-full text-white text-xs font-semibold shadow-sm transition cursor-pointer ${
                  stoppingAfterCurrent
                    ? "bg-red-600 hover:bg-red-700 animate-pulse"
                    : "bg-amber-500 hover:bg-amber-600 dark:bg-amber-600 dark:hover:bg-amber-500"
                }`}
              >
                <Square className="w-3 h-3 fill-current" />
                <span>
                  {stoppingAfterCurrent
                    ? t("立即停止", "Stop Now")
                    : t("停止", "Stop")}
                </span>
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={onGenerate}
              className="inline-flex items-center gap-1.5 h-8 pl-3.5 pr-3 rounded-full bg-[#1a73e8] hover:bg-[#1557b0] dark:bg-[#3b82f6] dark:hover:bg-[#2563eb] text-white text-xs font-semibold shadow-[0_2px_8px_rgba(26,115,232,0.28)] transition cursor-pointer"
            >
              <span>{t("生成", "Generate")}</span>
              <ArrowUp className="w-3.5 h-3.5 stroke-[2.4]" />
            </button>
          )}
        </div>
      </div>

      {/* Pending Queue Strip (Visible whenever tasks are waiting in queue) */}
      {queuedTasks.length > 0 && (
        <div className="mb-2 px-2.5 py-1.5 rounded-xl bg-[#f4f7fd] dark:bg-blue-500/10 border border-[#dbe7fd] dark:border-blue-500/25 flex flex-wrap items-center gap-1.5 text-[11.5px]">
          <span className="font-semibold text-[#1967d2] dark:text-blue-300 mr-0.5">
            {t(`队列等待 (${queuedTasks.length})`, `Queued (${queuedTasks.length})`)}:
          </span>
          {queuedTasks.map((qt, idx) => (
            <span
              key={qt.task_id}
              className="inline-flex items-center gap-1 max-w-[240px] pl-2 pr-1 py-0.5 rounded-lg bg-white dark:bg-[#1a2030] border border-[#dce4f4] dark:border-white/10 text-gray-700 dark:text-gray-200"
            >
              <span className="font-mono text-[10.5px] text-[#1967d2] dark:text-blue-300">
                #{idx + 1}
              </span>
              <span className="truncate">
                {qt.mode === "img2img" ? t("重绘", "i2i") : t("文生图", "t2i")} x{qt.batch_count} · {qt.summary}
              </span>
              {onCancelQueueTask && (
                <button
                  type="button"
                  onClick={() => onCancelQueueTask(qt.task_id)}
                  title={t("移出队列", "Remove from queue")}
                  className="w-4 h-4 rounded hover:bg-gray-200/80 dark:hover:bg-white/15 flex items-center justify-center text-gray-400 hover:text-red-500 cursor-pointer flex-shrink-0"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </span>
          ))}
          {queuedTasks.length > 1 && onClearQueue && (
            <button
              type="button"
              onClick={onClearQueue}
              className="ml-auto text-[11px] font-medium text-gray-500 hover:text-red-600 dark:text-gray-400 dark:hover:text-red-400 cursor-pointer px-1.5"
            >
              {t("清空队列", "Clear all")}
            </button>
          )}
        </div>
      )}

      {/* Expandable Parameter Popover with Explicit Close "X" Button */}
      {openPop && (
        <div className="mb-2.5 p-3 rounded-2xl bg-[#f8f9fb] dark:bg-[#1b1f2b] border border-[#e5e8ef] dark:border-[#2c3345] shadow-sm text-xs">
          <div className="flex items-center justify-between pb-2 mb-2.5 border-b border-[#eaedf3] dark:border-white/8">
            <span className="font-semibold text-gray-700 dark:text-gray-200">
              {popTitles[openPop]}
            </span>
            <button
              type="button"
              onClick={() => setOpenPop(null)}
              title={t("关闭", "Close")}
              className="w-6 h-6 rounded-lg hover:bg-gray-200/70 dark:hover:bg-white/10 flex items-center justify-center text-gray-500 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white transition cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          {openPop === "size" && (
            <div className="space-y-3">
              <div className="flex flex-wrap gap-1.5">
                {mode === "img2img" && (
                  <button
                    type="button"
                    disabled={!hasNativeSize}
                    onClick={() => {
                      if (hasNativeSize) {
                        onChange({ width: nativeW, height: nativeH });
                      }
                    }}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-left transition ${
                      !hasNativeSize
                        ? "bg-gray-100/70 dark:bg-white/4 border-dashed border-gray-200 dark:border-white/10 text-gray-400 dark:text-gray-500 cursor-not-allowed"
                        : isNativeActive
                        ? "bg-[#eef3fe] dark:bg-blue-500/20 border-[#1a73e8]/40 text-[#1967d2] dark:text-blue-300 font-semibold cursor-pointer"
                        : "bg-white dark:bg-[#141720] border-gray-200 dark:border-white/10 text-gray-700 dark:text-gray-200 hover:bg-gray-50 cursor-pointer"
                    }`}
                  >
                    <Scan className="w-3.5 h-3.5" />
                    <span>{t("原生分辨率", "Native")}</span>
                    {hasNativeSize && (
                      <span className="font-mono text-[11px] opacity-75">
                        {nativeW}×{nativeH}
                      </span>
                    )}
                  </button>
                )}
                {SIZE_PRESETS.map((pr) => {
                  const active = state.width === pr.w && state.height === pr.h;
                  return (
                    <button
                      key={pr.label}
                      type="button"
                      onClick={() => onChange({ width: pr.w, height: pr.h })}
                      className={`px-2.5 py-1.5 rounded-lg border text-left transition cursor-pointer ${
                        active
                          ? "bg-[#eef3fe] dark:bg-blue-500/20 border-[#1a73e8]/40 text-[#1967d2] dark:text-blue-300 font-semibold"
                          : "bg-white dark:bg-[#141720] border-gray-200 dark:border-white/10 text-gray-700 dark:text-gray-300 hover:bg-gray-50"
                      }`}
                    >
                      <span>{pr.label}</span>
                      <span className="ml-1.5 text-[11px] opacity-65">{pr.tag}</span>
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => onChange({ width: state.height, height: state.width })}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#141720] hover:bg-gray-50 text-gray-700 dark:text-gray-200 cursor-pointer"
                >
                  <ArrowLeftRight className="w-3.5 h-3.5" />
                  <span>{t("宽高互换", "Swap")}</span>
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <div className="flex items-center justify-between mb-1.5 text-gray-500">
                    <span>{t("宽度", "Width")}</span>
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
                  <div className="flex items-center justify-between mb-1.5 text-gray-500">
                    <span>{t("高度", "Height")}</span>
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
              </div>
            </div>
          )}

          {openPop === "sampling" && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-gray-500 mb-1">{t("采样器", "Sampler")}</label>
                  <select
                    value={state.sampler_name}
                    onChange={(e) => onChange({ sampler_name: e.target.value })}
                    className="w-full h-8 px-2.5 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 text-gray-800 dark:text-gray-100 outline-none"
                  >
                    {(boot?.samplers || ["DPM++ 2M"]).map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-gray-500 mb-1">{t("调度器", "Scheduler")}</label>
                  <select
                    value={state.scheduler}
                    onChange={(e) => onChange({ scheduler: e.target.value })}
                    className="w-full h-8 px-2.5 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 text-gray-800 dark:text-gray-100 outline-none"
                  >
                    {(boot?.schedulers || ["Automatic", "Karras"]).map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                <div>
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>Steps</span>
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
                <div>
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>CFG Scale</span>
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
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>{t("CFG 防过曝", "CFG Rescale")}</span>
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
                <div>
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>Clip skip</span>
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
              {mode === "img2img" && (
                <div>
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>{t("重绘幅度", "Denoising")}</span>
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
            </div>
          )}

          {openPop === "batch" && (
            <BatchCountSelector
              value={state.batch_count}
              onChange={(n) => onChange({ batch_count: n, batch_size: 1 })}
            />
          )}

          {openPop === "seed" && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-gray-500">Seed:</span>
              <input
                type="number"
                value={state.seed}
                onChange={(e) => onChange({ seed: Number(e.target.value) })}
                className="flex-1 min-w-[140px] h-8 px-2.5 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 font-mono text-gray-800 dark:text-gray-100 outline-none"
              />
              <button
                type="button"
                onClick={() => onChange({ seed: -1 })}
                className="inline-flex items-center gap-1 h-8 px-2.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#141720] hover:bg-gray-50 text-gray-700 dark:text-gray-200 cursor-pointer"
              >
                <Shuffle className="w-3.5 h-3.5" />
                <span>{t("随机 (-1)", "Random (-1)")}</span>
              </button>
              <button
                type="button"
                onClick={() => lastSeed >= 0 && onChange({ seed: lastSeed })}
                className="inline-flex items-center gap-1 h-8 px-2.5 rounded-lg border border-gray-200 dark:border-white/10 bg-white dark:bg-[#141720] hover:bg-gray-50 text-gray-700 dark:text-gray-200 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>
                  {t("复用", "Reuse")} ({lastSeed >= 0 ? lastSeed : t("无", "None")})
                </span>
              </button>
            </div>
          )}

          {openPop === "hires" && mode === "txt2img" && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="inline-flex items-center gap-2 font-medium text-gray-800 dark:text-gray-100 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={t2i.enable_hr}
                    onChange={(e) => onChange({ enable_hr: e.target.checked })}
                    className="rounded accent-[#1a73e8]"
                  />
                  <span>{t("启用高清修复", "Enable Hires. fix")}</span>
                </label>

                <div className="flex items-center gap-1.5 text-[11.5px] text-gray-500">
                  <span>{t("目标分辨率", "Target size")}</span>
                  <ResolutionInput
                    value={t2i.hr_resize_x}
                    allowZero
                    min={64}
                    max={8192}
                    step={8}
                    placeholder={String(snapTo8(t2i.width * t2i.hr_scale))}
                    suffix=""
                    ariaLabel={t("高清目标宽度", "Hires target width")}
                    onChange={(w) => onChange({ hr_resize_x: w })}
                  />
                  <span className="text-gray-400">×</span>
                  <ResolutionInput
                    value={t2i.hr_resize_y}
                    allowZero
                    min={64}
                    max={8192}
                    step={8}
                    placeholder={String(snapTo8(t2i.height * t2i.hr_scale))}
                    suffix="px"
                    ariaLabel={t("高清目标高度", "Hires target height")}
                    onChange={(h) => onChange({ hr_resize_y: h })}
                  />
                  {(t2i.hr_resize_x > 0 || t2i.hr_resize_y > 0) && (
                    <button
                      type="button"
                      onClick={() => onChange({ hr_resize_x: 0, hr_resize_y: 0 })}
                      className="px-1.5 py-0.5 rounded bg-gray-200/70 dark:bg-white/10 text-[11px] text-gray-600 dark:text-gray-300 hover:text-gray-900 cursor-pointer"
                    >
                      {t("按倍率", "Auto")}
                    </button>
                  )}
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                <div>
                  <label className="block text-gray-500 mb-1">{t("放大算法", "Upscaler")}</label>
                  <select
                    value={t2i.hr_upscaler}
                    onChange={(e) => onChange({ hr_upscaler: e.target.value })}
                    className="w-full h-8 px-2 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 text-gray-800 dark:text-gray-100 outline-none"
                  >
                    {(boot?.upscalers || ["Latent"]).map((u) => (
                      <option key={u} value={u}>
                        {u === "SwinIR_4x.v2" ? "SwinIR v2" : u}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <div className="flex items-center justify-between mb-1 text-gray-500">
                    <span>{t("倍率", "Scale")}</span>
                    <span className="inline-flex items-center rounded-md bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/12 px-1.5 h-6">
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
                        className="w-12 bg-transparent text-right font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 outline-none"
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
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>{t("重绘幅度", "Denoising")}</span>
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
                <div>
                  <div className="flex justify-between mb-1 text-gray-500">
                    <span>{t("二阶段步数 (0=同主)", "Hires steps")}</span>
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
            </div>
          )}

          {openPop === "lora" && (
            <div className="space-y-2.5">
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={loraFilter}
                  onChange={(e) => setLoraFilter(e.target.value)}
                  placeholder={t("搜索 LoRA...", "Search LoRA...")}
                  className="flex-1 h-8 px-2.5 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 outline-none"
                />
                <span className="text-gray-500">
                  {t("权重", "Weight")} {loraWeight.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.05}
                  value={loraWeight}
                  onChange={(e) => setLoraWeight(Number(e.target.value))}
                  className="agy-range w-24"
                />
              </div>
              <div className="max-h-36 overflow-y-auto flex flex-wrap gap-1.5">
                {loras.length === 0 ? (
                  <span className="text-gray-400 py-1">
                    {t("未检测到可用 LoRA 模型", "No LoRA models found")}
                  </span>
                ) : (
                  loras.map((l) => (
                    <button
                      key={l}
                      type="button"
                      onClick={() => insertLoraTag(l)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/10 hover:border-[#1a73e8] text-gray-700 dark:text-gray-200 transition cursor-pointer"
                    >
                      <Plus className="w-3 h-3 text-[#1a73e8]" />
                      <span>{l}</span>
                    </button>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Auto-Expanding Syntax-Highlighted Positive Prompt */}
      <PromptEditor
        textareaRef={posRef}
        value={state.prompt}
        spans={posAnalysis.spans}
        variant="positive"
        monospace={monospace}
        minHeight={104}
        maxHeight={440}
        onChange={(nextVal) => onChange({ prompt: nextVal })}
        onCursorChange={setPosCursor}
        onFocusField={() => setActiveField("prompt")}
        onBlurField={() => setActiveField((prev) => (prev === "prompt" ? null : prev))}
        onPaste={handlePromptPaste}
        onKeyDown={(e) => handleKeyDown(e, "prompt")}
        placeholder={t(
          "正向提示词（可直接粘贴整段生成参数或 PNG 图片自动识别）...",
          "Positive prompt (paste full generation parameters or a PNG image to auto-parse)..."
        )}
      />

      {/* Auto-Expanding Syntax-Highlighted Negative Prompt */}
      <div className="border-t border-dashed border-[#eef0f4] dark:border-white/8 pt-2 mt-1.5">
        <PromptEditor
          textareaRef={negRef}
          value={state.negative_prompt}
          spans={negAnalysis.spans}
          variant="negative"
          monospace={monospace}
          minHeight={60}
          maxHeight={260}
          onChange={(nextVal) => onChange({ negative_prompt: nextVal })}
          onCursorChange={setNegCursor}
          onFocusField={() => setActiveField("negative_prompt")}
          onBlurField={() =>
            setActiveField((prev) => (prev === "negative_prompt" ? null : prev))
          }
          onKeyDown={(e) => handleKeyDown(e, "negative_prompt")}
          placeholder={t("反向提示词...", "Negative prompt...")}
        />
      </div>

      {/* Non-Intrusive Syntax Diagnostics & Live Cursor Context Bar */}
      {(state.prompt.length > 0 || state.negative_prompt.length > 0) && (
        <div className="mt-1.5 pt-1.5 border-t border-[#f2f4f8] dark:border-white/6 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 min-h-[22px] text-[11px]">
          {/* Left: Syntax Diagnostics & 1-Click Fix */}
          <div className="flex items-center gap-1.5 min-w-0 max-w-full">
            {activeDiag ? (
              <>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={focusDiagnostic}
                  title={t(
                    allDiagnostics.length > 1
                      ? "点击跳转定位，再次点击切换下一处问题"
                      : "点击跳转定位到问题位置",
                    "Click to jump to diagnostic span"
                  )}
                  className={`inline-flex items-center gap-1 min-w-0 max-w-full text-left rounded-md px-1.5 py-0.5 transition cursor-pointer ${
                    activeDiag.severity === "error"
                      ? "text-red-600 dark:text-red-400 bg-red-500/8 hover:bg-red-500/14"
                      : "text-amber-700 dark:text-amber-300 bg-amber-500/10 hover:bg-amber-500/16"
                  }`}
                >
                  {activeDiag.severity === "error" ? (
                    <AlertCircle className="w-3 h-3 flex-shrink-0" />
                  ) : (
                    <AlertTriangle className="w-3 h-3 flex-shrink-0" />
                  )}
                  {allDiagnostics.length > 1 && (
                    <span className="font-mono text-[10px] opacity-80 flex-shrink-0">
                      {(diagIdx % allDiagnostics.length) + 1}/{allDiagnostics.length}
                    </span>
                  )}
                  <span className="opacity-75 flex-shrink-0">
                    {activeDiag.field === "prompt"
                      ? t("[正向]", "[Pos]")
                      : t("[反向]", "[Neg]")}
                  </span>
                  <span className="truncate">
                    {t(activeDiag.messageZh, activeDiag.messageEn)}
                  </span>
                </button>

                {totalTagParenFixes > 0 && (
                  <button
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={handleEscapeAllTagParens}
                    title={t(
                      "将所有疑似 Danbooru 消歧义标签的括号自动转义为 \\(...\\)",
                      "Escape all unescaped Danbooru tag parentheses as \\(...\\)"
                    )}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-amber-500/15 hover:bg-amber-500/25 text-amber-800 dark:text-amber-200 font-medium transition cursor-pointer flex-shrink-0"
                  >
                    <Wand2 className="w-3 h-3" />
                    <span>
                      {t(
                        totalTagParenFixes > 1
                          ? `一键转义 (${totalTagParenFixes})`
                          : "一键转义 \\( \\)",
                        totalTagParenFixes > 1
                          ? `Escape (${totalTagParenFixes})`
                          : "Escape \\( \\)"
                      )}
                    </span>
                  </button>
                )}
              </>
            ) : (
              <span className="inline-flex items-center gap-1 text-gray-400 dark:text-gray-500 select-none">
                <Check className="w-3 h-3 text-emerald-500/80" />
                <span>{t("语法正常", "Syntax OK")}</span>
              </span>
            )}
          </div>

          {/* Right: Live Cursor Effective Weight & Special Syntax Context */}
          <div className="ml-auto flex items-center gap-1.5 flex-shrink-0 max-w-full">
            {activeCursorInfo ? (
              <>
                {activeCursorInfo.specialContext && (
                  <span
                    className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md border text-[10.5px] leading-tight ${getSpecialBadgeColors(
                      activeCursorInfo.specialContext.kind
                    )}`}
                  >
                    <span className="font-medium">
                      {t(
                        activeCursorInfo.specialContext.badgeZh,
                        activeCursorInfo.specialContext.badgeEn
                      )}
                    </span>
                    {(activeCursorInfo.specialContext.detailZh ||
                      activeCursorInfo.specialContext.detailEn) && (
                      <span className="opacity-80 hidden sm:inline">
                        ·{" "}
                        {t(
                          activeCursorInfo.specialContext.detailZh || "",
                          activeCursorInfo.specialContext.detailEn || ""
                        )}
                      </span>
                    )}
                  </span>
                )}

                {!activeCursorInfo.specialContext?.hideWeight && (
                  <span className="inline-flex items-center gap-1.5 text-gray-500 dark:text-gray-400">
                    {activeCursorInfo.tokenText && (
                      <span className="font-mono max-w-[150px] truncate text-gray-600 dark:text-gray-300">
                        {activeCursorInfo.tokenText}
                      </span>
                    )}
                    <span
                      title={t(
                        "当前光标处词条的实际乘算等效权重（可用 Ctrl+↑/↓ 调整）",
                        "Effective cumulative attention weight at cursor (Ctrl+↑/↓ to adjust)"
                      )}
                      className={`font-mono px-1.5 py-0.5 rounded-md text-[10.5px] leading-tight ${
                        activeCursorInfo.effectiveWeight > 1.805
                          ? "bg-red-500/15 text-red-700 dark:text-red-300 font-semibold"
                          : activeCursorInfo.effectiveWeight > 1.38
                          ? "bg-amber-500/15 text-amber-800 dark:text-amber-200 font-semibold"
                          : activeCursorInfo.effectiveWeight > 1.005
                          ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                          : activeCursorInfo.effectiveWeight < 0.995
                          ? "bg-slate-500/10 dark:bg-white/8 text-slate-600 dark:text-slate-300 font-medium"
                          : "bg-gray-100 dark:bg-white/6 text-gray-500 dark:text-gray-400"
                      }`}
                    >
                      {activeCursorInfo.effectiveWeight.toFixed(2)}×
                    </span>
                  </span>
                )}
              </>
            ) : (
              <span className="text-gray-400/75 dark:text-gray-500/75 select-none hidden sm:inline">
                {t("Ctrl+↑/↓ 调整词权重", "Ctrl+↑/↓ adjust weight")}
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
