import React, { useCallback, useEffect, useLayoutEffect, useRef } from "react";
import type { PromptHighlightSpan } from "../utils/promptSyntax";

interface PromptEditorProps {
  textareaRef?: React.RefObject<HTMLTextAreaElement | null>;
  value: string;
  spans: PromptHighlightSpan[];
  placeholder: string;
  variant: "positive" | "negative";
  monospace: boolean;
  minHeight: number;
  maxHeight: number;
  onChange: (nextValue: string) => void;
  onCursorChange: (offset: number | null) => void;
  onFocusField?: () => void;
  onBlurField?: () => void;
  onPaste?: (e: React.ClipboardEvent<HTMLTextAreaElement>) => void;
  onKeyDown?: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void;
}

function getSpanClassName(
  span: PromptHighlightSpan,
  variant: "positive" | "negative"
): string {
  const classes: string[] = [];

  switch (span.kind) {
    case "comment":
      classes.push("text-gray-400 dark:text-gray-500");
      break;
    case "escape_slash":
      classes.push("text-gray-400/70 dark:text-gray-500/75");
      break;
    case "lora_punct":
      classes.push(
        "text-purple-500/90 dark:text-purple-300/85 bg-purple-500/[0.08] dark:bg-purple-400/[0.13]"
      );
      break;
    case "lora_name":
      classes.push(
        "text-purple-700 dark:text-purple-200 bg-purple-500/[0.08] dark:bg-purple-400/[0.13]"
      );
      break;
    case "lora_weight":
      classes.push(
        "text-fuchsia-700 dark:text-fuchsia-200 bg-purple-500/[0.12] dark:bg-purple-400/[0.18]"
      );
      break;
    case "keyword_break":
      classes.push(
        "text-indigo-600 dark:text-indigo-300 bg-indigo-500/[0.11] dark:bg-indigo-400/[0.18] rounded-[3px]"
      );
      break;
    case "punct_emphasis":
      classes.push("text-[#1a73e8] dark:text-blue-400");
      break;
    case "weight_value":
      classes.push(
        "text-[#1557b0] dark:text-sky-300 bg-[#1a73e8]/[0.10] dark:bg-blue-400/[0.16] rounded-[2px]"
      );
      break;
    case "punct_deemphasis":
      classes.push("text-slate-400 dark:text-slate-500");
      break;
    case "punct_schedule":
    case "schedule_when":
      classes.push(
        "text-teal-600 dark:text-teal-300 bg-teal-500/[0.10] dark:bg-teal-400/[0.16] rounded-[2px]"
      );
      break;
    case "escaped_char":
    case "plain":
    default: {
      const w = span.weight;
      if (w > 1.805) {
        classes.push(
          "text-red-900 dark:text-red-200 bg-red-500/[0.13] dark:bg-red-400/[0.18] rounded-[3px]"
        );
      } else if (w > 1.38) {
        classes.push(
          "text-amber-950 dark:text-amber-100 bg-amber-500/[0.12] dark:bg-amber-400/[0.16] rounded-[3px]"
        );
      } else if (w > 1.005) {
        classes.push(
          "text-[#0f3d91] dark:text-blue-100 bg-[#1a73e8]/[0.075] dark:bg-blue-400/[0.13] rounded-[3px]"
        );
      } else if (w < 0.995) {
        classes.push(
          "text-slate-500 dark:text-slate-400 bg-slate-500/[0.06] dark:bg-white/[0.045] rounded-[3px]"
        );
      } else {
        classes.push(
          variant === "positive"
            ? "text-[#111827] dark:text-gray-100"
            : "text-gray-600 dark:text-gray-300"
        );
      }
      break;
    }
  }

  if (span.activeBracketMatch) {
    classes.push("bg-[#1a73e8]/22 dark:bg-blue-400/30 rounded-[2px]");
  }

  if (span.diagnostic === "error") {
    classes.push(
      "underline decoration-wavy decoration-red-500 dark:decoration-red-400 decoration-[1.5px] underline-offset-[3px]"
    );
  } else if (span.diagnostic === "warning") {
    classes.push(
      "underline decoration-wavy decoration-amber-500 dark:decoration-amber-400 decoration-[1.5px] underline-offset-[3px]"
    );
  }

  return classes.join(" ");
}

export const PromptEditor: React.FC<PromptEditorProps> = ({
  textareaRef,
  value,
  spans,
  placeholder,
  variant,
  monospace,
  minHeight,
  maxHeight,
  onChange,
  onCursorChange,
  onFocusField,
  onBlurField,
  onPaste,
  onKeyDown,
}) => {
  const localTaRef = useRef<HTMLTextAreaElement | null>(null);
  const taRef = textareaRef || localTaRef;
  const preRef = useRef<HTMLPreElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const syncLayout = useCallback(() => {
    const ta = taRef.current;
    const pre = preRef.current;
    if (!ta) return;

    ta.style.height = "0px";
    const nextH = Math.min(maxHeight, Math.max(minHeight, ta.scrollHeight));
    ta.style.height = `${nextH}px`;

    if (pre) {
      // Match exact inner content width of `<textarea>` after vertical scrollbar reservation
      pre.style.width = `${ta.clientWidth}px`;
      pre.style.height = `${ta.clientHeight}px`;
      pre.scrollTop = ta.scrollTop;
      pre.scrollLeft = ta.scrollLeft;
    }
  }, [maxHeight, minHeight, taRef]);

  useLayoutEffect(() => {
    syncLayout();
  }, [value, monospace, syncLayout]);

  useEffect(() => {
    window.addEventListener("resize", syncLayout);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined" && containerRef.current) {
      ro = new ResizeObserver(() => {
        syncLayout();
      });
      ro.observe(containerRef.current);
    }
    return () => {
      window.removeEventListener("resize", syncLayout);
      ro?.disconnect();
    };
  }, [syncLayout]);

  const syncScroll = () => {
    const ta = taRef.current;
    const pre = preRef.current;
    if (!ta || !pre) return;
    pre.scrollTop = ta.scrollTop;
    pre.scrollLeft = ta.scrollLeft;
  };

  const reportCursor = (el: HTMLTextAreaElement) => {
    onCursorChange(el.selectionStart ?? 0);
  };

  // Identical typography metrics across `<pre>` mirror and native `<textarea>` guarantee zero cursor drift.
  const sharedMetrics: React.CSSProperties = {
    fontFamily: monospace
      ? '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace'
      : "inherit",
    fontSize: variant === "positive" ? "14.5px" : "13px",
    lineHeight: variant === "positive" ? "23.5px" : "21px",
    fontWeight: 400,
    fontStyle: "normal",
    letterSpacing: "0px",
    fontVariantLigatures: "none",
    tabSize: 4,
    whiteSpace: "pre-wrap",
    overflowWrap: "break-word",
    wordBreak: "break-word",
    padding: "2px 0px",
    margin: 0,
    border: 0,
    boxSizing: "border-box",
  };

  return (
    <div ref={containerRef} className="relative w-full">
      {value.length > 0 && (
        <pre
          ref={preRef}
          aria-hidden="true"
          style={sharedMetrics}
          className="pointer-events-none select-none absolute top-0 left-0 overflow-hidden"
        >
          {spans.map((sp) => (
            <span
              key={`${sp.start}-${sp.end}`}
              className={getSpanClassName(sp, variant)}
            >
              {sp.text}
            </span>
          ))}
          {value.endsWith("\n") ? "\n" : null}
        </pre>
      )}

      <textarea
        ref={taRef}
        rows={variant === "positive" ? 4 : 2}
        value={value}
        spellCheck={false}
        style={{
          ...sharedMetrics,
          minHeight: `${minHeight}px`,
          maxHeight: `${maxHeight}px`,
        }}
        onChange={(e) => {
          onChange(e.target.value);
          reportCursor(e.currentTarget);
        }}
        onScroll={syncScroll}
        onSelect={(e) => reportCursor(e.currentTarget)}
        onKeyUp={(e) => reportCursor(e.currentTarget)}
        onClick={(e) => reportCursor(e.currentTarget)}
        onFocus={(e) => {
          onFocusField?.();
          reportCursor(e.currentTarget);
        }}
        onBlur={() => {
          onBlurField?.();
          onCursorChange(null);
        }}
        onPaste={onPaste}
        onKeyDown={onKeyDown}
        placeholder={placeholder}
        className={`relative block w-full overflow-y-auto bg-transparent resize-none outline-none selection:bg-[#1a73e8]/22 dark:selection:bg-blue-400/28 placeholder:text-gray-400 dark:placeholder:text-gray-500 ${
          value.length > 0
            ? "text-transparent caret-[#111827] dark:caret-gray-100"
            : variant === "positive"
            ? "text-[#111827] dark:text-gray-100"
            : "text-gray-600 dark:text-gray-300"
        }`}
      />
    </div>
  );
};
