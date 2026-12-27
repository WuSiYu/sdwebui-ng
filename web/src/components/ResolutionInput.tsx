import React, { useEffect, useRef, useState } from "react";

interface ResolutionInputProps {
  value: number;
  onChange: (next: number) => void;
  min?: number;
  max?: number;
  step?: number;
  allowZero?: boolean;
  placeholder?: string;
  suffix?: string;
  ariaLabel?: string;
  className?: string;
}

export function snapDimension(n: number, min = 64, max = 8192, step = 8): number {
  if (!Number.isFinite(n)) return min;
  const clamped = Math.min(max, Math.max(min, n));
  return Math.min(max, Math.max(min, Math.round(clamped / step) * step));
}

export const ResolutionInput: React.FC<ResolutionInputProps> = ({
  value,
  onChange,
  min = 64,
  max = 8192,
  step = 8,
  allowZero = false,
  placeholder,
  suffix = "px",
  ariaLabel,
  className = "",
}) => {
  const formatVal = (v: number) => (allowZero && v <= 0 ? "" : String(v));
  const [text, setText] = useState<string>(() => formatVal(value));
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (document.activeElement !== inputRef.current) {
      setText(formatVal(value));
    }
  }, [value, allowZero]);

  const commit = (raw: string) => {
    const trimmed = raw.trim();
    if (allowZero && (trimmed === "" || Number(trimmed) <= 0)) {
      setText("");
      if (value !== 0) onChange(0);
      return;
    }
    const parsed = parseInt(trimmed, 10);
    if (!Number.isFinite(parsed)) {
      setText(formatVal(value));
      return;
    }
    const snapped = snapDimension(parsed, min, max, step);
    setText(String(snapped));
    if (snapped !== value) {
      onChange(snapped);
    }
  };

  return (
    <span
      className={`inline-flex items-center rounded-md bg-white dark:bg-[#141720] border border-gray-200 dark:border-white/12 focus-within:border-[#1a73e8] dark:focus-within:border-blue-400 px-1.5 h-6.5 transition ${className}`}
    >
      <input
        ref={inputRef}
        type="text"
        inputMode="numeric"
        aria-label={ariaLabel}
        value={text}
        placeholder={placeholder}
        onChange={(e) => {
          const cleaned = e.target.value.replace(/[^\d]/g, "");
          setText(cleaned);
        }}
        onBlur={() => commit(text)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            commit(text);
            inputRef.current?.blur();
          } else if (e.key === "Escape") {
            e.preventDefault();
            setText(formatVal(value));
            inputRef.current?.blur();
          } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            const delta = e.key === "ArrowUp" ? step : -step;
            const base =
              text.trim() !== "" && Number.isFinite(parseInt(text, 10))
                ? parseInt(text, 10)
                : value > 0
                ? value
                : min;
            const next =
              allowZero && base + delta < min ? 0 : snapDimension(base + delta, min, max, step);
            setText(formatVal(next));
            if (next !== value) onChange(next);
          }
        }}
        className="w-13 bg-transparent text-right font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 placeholder:text-gray-400 dark:placeholder:text-gray-500 outline-none"
      />
      {suffix && (
        <span className="ml-0.5 text-[10.5px] font-mono text-gray-400 dark:text-gray-500 select-none">
          {suffix}
        </span>
      )}
    </span>
  );
};
