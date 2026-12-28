import React, { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";

export const BATCH_COUNT_PRESETS = [1, 2, 4, 8, 16, 32, 64, 128, 256] as const;

interface BatchCountSelectorProps {
  value: number;
  onChange: (nextCount: number) => void;
}

export const BatchCountSelector: React.FC<BatchCountSelectorProps> = ({ value, onChange }) => {
  const { t } = useI18n();
  const isPreset = (BATCH_COUNT_PRESETS as readonly number[]).includes(value);
  const [customMode, setCustomMode] = useState<boolean>(!isPreset);
  const [draft, setDraft] = useState<string>(String(value));
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isPreset) {
      setCustomMode(true);
    }
    if (document.activeElement !== inputRef.current) {
      setDraft(String(value));
    }
  }, [value, isPreset]);

  const selectPreset = (n: number) => {
    setCustomMode(false);
    setDraft(String(n));
    onChange(n);
  };

  const activateCustom = () => {
    setCustomMode(true);
    setDraft(String(value));
    requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
  };

  const commitDraft = (raw: string) => {
    const parsed = parseInt(raw, 10);
    const clamped = Number.isFinite(parsed)
      ? Math.max(1, Math.min(512, parsed))
      : Math.max(1, value || 1);
    setDraft(String(clamped));
    if (clamped !== value) {
      onChange(clamped);
    }
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1 rounded-xl bg-[#f1f3f7] dark:bg-[#141720] p-1 border border-[#e5e8ef] dark:border-white/8">
        {BATCH_COUNT_PRESETS.map((n) => {
          const active = !customMode && value === n;
          return (
            <button
              key={n}
              type="button"
              onClick={() => selectPreset(n)}
              className={`flex-1 min-w-[44px] h-7 px-1.5 rounded-lg text-xs font-mono transition cursor-pointer ${
                active
                  ? "bg-white dark:bg-[#252b3b] text-[#1a73e8] dark:text-blue-400 font-semibold shadow-2xs"
                  : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
              }`}
            >
              x{n}
            </button>
          );
        })}
        <button
          type="button"
          onClick={activateCustom}
          className={`flex-1 min-w-[54px] h-7 px-2 rounded-lg text-[11.5px] whitespace-nowrap transition cursor-pointer ${
            customMode
              ? "bg-white dark:bg-[#252b3b] text-[#1a73e8] dark:text-blue-400 font-semibold shadow-2xs"
              : "text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
          }`}
        >
          {t("自定义", "Custom")}
        </button>
      </div>

      {customMode && (
        <div className="flex items-center justify-between gap-2 pt-0.5">
          <span className="text-[11.5px] text-gray-500 dark:text-gray-400">
            {t("自定义张数 (1–512)", "Custom count (1–512)")}
          </span>
          <div className="inline-flex items-center gap-1.5">
            <span className="text-xs font-mono text-gray-400">x</span>
            <input
              ref={inputRef}
              type="number"
              min={1}
              max={512}
              value={draft}
              onChange={(e) => {
                const raw = e.target.value;
                setDraft(raw);
                if (raw.trim() !== "") {
                  const parsed = parseInt(raw, 10);
                  if (Number.isFinite(parsed)) {
                    onChange(Math.max(1, Math.min(512, parsed)));
                  }
                }
              }}
              onBlur={(e) => commitDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  commitDraft((e.target as HTMLInputElement).value);
                }
              }}
              className="w-20 h-7.5 px-2 rounded-lg bg-white dark:bg-[#191d27] border border-[#dce1ea] dark:border-[#2c3345] text-center font-mono font-semibold text-xs text-gray-800 dark:text-gray-100 outline-none focus:border-[#1a73e8]"
            />
          </div>
        </div>
      )}
    </div>
  );
};
