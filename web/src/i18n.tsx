import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export type UILang = "zh" | "en";

interface I18nContextValue {
  lang: UILang;
  isEn: boolean;
  setLang: (next: UILang) => void;
  toggleLang: () => void;
  t: (zh: string, en: string) => string;
}

function detectInitialLang(): UILang {
  try {
    const saved = window.localStorage.getItem("sdng-lang");
    if (saved === "en" || saved === "zh") return saved;
  } catch {
    // ignore
  }
  try {
    const nav = (window.navigator.language || "").toLowerCase();
    if (nav.startsWith("zh")) return "zh";
  } catch {
    // ignore
  }
  return "en";
}

const I18nContext = createContext<I18nContextValue>({
  lang: "en",
  isEn: true,
  setLang: () => {},
  toggleLang: () => {},
  t: (_zh, en) => en,
});

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<UILang>(detectInitialLang);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    try {
      window.localStorage.setItem("sdng-lang", lang);
    } catch {
      // ignore
    }
  }, [lang]);

  const setLang = useCallback((next: UILang) => {
    setLangState(next);
  }, []);

  const toggleLang = useCallback(() => {
    setLangState((prev) => (prev === "zh" ? "en" : "zh"));
  }, []);

  const t = useCallback(
    (zh: string, en: string) => (lang === "en" ? en : zh),
    [lang]
  );

  const value = useMemo(
    () => ({
      lang,
      isEn: lang === "en",
      setLang,
      toggleLang,
      t,
    }),
    [lang, setLang, toggleLang, t]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
};

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
