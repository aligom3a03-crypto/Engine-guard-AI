import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { translate } from "../i18n/index.js";

const STORAGE_KEY = "engineguard.settings";
const DEFAULTS = { lang: "en", model: null, critical: 30, warning: 60 };

const SettingsContext = createContext(null);

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    return { ...DEFAULTS, ...saved };
  } catch {
    return { ...DEFAULTS };
  }
}

export function SettingsProvider({ children }) {
  const [settings, setSettings] = useState(load);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      /* storage unavailable (private mode): settings just won't persist */
    }
    document.documentElement.lang = settings.lang;
    document.documentElement.dir = settings.lang === "ar" ? "rtl" : "ltr";
  }, [settings]);

  const t = useCallback((key, vars) => translate(settings.lang, key, vars), [settings.lang]);
  const setLang = useCallback((lang) => setSettings((s) => ({ ...s, lang })), []);
  const setModel = useCallback((model) => setSettings((s) => ({ ...s, model })), []);
  const setThresholds = useCallback((critical, warning) => {
    const c = Math.max(1, Math.round(Number(critical) || DEFAULTS.critical));
    const w = Math.max(c + 1, Math.round(Number(warning) || DEFAULTS.warning));
    setSettings((s) => ({ ...s, critical: c, warning: w }));
  }, []);
  const resetThresholds = useCallback(
    () => setSettings((s) => ({ ...s, critical: DEFAULTS.critical, warning: DEFAULTS.warning })),
    [],
  );

  const value = useMemo(
    () => ({
      ...settings,
      dir: settings.lang === "ar" ? "rtl" : "ltr",
      isRtl: settings.lang === "ar",
      t,
      setLang,
      setModel,
      setThresholds,
      resetThresholds,
      // query parameters shared by every fleet-related request
      query: {
        model: settings.model || undefined,
        critical: settings.critical,
        warning: Math.max(settings.warning, settings.critical + 1),
      },
    }),
    [settings, t, setLang, setModel, setThresholds, resetThresholds],
  );

  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings() {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error("useSettings must be used inside <SettingsProvider>");
  return ctx;
}
