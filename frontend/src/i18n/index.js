import { generated } from "./translations.generated.js";
import { extra } from "./translations.extra.js";

export const translations = {
  en: { ...generated.en, ...extra.en },
  ar: { ...generated.ar, ...extra.ar },
};

/** Translate `key` into `lang`, replacing {placeholders}. Falls back to English, then to the key. */
export function translate(lang, key, vars) {
  const text = translations[lang]?.[key] ?? translations.en[key] ?? key;
  return vars ? text.replace(/\{(\w+)\}/g, (m, name) => (name in vars ? String(vars[name]) : m)) : text;
}
