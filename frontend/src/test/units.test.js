import { describe, expect, it } from "vitest";
import { translate, translations } from "../i18n/index.js";
import { fmt, signed } from "../utils/format.js";
import { heatColor, rulColor } from "../utils/status.js";

describe("translations", () => {
  const placeholders = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(",");

  it("English and Arabic define exactly the same keys", () => {
    expect(Object.keys(translations.ar).sort()).toEqual(Object.keys(translations.en).sort());
  });

  it("no empty strings and identical placeholders in both languages", () => {
    for (const key of Object.keys(translations.en)) {
      expect(translations.en[key].trim(), key).not.toBe("");
      expect(translations.ar[key].trim(), key).not.toBe("");
      expect(placeholders(translations.ar[key]), `placeholders of ${key}`).toBe(placeholders(translations.en[key]));
    }
  });

  it("fills {placeholders}, falls back to English and then to the key", () => {
    expect(translate("en", "engine_n", { n: 7 })).toBe("Engine 7");
    expect(translate("ar", "engine_n", { n: 7 })).toBe("المحرك 7");
    expect(translate("ar", "definitely_missing_key")).toBe("definitely_missing_key");
    expect(translate("en", "plan_before", { f: 10 })).toContain("10");      // unfilled placeholders stay visible
    expect(translate("en", "plan_before", { f: 10 })).toContain("{h}");
  });
});

describe("format helpers", () => {
  it("formats numbers with Latin digits and handles missing values", () => {
    expect(fmt(1234.567, 1)).toBe("1,234.6");
    expect(fmt(null)).toBe("–");
    expect(fmt(Infinity)).toBe("∞");
    expect(signed(2.34)).toBe("\u200E+2.3");
    expect(signed(-2.34)).toBe("\u200E-2.3");     // LRM keeps the minus on the left in Arabic text
  });

  it("colors: red when RUL is low, green when high, transparent for missing heat values", () => {
    expect(rulColor(0)).toBe("rgb(229,72,77)");
    expect(rulColor(125)).toBe("rgb(48,164,108)");
    expect(heatColor(null, 0, 1)).toBe("transparent");
    expect(heatColor(1, 1, 5)).toBe(rulColor(125));
  });
});
