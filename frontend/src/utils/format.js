const cache = {};
const nf = (digits) =>
  (cache[digits] ||= new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }));

/** Always Latin digits so numbers match the reports/README in both languages. */
export function fmt(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  if (!Number.isFinite(value)) return value > 0 ? "∞" : "-∞";
  const text = nf(digits).format(value);
  // A left-to-right mark keeps "-3.0" from rendering as "3.0-" inside right-to-left (Arabic) text.
  return value < 0 ? `\u200E${text}` : text;
}

export const fmtInt = (value) => fmt(value, 0);
export const signed = (value, digits = 1) => (value > 0 ? "\u200E+" : "") + fmt(value, digits);
