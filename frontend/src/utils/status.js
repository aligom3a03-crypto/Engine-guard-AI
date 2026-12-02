export const STATUS_ORDER = ["critical", "warning", "ok"];
export const STATUS_COLORS = { critical: "#E5484D", warning: "#F5A524", ok: "#30A46C" };
export const PALETTE = ["#0E7C86", "#E5484D", "#F5A524", "#6E56CF", "#30A46C", "#3E63DD"];
export const DEFENSE_COLORS = {
  fedavg: "#E5484D",
  median: "#0E7C86",
  trimmed_mean: "#6E56CF",
  krum: "#F5A524",
  multikrum: "#3E63DD",
};

/** Red -> amber -> green for a remaining-useful-life value in [0, cap]. */
export function rulColor(value, cap = 125) {
  const t = Math.max(0, Math.min(1, value / cap));
  const stops = [
    [229, 72, 77],
    [245, 165, 36],
    [48, 164, 108],
  ];
  const [a, b, f] = t < 0.5 ? [stops[0], stops[1], t / 0.5] : [stops[1], stops[2], (t - 0.5) / 0.5];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * f)).join(",")})`;
}

/** Green (low error) -> red (high error) for heat-map cells. */
export function heatColor(value, min, max) {
  if (value === null || value === undefined) return "transparent";
  const span = max - min || 1;
  return rulColor((1 - (value - min) / span) * 125, 125);
}
