import { useMemo, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import { translations } from "../i18n/index.js";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import ChartCard from "../components/ChartCard.jsx";
import ChartTooltip from "../components/ChartTooltip.jsx";
import EmptyState from "../components/EmptyState.jsx";
import Segmented from "../components/Segmented.jsx";
import StatCard from "../components/StatCard.jsx";
import { DEFENSE_COLORS, STATUS_COLORS, heatColor } from "../utils/status.js";
import { fmt } from "../utils/format.js";

const has = (key) => key in translations.en;

/** "Nice" tick values (1, 1.5, 2, 3, 5, 7.5 x 10^n) inside [lo, hi] for a log axis. */
function logTicks(lo, hi) {
  const out = [];
  for (let p = -1; p <= 6; p += 1) {
    for (const m of [1, 1.5, 2, 3, 5, 7.5]) {
      const v = m * 10 ** p;
      if (v >= lo && v <= hi) out.push(v);
    }
  }
  return out;
}

function SecurityView({ d }) {
  const { t } = useSettings();
  const [attack, setAttack] = useState(d.attacks[0]);
  const [metric, setMetric] = useState("rmse");
  const [log, setLog] = useState(true);
  const digits = metric === "rmse" ? 2 : 0;

  const pcts = useMemo(() => [0, ...[...new Set(d.rows.filter((r) => r.attack === attack).map((r) => r.malicious_pct))].sort((a, b) => a - b)], [d, attack]);
  const value = (defense, pct) => {
    const row = d.rows.find((r) => r.defense === defense && (pct === 0 ? r.attack === "none" : r.attack === attack && r.malicious_pct === pct));
    return row ? row[metric] : null;
  };
  const chartData = pcts.map((pct) => ({ pct, ...Object.fromEntries(d.defenses.map((df) => [df, value(df, pct)])) }));

  const worst = pcts[pcts.length - 1];
  const fedavgWorst = value("fedavg", worst);
  const others = d.defenses.filter((x) => x !== "fedavg").map((x) => ({ defense: x, v: value(x, worst) })).filter((x) => x.v !== null).sort((a, b) => a.v - b.v);
  const best = others[0];

  const all = d.defenses.flatMap((df) => pcts.map((p) => value(df, p))).filter((v) => v !== null);
  const [min, max] = [Math.min(...all), Math.max(...all)];

  return (
    <div className="stack">
      <section className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div className="row">
            <span className="label">{t("attack")}</span>
            <Segmented label={t("attack")} value={attack} onChange={setAttack} options={d.attacks.map((a) => ({ value: a, label: t(`attack_${a}`) }))} />
          </div>
          <div className="row">
            <span className="label">{t("metric")}</span>
            <Segmented label={t("metric")} value={metric} onChange={setMetric} options={[{ value: "rmse", label: t("metric_rmse") }, { value: "score", label: t("metric_score") }]} />
            <label className="row small" style={{ cursor: "pointer" }}>
              <input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /> {t("log_scale")}
            </label>
          </div>
        </div>
      </section>

      <div className="grid cols-32">
        <ChartCard title={t(`attack_${attack}`)} subtitle={t("sec_note")}>
          <ResponsiveContainer width="100%" height={340}>
            <LineChart data={chartData} margin={{ top: 4, right: 16, left: 0, bottom: 22 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="pct" ticks={pcts} domain={[0, "dataMax"]} tickFormatter={(v) => `${v}%`} label={{ value: t("malicious_pct"), position: "insideBottom", offset: -10 }} />
              <YAxis scale={log ? "log" : "linear"} domain={log ? [min * 0.85, max * 1.15] : [0, "auto"]} ticks={log ? logTicks(min * 0.85, max * 1.15) : undefined} allowDataOverflow tickFormatter={(v) => fmt(v, v < 10 ? 1 : 0)} />
              <Tooltip content={<ChartTooltip digits={digits} labelFormatter={(v) => `${v}%`} nameMap={Object.fromEntries(d.defenses.map((x) => [x, t(`def_${x}`)]))} />} />
              <Legend verticalAlign="top" formatter={(v) => t(`def_${v}`)} />
              {d.defenses.map((df) => (
                <Line key={df} dataKey={df} stroke={DEFENSE_COLORS[df]} strokeWidth={df === "fedavg" ? 3.5 : 2.5} strokeDasharray={df === "fedavg" ? "6 4" : undefined} dot={{ r: 4 }} connectNulls isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        <div className="stack">
          <h3 className="card-title">{t("sec_kpi", { pct: worst })}</h3>
          {fedavgWorst !== null && <StatCard label={t("sec_kpi_fedavg")} value={fmt(fedavgWorst, digits)} color={STATUS_COLORS.critical} />}
          {best && <StatCard label={t("sec_kpi_best", { name: t(`def_${best.defense}`) })} value={fmt(best.v, digits)} color={STATUS_COLORS.ok} />}
        </div>
      </div>

      <ChartCard title={`${t("heatmap_title")} — ${t(`attack_${attack}`)}`}>
        <div style={{ overflowX: "auto" }}>
          <table className="heat">
            <thead>
              <tr>
                <th className="row-h">{t("defense")}</th>
                {pcts.map((p) => (
                  <th key={p}>{p}%</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.defenses.map((df) => (
                <tr key={df}>
                  <th className="row-h">{t(`def_${df}`)}</th>
                  {pcts.map((p) => {
                    const v = value(df, p);
                    return (
                      <td key={p} style={{ background: heatColor(v, min, max) }}>
                        {fmt(v, metric === "rmse" ? 1 : 0)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>

      <div className="grid cols-2">
        <section className="card">
          <h3 className="card-title">{t("threats_title")}</h3>
          <ul className="about-list">
            {d.attacks.map((a) => (
              <li key={a}>
                <b>{t(`attack_${a}`)}</b> — {t(`attack_${a}_d`)}
              </li>
            ))}
          </ul>
        </section>
        <section className="card">
          <h3 className="card-title">{t("defenses_title")}</h3>
          <ul className="about-list">
            {d.defenses.filter((x) => has(`def_${x}_d`)).map((x) => (
              <li key={x}>
                <b>{t(`def_${x}`)}</b> — {t(`def_${x}_d`)}
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}

export default function Security() {
  const { t } = useSettings();
  const sec = useApi((o) => api.security(o), []);
  return (
    <>
      <PageHeader title={t("sec_title")} subtitle={t("sec_sub")} />
      <Async state={sec}>{(d) => (d.available && d.attacks.length ? <SecurityView d={d} /> : <EmptyState />)}</Async>
    </>
  );
}
