import { useEffect, useMemo, useState } from "react";
import { Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceDot, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import ChartCard from "../components/ChartCard.jsx";
import DataTable from "../components/DataTable.jsx";
import Gauge from "../components/Gauge.jsx";
import Notice from "../components/Notice.jsx";
import Segmented from "../components/Segmented.jsx";
import StatCard from "../components/StatCard.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import { rulColor, STATUS_COLORS } from "../utils/status.js";
import { fmt } from "../utils/format.js";

const MODEL_KEYS = { "Mean baseline": "qm_mean", "Flights only": "qm_flights", "Flights + temperature": "qm_both" };

function BandChart({ curve, current, xLabel, yLabel, color, xDigits = 0 }) {
  const { t } = useSettings();
  const data = curve.x.map((x, i) => ({ x, low: curve.low[i], band: curve.high[i] - curve.low[i], mid: curve.mid[i], high: curve.high[i] }));
  const tip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const p = payload[0].payload;
    return (
      <div className="tooltip">
        <b>
          {xLabel}: {fmt(p.x, xDigits)}
        </b>
        <div>{t("median")}: {fmt(p.mid, 0)}</div>
        <div>{t("band")}: {fmt(p.low, 0)} – {fmt(p.high, 0)}</div>
      </div>
    );
  };
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 18 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis type="number" dataKey="x" domain={["dataMin", "dataMax"]} tickFormatter={(v) => fmt(v, xDigits)} label={{ value: xLabel, position: "insideBottom", offset: -10 }} />
        <YAxis domain={[0, "auto"]} label={{ value: yLabel, angle: -90, position: "insideLeft" }} />
        <Tooltip content={tip} />
        <Area dataKey="low" stackId="band" stroke="none" fill="transparent" isAnimationActive={false} legendType="none" />
        <Area dataKey="band" stackId="band" stroke="none" fill="#0E7C86" fillOpacity={0.18} name={t("band")} isAnimationActive={false} />
        <Line dataKey="mid" stroke="#0E7C86" strokeWidth={3} dot={false} name={t("median")} isAnimationActive={false} />
        <ReferenceDot x={current.x} y={current.y} r={7} fill={color} stroke="#fff" strokeWidth={2} ifOverflow="extendDomain" />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function starPoints(cx, cy, outer, spikes = 5) {
  const inner = outer * 0.45;
  const pts = [];
  for (let i = 0; i < spikes * 2; i += 1) {
    const r = i % 2 === 0 ? outer : inner;
    const a = (Math.PI / spikes) * i - Math.PI / 2;
    pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`);
  }
  return pts.join(" ");
}

function StarShape({ cx, cy, fill }) {
  if (cx === undefined || cy === undefined) return null;
  return <polygon points={starPoints(cx, cy, 12)} fill={fill} stroke="#fff" strokeWidth="2" />;
}

function TrainingMap({ meta, current, color }) {
  const { t } = useSettings();
  const cap = meta.meta.rul_cap;
  const buckets = [0, 25, 50, 75, 100].map((lo) => ({
    name: `${lo}–${lo + 25}`,
    color: rulColor(lo + 12.5, cap),
    data: meta.sample.cycle.map((c, i) => ({ x: c, y: meta.sample.temp_c[i], rul: meta.sample.rul[i] })).filter((p) => p.rul >= lo && (lo === 100 ? p.rul <= cap : p.rul < lo + 25)),
  }));
  return (
    <ResponsiveContainer width="100%" height={340}>
      <ScatterChart margin={{ top: 4, right: 16, left: 8, bottom: 22 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis type="number" dataKey="x" name={t("flights_axis")} label={{ value: t("flights_axis"), position: "insideBottom", offset: -10 }} />
        <YAxis type="number" dataKey="y" name={t("temp_axis")} domain={["auto", "auto"]} width={70} tickFormatter={(v) => fmt(v, 0)} label={{ value: t("temp_axis"), angle: -90, position: "insideLeft", offset: 4 }} />
        <ZAxis range={[22, 22]} />
        <Tooltip cursor={{ strokeDasharray: "3 3" }} content={() => null} />
        <Legend verticalAlign="top" itemSorter={null} />
        {buckets.map((b) => (
          <Scatter key={b.name} name={`${t("rem_axis")} ${b.name}`} data={b.data} fill={b.color} fillOpacity={0.55} isAnimationActive={false} />
        ))}
        <Scatter name={t("your_engine")} data={[{ x: current.x, y: current.y }]} fill={color} shape={<StarShape />} isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

function Estimator({ meta }) {
  const { t, query } = useSettings();
  const d = meta.defaults;
  const [flights, setFlights] = useState(String(d.flights));
  const [hours, setHours] = useState(String(d.hours));
  const [unit, setUnit] = useState("C");
  const [temp, setTemp] = useState(String(d.temperature_c));
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const f = Number(flights);
  const h = Number(hours);
  const tp = Number(temp);
  const valid = Number.isInteger(f) && f >= 1 && f <= 5000 && h > 0 && temp.trim() !== "" && Number.isFinite(tp);

  useEffect(() => {
    if (!valid) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      setBusy(true);
      api
        .predict({ flights: f, hours: h, temperature: tp, unit, critical: query.critical, warning: query.warning }, { signal: controller.signal })
        .then((r) => {
          setResult(r);
          setError(null);
        })
        .catch((e) => e?.name !== "AbortError" && setError(e))
        .finally(() => setBusy(false));
    }, 350);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [f, h, tp, unit, valid, query.critical, query.warning]);

  const switchUnit = (next) => {
    if (next === unit) return;
    const v = Number(temp);
    if (Number.isFinite(v)) setTemp(String(Math.round((next === "F" ? v * 1.8 + 32 : (v - 32) / 1.8) * 10) / 10));
    setUnit(next);
  };

  const cap = meta.meta.rul_cap;
  const est = result?.estimate;
  const status = result?.status;
  const color = STATUS_COLORS[status] ?? "#0E7C86";
  const capTxt = (v) => (v >= cap - 0.5 ? `≥ ${cap}` : fmt(v, 0));
  const metricRows = useMemo(() => {
    const rows = meta.metrics.filter((m) => MODEL_KEYS[m.model]).map((m) => ({ model: t(MODEL_KEYS[m.model]), rmse: m.test_rmse }));
    if (meta.gru_rmse != null) rows.push({ model: t("qm_gru"), rmse: meta.gru_rmse });
    return rows;
  }, [meta, t]);

  return (
    <div className="stack">
      <section className="card">
        <div className="grid cols-3">
          <div className="field">
            <label htmlFor="q-flights">{t("in_flights")}</label>
            <input id="q-flights" className="input" type="number" min="1" step="1" value={flights} onChange={(e) => setFlights(e.target.value)} inputMode="numeric" />
          </div>
          <div className="field">
            <label htmlFor="q-hours">{t("in_hours")}</label>
            <input id="q-hours" className="input" type="number" min="1" step="10" value={hours} onChange={(e) => setHours(e.target.value)} inputMode="decimal" />
          </div>
          <div className="field">
            <label htmlFor="q-temp">{t("in_temp")}</label>
            <div className="row" style={{ flexWrap: "nowrap" }}>
              <input id="q-temp" className="input" type="number" step="1" value={temp} onChange={(e) => setTemp(e.target.value)} inputMode="decimal" />
              <Segmented label={t("temp_unit")} value={unit} onChange={switchUnit} options={[{ value: "C", label: "°C" }, { value: "F", label: "°F" }]} />
            </div>
          </div>
        </div>
        <p className="small muted mt">{busy ? t("calculating") : t("calc_hint")}</p>
        {!valid && <div className="mt"><Notice kind="warn">{t("invalid_inputs")}</Notice></div>}
      </section>

      {error && <Notice kind="error">{error.code === "network" ? t("error_network") : error.message}</Notice>}

      {result && (
        <>
          {result.issues.length > 0 && (
            <Notice kind="warn">
              {result.issues.map((i) => (i.code === "flights_above_range" ? t("issue_flights", { v: i.max }) : t("issue_temp", { lo: fmt(i.min, 0), hi: fmt(i.max, 0) }))).join(" ")} {t("unreliable")}
            </Notice>
          )}
          <div className="grid cols-21">
            <div className="stack">
              <div className="grid cols-3">
                <StatCard label={t("rem_flights")} value={capTxt(est.remaining_flights.mid)} sub={`${t("likely_range")}: ${capTxt(est.remaining_flights.low)} – ${capTxt(est.remaining_flights.high)}`} color={color} />
                <StatCard label={t("rem_hours")} value={fmt(est.remaining_hours.mid, 0)} sub={`${t("likely_range")}: ${fmt(est.remaining_hours.low, 0)} – ${fmt(est.remaining_hours.high, 0)}`} color="#3E63DD" />
                <StatCard label={t("hpf")} value={fmt(est.hours_per_flight, 2)} sub={t("hours_unit")} color="#6E56CF" />
              </div>
              <div className="row">
                <StatusBadge status={status} />
                <span>
                  <b>{t("action")}:</b> {t(`act_${status}`)}
                </span>
              </div>
              {result.plan_before && (
                <Notice kind="info">{t("plan_before", { f: fmt(result.plan_before.flights, 0), h: fmt(result.plan_before.hours, 0) })}</Notice>
              )}
            </div>
            <section className="card">
              <Gauge
                value={est.remaining_flights.mid}
                max={cap}
                label={t("rem_flights")}
                valueText={capTxt(est.remaining_flights.mid)}
                segments={[
                  { from: 0, to: result.thresholds.critical, color: STATUS_COLORS.critical },
                  { from: result.thresholds.critical, to: result.thresholds.warning, color: STATUS_COLORS.warning },
                  { from: result.thresholds.warning, to: cap, color: STATUS_COLORS.ok },
                ]}
              />
            </section>
          </div>

          <h2 style={{ fontSize: "1.2rem" }}>{t("whatif")}</h2>
          <div className="grid cols-2">
            <ChartCard title={t("vs_temp")}>
              <BandChart curve={result.curves.temperature} current={{ x: result.inputs.temperature_c, y: est.remaining_flights.mid }} xLabel={t("temp_axis")} yLabel={t("rem_axis")} color={color} xDigits={0} />
            </ChartCard>
            <ChartCard title={t("vs_flights")}>
              <BandChart curve={result.curves.flights} current={{ x: result.inputs.flights, y: est.remaining_flights.mid }} xLabel={t("flights_axis")} yLabel={t("rem_axis")} color={color} />
            </ChartCard>
          </div>

          <ChartCard title={t("map_title")}>
            <TrainingMap meta={meta} current={{ x: result.inputs.flights, y: result.inputs.temperature_c }} color={color} />
          </ChartCard>
        </>
      )}

      <section className="card">
        <h3 className="card-title">{t("quick_acc_title")}</h3>
        <div className="card-body">
          <DataTable
            columns={[
              { key: "model", label: t("col_model"), sortable: false },
              { key: "rmse", label: t("rmse"), align: "num", render: (r) => fmt(r.rmse, 2) },
            ]}
            rows={metricRows}
            rowKey={(r) => r.model}
            maxHeight={260}
          />
          <p className="chart-note">{t("quick_acc_note")}</p>
          <p className="chart-note">{t("quick_limits")}</p>
        </div>
      </section>
    </div>
  );
}

export default function QuickEstimator() {
  const { t } = useSettings();
  const meta = useApi((o) => api.predictMeta(o), []);
  return (
    <>
      <PageHeader title={t("quick_title")} subtitle={t("quick_sub")} />
      <Async state={meta}>{(m) => <Estimator meta={m} />}</Async>
    </>
  );
}
