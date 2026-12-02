import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Download, Search } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import StatCard from "../components/StatCard.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import ChartCard from "../components/ChartCard.jsx";
import ChartTooltip from "../components/ChartTooltip.jsx";
import DataTable from "../components/DataTable.jsx";
import { STATUS_COLORS, STATUS_ORDER } from "../utils/status.js";
import { downloadCsv } from "../utils/csv.js";
import { fmt, fmtInt, signed } from "../utils/format.js";

function FleetView({ fleet }) {
  const { t } = useSettings();
  const [filter, setFilter] = useState(STATUS_ORDER);
  const [search, setSearch] = useState("");
  const { summary, engines } = fleet;

  const donut = STATUS_ORDER.map((s) => ({ name: t(s), status: s, value: summary[s] })).filter((d) => d.value > 0);
  const sorted = useMemo(() => [...engines].sort((a, b) => a.predicted_rul - b.predicted_rul), [engines]);
  const rows = useMemo(
    () => engines.filter((e) => filter.includes(e.status) && (search.trim() === "" || String(e.engine).includes(search.trim()))),
    [engines, filter, search],
  );

  const toggle = (s) => setFilter((f) => (f.includes(s) ? f.filter((x) => x !== s) : [...f, s]));
  const exportCsv = () =>
    downloadCsv(
      "engineguard_maintenance_report.csv",
      rows.map((e) => ({
        [t("engine")]: e.engine,
        [t("predicted_rul")]: e.predicted_rul,
        [t("status")]: t(e.status),
        [t("action")]: t(`act_${e.status}`),
        [t("actual_rul")]: e.actual_rul,
        [t("error")]: e.error,
      })),
    );

  const columns = [
    { key: "engine", label: t("engine"), render: (e) => <Link to={`/engine/${e.engine}`} style={{ color: "var(--teal-600)", fontWeight: 600 }}>{t("engine_n", { n: e.engine })}</Link> },
    {
      key: "predicted_rul",
      label: t("predicted_rul"),
      render: (e) => (
        <div className="bar-cell">
          <span style={{ width: 34, textAlign: "end" }}>{fmt(e.predicted_rul, 0)}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.min(100, (e.predicted_rul / fleet.rul_cap) * 100)}%`, background: STATUS_COLORS[e.status] }} />
          </div>
        </div>
      ),
    },
    { key: "status", label: t("status"), sortValue: (e) => STATUS_ORDER.indexOf(e.status), render: (e) => <StatusBadge status={e.status} /> },
    { key: "action", label: t("action"), sortable: false, render: (e) => t(`act_${e.status}`) },
    { key: "actual_rul", label: t("actual_rul"), align: "num", render: (e) => fmt(e.actual_rul, 0) },
    { key: "error", label: t("error"), align: "num", render: (e) => signed(e.error) },
  ];

  const scatter = STATUS_ORDER.map((s) => ({ status: s, data: engines.filter((e) => e.status === s).map((e) => ({ x: e.actual_rul, y: e.predicted_rul, engine: e.engine })) }));

  return (
    <div className="stack">
      <div className="grid cols-5">
        <StatCard label={t("engines")} value={fmtInt(summary.engines)} color="#3E63DD" />
        <StatCard label={t("critical")} value={fmtInt(summary.critical)} color={STATUS_COLORS.critical} />
        <StatCard label={t("warning")} value={fmtInt(summary.warning)} color={STATUS_COLORS.warning} />
        <StatCard label={t("ok")} value={fmtInt(summary.ok)} color={STATUS_COLORS.ok} />
        <StatCard label={t("rmse")} value={fmt(summary.rmse, 2)} sub={t("lower_better")} color="#6E56CF" />
      </div>

      <ChartCard title={t("rul_by_engine")}>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={sorted} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="engine" tick={false} axisLine={false} />
            <YAxis domain={[0, fleet.rul_cap]} />
            <Tooltip content={<ChartTooltip digits={0} labelFormatter={(v) => t("engine_n", { n: v })} nameMap={{ predicted_rul: t("predicted_rul") }} />} />
            <Bar dataKey="predicted_rul" radius={[3, 3, 0, 0]} isAnimationActive={false}>
              {sorted.map((e) => (
                <Cell key={e.engine} fill={STATUS_COLORS[e.status]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <div className="grid cols-2">
        <ChartCard title={t("status_dist")}>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie data={donut} dataKey="value" nameKey="name" innerRadius={66} outerRadius={104} paddingAngle={2} label={({ value }) => value}>
                {donut.map((d) => (
                  <Cell key={d.status} fill={STATUS_COLORS[d.status]} />
                ))}
              </Pie>
              <Tooltip content={<ChartTooltip digits={0} />} />
            </PieChart>
          </ResponsiveContainer>
          <div className="chips" style={{ justifyContent: "center" }}>
            {donut.map((d) => (
              <span key={d.status} className="small" style={{ color: STATUS_COLORS[d.status], fontWeight: 600 }}>
                ● {d.name}
              </span>
            ))}
          </div>
        </ChartCard>

        <ChartCard title={t("pred_vs_actual")}>
          <ResponsiveContainer width="100%" height={330}>
            <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="x" name={t("actual_rul")} domain={[0, fleet.rul_cap]} label={{ value: t("actual_rul"), position: "insideBottom", offset: -8 }} />
              <YAxis type="number" dataKey="y" name={t("predicted_rul")} domain={[0, fleet.rul_cap]} />
              <ZAxis range={[40, 40]} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: fleet.rul_cap, y: fleet.rul_cap }]} stroke="#8a97a8" strokeDasharray="5 5" />
              <Tooltip content={<ChartTooltip digits={0} />} />
              {scatter.map((s) => (
                <Scatter key={s.status} name={t(s.status)} data={s.data} fill={STATUS_COLORS[s.status]} isAnimationActive={false} />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>

      <section className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h3 className="card-title">{t("engines_table")}</h3>
          <button className="btn" onClick={exportCsv} disabled={rows.length === 0}>
            <Download size={15} /> {t("download_report")}
          </button>
        </div>
        <div className="row mt">
          <div className="chips" role="group" aria-label={t("filter_status")}>
            {STATUS_ORDER.map((s) => (
              <button key={s} className={`chip${filter.includes(s) ? " active" : ""}`} onClick={() => toggle(s)} aria-pressed={filter.includes(s)}>
                {t(s)}
              </button>
            ))}
          </div>
          <div style={{ position: "relative", flex: 1, minWidth: 180, maxWidth: 360 }}>
            <Search size={15} style={{ position: "absolute", insetInlineStart: 10, top: 11, color: "var(--muted)" }} />
            <input className="input" style={{ paddingInlineStart: 32 }} placeholder={t("search_engine")} value={search}
              onChange={(e) => setSearch(e.target.value)} aria-label={t("search_engine")} inputMode="numeric" />
          </div>
        </div>
        <p className="small muted" style={{ margin: "10px 0" }}>{t("showing_n", { n: rows.length })}</p>
        <DataTable columns={columns} rows={rows} rowKey={(e) => e.engine} initialSort={{ key: "predicted_rul", dir: "asc" }} maxHeight={420} empty={t("empty_title")} />
      </section>
    </div>
  );
}

export default function Fleet() {
  const { t, query } = useSettings();
  const fleet = useApi((o) => api.fleet(query, o), [query.model, query.critical, query.warning]);
  return (
    <>
      <PageHeader title={t("fleet_title")} subtitle={t("fleet_sub")} />
      <Async state={fleet}>{(f) => <FleetView fleet={f} />}</Async>
    </>
  );
}
