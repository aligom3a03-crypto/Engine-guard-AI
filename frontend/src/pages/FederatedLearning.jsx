import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import ChartCard from "../components/ChartCard.jsx";
import ChartTooltip from "../components/ChartTooltip.jsx";
import DataTable from "../components/DataTable.jsx";
import EmptyState from "../components/EmptyState.jsx";
import Notice from "../components/Notice.jsx";
import StatCard from "../components/StatCard.jsx";
import Tabs from "../components/Tabs.jsx";
import { PALETTE } from "../utils/status.js";
import { fmt, signed } from "../utils/format.js";

const COLORS = { local_only: "#E5484D", federated: "#0E7C86", centralized: "#3E63DD" };

function Compare({ d }) {
  const { t } = useSettings();
  const rows = [
    d.local && { key: "local_only", rmse: d.local.mean_test_rmse, score: d.local.mean_test_score },
    d.fedavg && { key: "federated", rmse: d.fedavg.test_rmse, score: d.fedavg.test_score },
    d.centralized && { key: "centralized", rmse: d.centralized.test_rmse, score: d.centralized.test_score },
  ].filter(Boolean);
  if (rows.length === 0) return <EmptyState />;

  const bars = (field, title, digits) => (
    <ChartCard title={title}>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={rows.map((r) => ({ name: t(r.key), value: r[field], key: r.key }))} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" />
          <YAxis />
          <Tooltip content={<ChartTooltip digits={digits} />} />
          <Bar dataKey="value" name={title} radius={[6, 6, 0, 0]} label={{ position: "top", formatter: (v) => fmt(v, digits), fontSize: 12 }} isAnimationActive={false}>
            {rows.map((r) => (
              <Cell key={r.key} fill={COLORS[r.key]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  );

  const history = d.fedavg?.history;
  const curve = history ? history.round.map((r, i) => ({ round: r, rmse: history.test_rmse[i] })) : [];
  const clients = d.local?.clients ?? [];
  const fedRmse = d.fedavg?.test_rmse;

  return (
    <div className="stack">
      <div className="grid cols-3">
        {rows.map((r) => (
          <StatCard key={r.key} label={t(r.key)} value={fmt(r.rmse, 2)} sub={t("lower_better")} color={COLORS[r.key]} />
        ))}
      </div>
      <div className="grid cols-2">
        {bars("rmse", t("rmse"), 2)}
        {bars("score", t("score"), 0)}
      </div>

      {curve.length > 0 && (
        <ChartCard title={t("convergence")}>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={curve} margin={{ top: 8, right: 16, left: 0, bottom: 18 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="round" domain={["dataMin", "dataMax"]} ticks={curve.map((c) => c.round).filter((r, i) => i === 0 || r % 5 === 0)} label={{ value: t("round"), position: "insideBottom", offset: -10 }} />
              <YAxis domain={["auto", "auto"]} label={{ value: t("rmse"), angle: -90, position: "insideLeft" }} />
              <Tooltip content={<ChartTooltip digits={2} labelFormatter={(v) => `${t("round")} ${v}`} nameMap={{ rmse: t("federated") }} />} />
              <Line dataKey="rmse" stroke={COLORS.federated} strokeWidth={3} dot={false} isAnimationActive={false} />
              {d.centralized && <ReferenceLine y={d.centralized.test_rmse} stroke={COLORS.centralized} strokeDasharray="6 4" label={{ value: t("centralized"), fill: COLORS.centralized, position: "insideTopRight" }} />}
              {d.local && <ReferenceLine y={d.local.mean_test_rmse} stroke={COLORS.local_only} strokeDasharray="6 4" label={{ value: t("local_only"), fill: COLORS.local_only, position: "insideTopRight" }} />}
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>
      )}

      {clients.length > 0 && fedRmse !== undefined && (
        <div className="grid cols-2">
          <ChartCard title={t("per_client")}>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={clients.map((c) => ({ client: String(c.client), local: c.test_rmse, fed: fedRmse }))} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="client" />
                <YAxis />
                <Tooltip content={<ChartTooltip digits={2} nameMap={{ local: t("local_rmse"), fed: t("fed_rmse") }} />} />
                <Legend formatter={(v) => (v === "local" ? t("local_rmse") : t("fed_rmse"))} />
                <Bar dataKey="local" fill={COLORS.local_only} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="fed" fill={COLORS.federated} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </ChartCard>
          <section className="card">
            <DataTable
              columns={[
                { key: "client", label: t("client") },
                { key: "engines", label: t("client_engines"), align: "num" },
                { key: "test_rmse", label: t("local_rmse"), align: "num", render: (c) => fmt(c.test_rmse, 2) },
                { key: "fed", label: t("fed_rmse"), align: "num", sortable: false, render: () => fmt(fedRmse, 2) },
                { key: "gain", label: t("improvement"), align: "num", sortValue: (c) => c.test_rmse - fedRmse, render: (c) => signed(c.test_rmse - fedRmse, 2) },
              ]}
              rows={clients}
              rowKey={(c) => c.client}
              maxHeight={300}
            />
            <p className="chart-note">{t("lab_note_clients")}</p>
          </section>
        </div>
      )}
    </div>
  );
}

function Prox({ d }) {
  const { t } = useSettings();
  if (!d.fedprox?.length) return <EmptyState />;
  const labels = [...new Set(d.fedprox.map((p) => p.label))];
  const alphas = [...new Set(d.fedprox.map((p) => p.alpha))].sort((a, b) => a - b);
  const data = alphas.map((a) => ({ alpha: String(a), ...Object.fromEntries(d.fedprox.filter((p) => p.alpha === a).map((p) => [p.label, p.rmse])) }));
  return (
    <div className="stack">
      <ChartCard title={t("tab_prox")} subtitle={t("alpha_lbl")} note={t("prox_note")}>
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={data} margin={{ top: 18, right: 8, left: 0, bottom: 18 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="alpha" label={{ value: "alpha", position: "insideBottom", offset: -10 }} />
            <YAxis label={{ value: t("rmse"), angle: -90, position: "insideLeft" }} />
            <Tooltip content={<ChartTooltip digits={2} />} />
            <Legend />
            {labels.map((l, i) => (
              <Bar key={l} dataKey={l} fill={PALETTE[i % PALETTE.length]} radius={[4, 4, 0, 0]} isAnimationActive={false} label={{ position: "top", formatter: (v) => fmt(v, 1), fontSize: 11 }} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
  );
}

export default function FederatedLearning() {
  const { t } = useSettings();
  const [tab, setTab] = useState("cmp");
  const fed = useApi((o) => api.federated(o), []);
  return (
    <>
      <PageHeader title={t("lab_title")} subtitle={t("lab_sub")} />
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "cmp", label: t("tab_cmp") }, { id: "prox", label: t("tab_prox") }]} />
      <Async state={fed}>{(d) => (tab === "cmp" ? <Compare d={d} /> : <Prox d={d} />)}</Async>
      <Notice kind="info">{t("single_seed_note")}</Notice>
    </>
  );
}
