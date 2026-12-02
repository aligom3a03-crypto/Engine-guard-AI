import { useState } from "react";
import { CartesianGrid, ErrorBar, Legend, LabelList, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import ChartCard from "../components/ChartCard.jsx";
import ChartTooltip from "../components/ChartTooltip.jsx";
import DataTable from "../components/DataTable.jsx";
import EmptyState from "../components/EmptyState.jsx";
import Tabs from "../components/Tabs.jsx";
import { PALETTE, STATUS_COLORS } from "../utils/status.js";
import { fmt } from "../utils/format.js";

function DifferentialPrivacy({ d }) {
  const { t } = useSettings();
  if (!d.available.dp || d.dp.length === 0) return <EmptyState />;
  const noisy = d.dp.filter((r) => r.kind === "dp" && r.epsilon > 0).sort((a, b) => a.epsilon - b.epsilon);
  const base = d.dp.find((r) => r.kind === "no_dp");
  const clip = d.dp.find((r) => r.kind === "clip_only");
  const ys = [...noisy.map((r) => r.test_rmse), base?.test_rmse, clip?.test_rmse].filter((v) => v !== undefined && v !== null);
  const yDomain = [Math.floor((Math.min(...ys) - 1) / 5) * 5, Math.ceil((Math.max(...ys) + 1) / 5) * 5];
  const setting = (r) => (r.kind === "no_dp" ? t("dp_no_dp") : r.kind === "clip_only" ? t("dp_clip") : r.setting);
  const eps = (r) => (r.epsilon_infinite ? "∞" : r.epsilon === null ? "–" : fmt(r.epsilon, 1));
  return (
    <div className="grid cols-32">
      <ChartCard title={t("tab_dp")} note={t("dp_caption")}>
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={noisy} margin={{ top: 20, right: 24, left: 0, bottom: 22 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="epsilon" scale="log" domain={["auto", "auto"]} tickFormatter={(v) => fmt(v, v < 10 ? 1 : 0)} label={{ value: t("epsilon"), position: "insideBottom", offset: -12 }} />
            <YAxis domain={yDomain} label={{ value: t("rmse"), angle: -90, position: "insideLeft" }} />
            <Tooltip content={<ChartTooltip digits={2} labelFormatter={(v) => `ε = ${fmt(v, 1)}`} nameMap={{ test_rmse: t("rmse") }} />} />
            {base && <ReferenceLine y={base.test_rmse} stroke={STATUS_COLORS.ok} strokeDasharray="6 4" label={{ value: t("dp_no_dp"), fill: STATUS_COLORS.ok, position: "insideBottomLeft" }} />}
            {clip && <ReferenceLine y={clip.test_rmse} stroke={STATUS_COLORS.warning} strokeDasharray="2 4" label={{ value: t("dp_clip"), fill: "#b87800", position: "insideTopLeft" }} />}
            <Line dataKey="test_rmse" stroke="#6E56CF" strokeWidth={3} dot={{ r: 5 }} isAnimationActive={false}>
              <LabelList dataKey="noise_multiplier" position="top" formatter={(v) => `σ=${v}`} fontSize={12} />
            </Line>
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>
      <section className="card">
        <DataTable
          columns={[
            { key: "setting", label: t("dp_setting"), render: setting, sortable: false },
            { key: "noise_multiplier", label: t("dp_noise"), align: "num", render: (r) => (r.noise_multiplier === null ? "–" : fmt(r.noise_multiplier, 1)) },
            { key: "epsilon", label: "ε", align: "num", render: eps },
            { key: "test_rmse", label: t("rmse"), align: "num", render: (r) => fmt(r.test_rmse, 2) },
          ]}
          rows={d.dp}
          rowKey={(r) => r.setting}
          maxHeight={340}
        />
      </section>
    </div>
  );
}

function Communication({ d }) {
  const { t } = useSettings();
  if (!d.available.compression || d.compression.length === 0) return <EmptyState />;
  return (
    <div className="grid cols-32">
      <ChartCard title={t("tab_comm")} note={t("comm_caption")}>
        <ResponsiveContainer width="100%" height={340}>
          <ScatterChart margin={{ top: 24, right: 24, left: 0, bottom: 22 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="upload_mb" scale="log" domain={["auto", "auto"]} tickFormatter={(v) => fmt(v, v < 10 ? 1 : 0)} label={{ value: t("upload_mb"), position: "insideBottom", offset: -12 }} />
            <YAxis type="number" dataKey="rmse" domain={["auto", "auto"]} label={{ value: t("rmse"), angle: -90, position: "insideLeft" }} />
            <ZAxis range={[160, 160]} />
            <Tooltip content={<ChartTooltip digits={2} />} />
            <Legend />
            {d.compression.map((m, i) => (
              <Scatter key={m.method} name={m.method} data={[m]} fill={PALETTE[i % PALETTE.length]} isAnimationActive={false}>
                <LabelList dataKey="compression_x" position="top" formatter={(v) => `${fmt(v, 1)}×`} fontSize={12} />
              </Scatter>
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </ChartCard>
      <section className="card">
        <DataTable
          columns={[
            { key: "method", label: t("method"), sortable: false },
            { key: "upload_mb", label: t("upload_mb"), align: "num", render: (r) => fmt(r.upload_mb, 1) },
            { key: "compression_x", label: t("compression_x"), align: "num", render: (r) => `${fmt(r.compression_x, 1)}×` },
            { key: "rmse", label: t("rmse"), align: "num", render: (r) => fmt(r.rmse, 2) },
          ]}
          rows={d.compression}
          rowKey={(r) => r.method}
          maxHeight={340}
        />
      </section>
    </div>
  );
}

function Scale({ d }) {
  const { t } = useSettings();
  if (!d.available.scaling || d.scaling.length === 0) return <EmptyState />;
  const data = d.scaling.map((r) => ({ ...r, std: r.rmse_std ?? 0 }));
  return (
    <ChartCard title={t("tab_scale")} note={t("scale_caption")}>
      <ResponsiveContainer width="100%" height={340}>
        <LineChart data={data} margin={{ top: 16, right: 24, left: 0, bottom: 22 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis type="number" dataKey="n_clients" ticks={data.map((r) => r.n_clients)} domain={["dataMin", "dataMax"]} label={{ value: t("n_clients"), position: "insideBottom", offset: -12 }} />
          <YAxis domain={["auto", "auto"]} label={{ value: t("rmse"), angle: -90, position: "insideLeft" }} />
          <Tooltip content={<ChartTooltip digits={2} nameMap={{ rmse_mean: t("rmse") }} />} />
          <Line dataKey="rmse_mean" stroke="#0E7C86" strokeWidth={3} dot={{ r: 5 }} isAnimationActive={false}>
            <ErrorBar dataKey="std" width={6} stroke="#0E7C86" />
          </Line>
        </LineChart>
      </ResponsiveContainer>
    </ChartCard>
  );
}

export default function Privacy() {
  const { t } = useSettings();
  const [tab, setTab] = useState("dp");
  const priv = useApi((o) => api.privacy(o), []);
  return (
    <>
      <PageHeader title={t("priv_title")} subtitle={t("priv_sub")} />
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "dp", label: t("tab_dp") }, { id: "comm", label: t("tab_comm") }, { id: "scale", label: t("tab_scale") }]} />
      <Async state={priv}>{(d) => (tab === "dp" ? <DifferentialPrivacy d={d} /> : tab === "comm" ? <Communication d={d} /> : <Scale d={d} />)}</Async>
    </>
  );
}
