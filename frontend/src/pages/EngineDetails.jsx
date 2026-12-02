import { useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import PageHeader from "../components/PageHeader.jsx";
import Async from "../components/Async.jsx";
import LoadingSpinner from "../components/LoadingSpinner.jsx";
import StatCard from "../components/StatCard.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import ChartCard from "../components/ChartCard.jsx";
import ChartTooltip from "../components/ChartTooltip.jsx";
import Gauge from "../components/Gauge.jsx";
import Notice from "../components/Notice.jsx";
import { PALETTE, STATUS_COLORS } from "../utils/status.js";
import { fmt, signed } from "../utils/format.js";

function SensorChart({ detail }) {
  const { t } = useSettings();
  const [chosen, setChosen] = useState(() => detail.features.slice(0, 4));
  const [withFleet, setWithFleet] = useState(false);

  const data = useMemo(
    () =>
      detail.steps.map((step, i) => {
        const row = { step };
        chosen.forEach((f) => {
          const j = detail.features.indexOf(f);
          row[f] = detail.window[i][j];
          row[`${f}__avg`] = detail.fleet_mean[i][j];
        });
        return row;
      }),
    [detail, chosen],
  );

  const toggle = (f) => setChosen((c) => (c.includes(f) ? c.filter((x) => x !== f) : [...c, f]));

  return (
    <ChartCard title={t("last_cycles", { n: detail.steps.length })}>
      <div className="chips" style={{ marginBottom: 12 }} role="group" aria-label={t("sensors")}>
        {detail.features.map((f) => (
          <button key={f} className={`chip${chosen.includes(f) ? " active" : ""}`} onClick={() => toggle(f)} aria-pressed={chosen.includes(f)}>
            {f}
          </button>
        ))}
      </div>
      <label className="row small" style={{ marginBottom: 8, cursor: "pointer" }}>
        <input type="checkbox" checked={withFleet} onChange={(e) => setWithFleet(e.target.checked)} /> {t("compare_fleet")}
      </label>
      {chosen.length === 0 ? (
        <Notice kind="info">{t("pick_sensor")}</Notice>
      ) : (
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="step" type="number" domain={["dataMin", "dataMax"]} label={{ value: t("cycle_axis"), position: "insideBottom", offset: -8 }} />
            <YAxis label={{ value: t("value_axis"), angle: -90, position: "insideLeft" }} />
            <Tooltip content={<ChartTooltip digits={3} nameMap={Object.fromEntries(detail.features.map((f) => [`${f}__avg`, `${f} (${t("fleet_avg")})`]))} />} />
            {chosen.map((f, i) => (
              <Line key={f} type="monotone" dataKey={f} stroke={PALETTE[i % PALETTE.length]} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            ))}
            {withFleet &&
              chosen.map((f, i) => (
                <Line key={`${f}__avg`} type="monotone" dataKey={`${f}__avg`} stroke={PALETTE[i % PALETTE.length]} strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
              ))}
          </LineChart>
        </ResponsiveContainer>
      )}
    </ChartCard>
  );
}

function DetailView({ detail }) {
  const { t } = useSettings();
  const e = detail.engine;
  const { critical, warning } = detail.thresholds;
  const cap = detail.rul_cap;
  return (
    <div className="grid cols-12">
      <section className="card stack">
        <Gauge
          value={e.predicted_rul}
          max={cap}
          label={t("gauge_title")}
          segments={[
            { from: 0, to: critical, color: STATUS_COLORS.critical },
            { from: critical, to: warning, color: STATUS_COLORS.warning },
            { from: warning, to: cap, color: STATUS_COLORS.ok },
          ]}
        />
        <div className="row" style={{ justifyContent: "center" }}>
          <StatusBadge status={e.status} />
        </div>
        <p>
          <b>{t("action")}:</b> {t(`act_${e.status}`)}
        </p>
        <div className="grid cols-2">
          <StatCard label={t("actual_rul")} value={fmt(e.actual_rul, 0)} color="#3E63DD" />
          <StatCard label={t("error")} value={signed(e.error)} sub={t("cycles")} color="#6E56CF" />
        </div>
        <p className="small muted">{t("test_label_note")}</p>
      </section>
      <SensorChart key={e.engine} detail={detail} />
    </div>
  );
}

export default function EngineDetails() {
  const { t, query } = useSettings();
  const { id } = useParams();
  const navigate = useNavigate();
  const fleet = useApi((o) => api.fleet(query, o), [query.model, query.critical, query.warning]);

  const worst = fleet.data ? [...fleet.data.engines].sort((a, b) => a.predicted_rul - b.predicted_rul)[0]?.engine : undefined;
  const engineId = id ? Number(id) : worst;

  const detail = useApi(
    (o) => (engineId ? api.engine(engineId, query, o) : Promise.resolve(null)),
    [engineId, query.model, query.critical, query.warning],
  );

  return (
    <>
      <PageHeader title={t("engine_title")} subtitle={t("engine_sub")} />
      <Async state={fleet}>
        {(f) => (
          <div className="stack">
            <div className="field" style={{ maxWidth: 460 }}>
              <label htmlFor="engine-select">{t("select_engine")}</label>
              <select id="engine-select" className="input" value={engineId ?? ""} onChange={(ev) => navigate(`/engine/${ev.target.value}`)}>
                {f.engines.map((e) => (
                  <option key={e.engine} value={e.engine}>
                    {t("engine_n", { n: e.engine })} · {fmt(e.predicted_rul, 0)} {t("cycles")} · {t(e.status)}
                  </option>
                ))}
              </select>
            </div>
            {detail.error ? (
              <Async state={detail}>{() => null}</Async>
            ) : !detail.data ? (
              <LoadingSpinner />
            ) : (
              <DetailView detail={detail.data} />
            )}
          </div>
        )}
      </Async>
    </>
  );
}
