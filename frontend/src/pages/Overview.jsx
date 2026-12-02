import { Link } from "react-router-dom";
import { ArrowRight, Gauge, Plane, ShieldAlert, TriangleAlert, CircleCheck } from "lucide-react";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import Hero from "../components/Hero.jsx";
import Async from "../components/Async.jsx";
import StatCard from "../components/StatCard.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import Notice from "../components/Notice.jsx";
import { STATUS_COLORS } from "../utils/status.js";
import { fmt, fmtInt } from "../utils/format.js";

const STEPS = [1, 2, 3, 4];

export default function Overview() {
  const { t, query } = useSettings();
  const fleet = useApi((o) => api.fleet(query, o), [query.model, query.critical, query.warning]);
  const fed = useApi((o) => api.federated(o), []);

  const results = fed.data
    ? [
        fed.data.local && { key: "local_only", value: fed.data.local.mean_test_rmse, color: "#E5484D" },
        fed.data.fedavg && { key: "federated", value: fed.data.fedavg.test_rmse, color: "#0E7C86" },
        fed.data.centralized && { key: "centralized", value: fed.data.centralized.test_rmse, color: "#3E63DD" },
      ].filter(Boolean)
    : [];

  return (
    <div className="stack">
      <Hero
        title="EngineGuard AI"
        subtitle={t("tagline")}
        chips={[t("chip_fl"), t("chip_pdm"), t("chip_priv"), t("chip_sec"), t("chip_data")]}
      />

      <Async state={fleet}>
        {(f) => (
          <div className="grid cols-5">
            <StatCard icon={Plane} label={t("engines")} value={fmtInt(f.summary.engines)} color="#3E63DD" />
            <StatCard icon={ShieldAlert} label={t("critical")} value={fmtInt(f.summary.critical)} color={STATUS_COLORS.critical} />
            <StatCard icon={TriangleAlert} label={t("warning")} value={fmtInt(f.summary.warning)} color={STATUS_COLORS.warning} />
            <StatCard icon={CircleCheck} label={t("ok")} value={fmtInt(f.summary.ok)} color={STATUS_COLORS.ok} />
            <StatCard icon={Gauge} label={t("kpi_mean_rul")} value={fmt(f.summary.mean_predicted_rul, 0)} sub={t("cycles")} />
          </div>
        )}
      </Async>

      <section>
        <h2 style={{ fontSize: "1.2rem", marginBottom: 12 }}>{t("how_title")}</h2>
        <div className="flow">
          {STEPS.map((n, i) => (
            <div key={n} style={{ display: "contents" }}>
              <div className="flow-step">
                <div className="flow-n">{n}</div>
                <div className="flow-title">{t(`step${n}_t`)}</div>
                <div className="flow-desc">{t(`step${n}_d`)}</div>
              </div>
              {i < STEPS.length - 1 && <ArrowRight className="flow-arrow" size={22} />}
            </div>
          ))}
        </div>
      </section>

      <div className="grid cols-2">
        <section className="card">
          <h3 className="card-title">{t("key_results")}</h3>
          <div className="card-body">
            {fed.error ? (
              <Notice kind="info">{t("not_run_yet")}</Notice>
            ) : results.length === 0 && fed.data ? (
              <Notice kind="info">{t("not_run_yet")}</Notice>
            ) : (
              <>
                <div className="grid" style={{ gridTemplateColumns: `repeat(${Math.max(results.length, 1)}, minmax(0,1fr))` }}>
                  {results.map((r) => (
                    <StatCard key={r.key} label={t(r.key)} value={fmt(r.value, 2)} color={r.color} />
                  ))}
                </div>
                <p className="chart-note">{t("key_results_caption")}</p>
              </>
            )}
          </div>
        </section>

        <section className="card">
          <h3 className="card-title">{t("alerts_title")}</h3>
          <div className="card-body">
            <Async state={fleet}>
              {(f) => {
                const top = f.engines.filter((e) => e.status !== "ok").sort((a, b) => a.predicted_rul - b.predicted_rul).slice(0, 5);
                if (top.length === 0) return <Notice kind="success">{t("no_alerts")}</Notice>;
                return top.map((e) => (
                  <Link key={e.engine} to={`/engine/${e.engine}`} className="alert-row" style={{ color: "inherit", textDecoration: "none" }}>
                    <span>
                      <b>{t("engine_n", { n: e.engine })}</b> · {fmt(e.predicted_rul, 0)} {t("cycles")}
                    </span>
                    <StatusBadge status={e.status} />
                  </Link>
                ));
              }}
            </Async>
          </div>
        </section>
      </div>
      <p className="footer">EngineGuard AI</p>
    </div>
  );
}
