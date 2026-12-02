import { Fragment } from "react";
import Hero from "../components/Hero.jsx";
import { useSettings } from "../context/SettingsContext.jsx";
import { TEAM } from "../config/team.js";

/** Tiny renderer for the "- **bold** text" bullet lists used in the translations. */
function BulletList({ text }) {
  const items = text.split("\n").filter((l) => l.trim().startsWith("- ")).map((l) => l.trim().slice(2));
  return (
    <ul className="about-list">
      {items.map((item) => (
        <li key={item}>
          {item.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
            part.startsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : <Fragment key={i}>{part}</Fragment>,
          )}
        </li>
      ))}
    </ul>
  );
}

export default function About() {
  const { t, lang } = useSettings();
  return (
    <div className="stack">
      <Hero title={t("about_title")} subtitle={t("tagline")} chips={[t("chip_fl"), t("chip_pdm"), t("chip_priv"), t("chip_sec"), t("chip_data")]} />
      <div className="grid cols-2">
        <div className="stack">
          <section className="card">
            <h3 className="card-title">{t("about_problem_t")}</h3>
            <p className="card-body">{t("about_problem")}</p>
          </section>
          <section className="card">
            <h3 className="card-title">{t("about_solution_t")}</h3>
            <p className="card-body">{t("about_solution")}</p>
          </section>
          <section className="card">
            <h3 className="card-title">{t("about_method_t")}</h3>
            <BulletList text={t("about_method")} />
          </section>
        </div>
        <div className="stack">
          <section className="card">
            <h3 className="card-title">{t("about_limits_t")}</h3>
            <BulletList text={t("about_limits")} />
          </section>
          <section className="card">
            <h3 className="card-title">{t("about_data_t")}</h3>
            <BulletList text={t("about_refs")} />
          </section>
          <section className="card">
            <h3 className="card-title">{t("about_stack_t")}</h3>
            <p className="card-body">React · Vite · Recharts · FastAPI · NumPy · PyTorch · Opacus · scikit-learn</p>
          </section>
          <section className="card">
            <h3 className="card-title">{t("about_team_t")}</h3>
            <div className="card-body stack" style={{ gap: 6 }}>
              <p>
                <b>{t("graduation_project")}</b> — {TEAM.university[lang]} · {TEAM.department[lang]} · {TEAM.year}
              </p>
              <p>
                <b>{t("supervisor")}:</b> {TEAM.supervisor[lang]}
              </p>
              <p>{TEAM.members.join(" · ")}</p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
