import { lazy } from "react";
import { Link, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout.jsx";
const Overview = lazy(() => import("./pages/Overview.jsx"));
const Fleet = lazy(() => import("./pages/Fleet.jsx"));
const EngineDetails = lazy(() => import("./pages/EngineDetails.jsx"));
const QuickEstimator = lazy(() => import("./pages/QuickEstimator.jsx"));
const FederatedLearning = lazy(() => import("./pages/FederatedLearning.jsx"));
const Security = lazy(() => import("./pages/Security.jsx"));
const Privacy = lazy(() => import("./pages/Privacy.jsx"));
const About = lazy(() => import("./pages/About.jsx"));
import { useSettings } from "./context/SettingsContext.jsx";

function NotFound() {
  const { t } = useSettings();
  return (
    <div className="card center">
      <h1>404</h1>
      <p>{t("not_found")}</p>
      <Link className="btn primary" to="/">
        {t("back_home")}
      </Link>
    </div>
  );
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Overview />} />
        <Route path="fleet" element={<Fleet />} />
        <Route path="engine" element={<EngineDetails />} />
        <Route path="engine/:id" element={<EngineDetails />} />
        <Route path="quick" element={<QuickEstimator />} />
        <Route path="lab" element={<FederatedLearning />} />
        <Route path="security" element={<Security />} />
        <Route path="privacy" element={<Privacy />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
