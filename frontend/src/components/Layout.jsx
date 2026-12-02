import { Suspense, useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import LoadingSpinner from "./LoadingSpinner.jsx";
import Sidebar from "./Sidebar.jsx";
import Topbar from "./Topbar.jsx";

export default function Layout() {
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();
  const health = useApi((o) => api.health(o), []);
  const apiUp = health.loading && !health.data && !health.error ? null : Boolean(health.data);

  useEffect(() => {
    setOpen(false);
    window.scrollTo?.(0, 0);
  }, [pathname]);

  return (
    <div className="app">
      <Sidebar open={open} apiUp={apiUp} />
      <div className={`scrim${open ? " show" : ""}`} onClick={() => setOpen(false)} />
      <div className="main">
        <Topbar onMenu={() => setOpen(true)} />
        <main className="content">
          <Suspense fallback={<LoadingSpinner />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
    </div>
  );
}
