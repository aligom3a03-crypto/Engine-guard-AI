import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import App from "../App.jsx";
import { SettingsProvider } from "../context/SettingsContext.jsx";
import { fixtures, installFetchMock } from "./mockApi.js";

let errorSpy;

function renderAt(path, lang = "en") {
  localStorage.setItem("engineguard.settings", JSON.stringify({ lang }));
  return render(
    <MemoryRouter initialEntries={[path]}>
      <SettingsProvider>
        <App />
      </SettingsProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  localStorage.clear();
  errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
  installFetchMock();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

// route -> [English heading, Arabic heading, text that only appears once the API data has rendered]
const PAGES = [
  ["/", "EngineGuard AI", "EngineGuard AI", "Key results", "أهم النتائج"],
  ["/fleet", "Fleet Monitor", "مراقبة الأسطول", "Predicted RUL per engine (sorted)", "RUL المتوقع لكل محرك (مرتب)"],
  ["/engine", "Engine Details", "تفاصيل المحرك", "Predicted remaining useful life", "العمر المتبقي المتوقع"],
  ["/quick", "Quick Maintenance Estimator", "مقدّر الصيانة السريع", "Remaining flights", "الرحلات المتبقية"],
  ["/lab", "Federated Learning Lab", "مختبر التعلم الاتحادي", "Local only (mean)", "محلي فقط (المتوسط)"],
  ["/security", "Security: attacks and defenses", "الأمان: الهجمات والدفاعات", "At 30% malicious clients", "عند 30% عملاء خبيثين"],
  ["/privacy", "Privacy & Efficiency", "الخصوصية والكفاءة", "Differential privacy", "الخصوصية التفاضلية"],
  ["/about", "About EngineGuard AI", "عن EngineGuard AI", "The problem", "المشكلة"],
];

describe("every page renders real API data without errors", () => {
  for (const lang of ["en", "ar"]) {
    for (const [path, headEn, headAr, dataEn, dataAr] of PAGES) {
      it(`${path} (${lang})`, async () => {
        renderAt(path, lang);
        const heading = lang === "en" ? headEn : headAr;
        expect((await screen.findAllByRole("heading", { name: heading }))[0]).toBeInTheDocument();
        expect((await screen.findAllByText(lang === "en" ? dataEn : dataAr))[0]).toBeInTheDocument();
        expect(document.documentElement.dir).toBe(lang === "ar" ? "rtl" : "ltr");
        expect(errorSpy).not.toHaveBeenCalled();
      });
    }
  }
});

describe("interactions", () => {
  it("switching language flips direction and translates the navigation", async () => {
    renderAt("/");
    await screen.findAllByText("Key results");
    fireEvent.click(screen.getByRole("button", { name: /Language/ }));
    expect(await screen.findByRole("link", { name: /نظرة عامة/ })).toBeInTheDocument();
    expect(document.documentElement.dir).toBe("rtl");
    expect(JSON.parse(localStorage.getItem("engineguard.settings")).lang).toBe("ar");
  });

  it("changing the alert thresholds re-queries the fleet with the new values", async () => {
    const { mock } = installFetchMock();
    renderAt("/fleet");
    await screen.findAllByText("Predicted RUL per engine (sorted)");
    fireEvent.click(screen.getByRole("button", { name: "Alert thresholds" }));
    fireEvent.change(screen.getByLabelText("Critical if RUL ≤ (cycles)"), { target: { value: "45" } });
    await waitFor(() => expect(mock.mock.calls.some(([url]) => String(url).includes("critical=45"))).toBe(true));
    // warning is always kept above critical
    await waitFor(() => expect(screen.getByLabelText("Warning if RUL ≤ (cycles)").value).toBe("60"));
    fireEvent.change(screen.getByLabelText("Critical if RUL ≤ (cycles)"), { target: { value: "80" } });
    await waitFor(() => expect(screen.getByLabelText("Warning if RUL ≤ (cycles)").value).toBe("81"));
  });

  it("status filter and search narrow the engine table", async () => {
    renderAt("/fleet");
    await screen.findAllByText("Engines");
    const total = fixtures.fleet.engines.length;
    const critical = fixtures.fleet.summary.critical;
    await waitFor(() => expect(screen.getAllByRole("row")).toHaveLength(total + 1));
    // every status shows its recommended action in the table (regression: this column once rendered empty)
    expect(screen.getAllByText("Schedule maintenance immediately").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Routine monitoring").length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button", { name: "Critical", pressed: true }));
    await waitFor(() => expect(screen.getAllByRole("row")).toHaveLength(total - critical + 1));
    fireEvent.change(screen.getByLabelText("Search engine number…"), { target: { value: "7" } });
    const expected = fixtures.fleet.engines.filter((e) => e.status !== "critical" && String(e.engine).includes("7")).length;
    await waitFor(() => expect(screen.getAllByRole("row")).toHaveLength(expected + 1));
  });

  it("the CSV report button exports the visible rows", async () => {
    const createUrl = vi.fn(() => "blob:test");
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: createUrl, revokeObjectURL: vi.fn() }));
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    renderAt("/fleet");
    await screen.findAllByText("Engines");
    fireEvent.click(screen.getByRole("button", { name: /Download maintenance report/ }));
    expect(createUrl).toHaveBeenCalledTimes(1);
  });

  it("selecting another engine loads its details", async () => {
    const { mock } = installFetchMock();
    renderAt("/engine");
    const select = await screen.findByLabelText("Select engine");
    fireEvent.change(select, { target: { value: "3" } });
    await waitFor(() => expect(mock.mock.calls.some(([url]) => String(url).startsWith("/api/engine/3"))).toBe(true));
  });

  it("quick estimator sends the typed inputs (debounced) and converts units", async () => {
    const { mock } = installFetchMock();
    renderAt("/quick");
    const flights = await screen.findByLabelText("Flights since last overhaul");
    fireEvent.change(flights, { target: { value: "150" } });
    await waitFor(
      () => {
        const post = mock.mock.calls.find(([url, init]) => String(url) === "/api/predict" && init?.method === "POST" && JSON.parse(init.body).flights === 150);
        expect(post).toBeTruthy();
        expect(JSON.parse(post[1].body)).toMatchObject({ unit: "C", critical: 30, warning: 60 });
      },
      { timeout: 3000 },
    );
    const temp = screen.getByLabelText("Turbine outlet temperature (T50)");
    fireEvent.change(temp, { target: { value: "510" } });
    fireEvent.click(screen.getByRole("radio", { name: "°F" }));
    expect(temp.value).toBe("950");
    await waitFor(() => expect(mock.mock.calls.some(([, init]) => init?.body && JSON.parse(init.body).unit === "F")).toBe(true), { timeout: 3000 });
  });

  it("quick estimator rejects invalid input without calling the API", async () => {
    const { mock } = installFetchMock();
    renderAt("/quick");
    const flights = await screen.findByLabelText("Flights since last overhaul");
    mock.mockClear();
    fireEvent.change(flights, { target: { value: "12.5" } });
    expect(await screen.findByText(/Enter a whole number of flights/)).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 600));
    expect(mock.mock.calls.some(([url]) => String(url) === "/api/predict")).toBe(false);
  });

  it("security page switches attack and metric", async () => {
    renderAt("/security");
    await screen.findAllByText(/RMSE by defense and attack strength — Label poisoning/);
    fireEvent.click(screen.getByRole("radio", { name: "Sign flipping" }));
    expect(await screen.findAllByText(/RMSE by defense and attack strength — Sign flipping/)).not.toHaveLength(0);
    fireEvent.click(screen.getByRole("radio", { name: "Score" }));
    expect(await screen.findAllByText(/Score by defense|RMSE by defense and attack strength — Sign flipping/)).not.toHaveLength(0);
    // the heat-map now shows Score values (whole numbers such as 640 instead of 17.6)
    const cells = [...document.querySelectorAll(".heat td")].map((td) => td.textContent);
    expect(cells.length).toBeGreaterThan(0);
    expect(cells.every((c) => /^[\d,]+$/.test(c))).toBe(true);
  });
});

describe("error and empty states", () => {
  it("shows a clear message with Retry when the API is unreachable, and recovers", async () => {
    const { state } = installFetchMock({ fail: true });
    renderAt("/fleet");
    expect(await screen.findByText(/Cannot reach the API/)).toBeInTheDocument();
    state.fail = false;
    fireEvent.click(screen.getByRole("button", { name: /Retry/ }));
    expect((await screen.findAllByText("Predicted RUL per engine (sorted)"))[0]).toBeInTheDocument();
  });

  it("explains missing server data (HTTP 503)", async () => {
    installFetchMock({ status: 503, body: { detail: "No predictions found", code: "data_not_available" } });
    renderAt("/fleet");
    expect(await screen.findByText(/Required data is missing on the server: No predictions found/)).toBeInTheDocument();
  });

  it("security page shows an empty state when no attack results exist", async () => {
    const { mock } = installFetchMock();
    mock.mockImplementation(async (url) => {
      const path = new URL(url, "http://localhost").pathname;
      const body = path === "/api/security/results" ? { available: false, rows: [], attacks: [], defenses: [] } : fixtures.health;
      return { ok: true, status: 200, statusText: "OK", json: async () => body };
    });
    renderAt("/security");
    expect(await screen.findByText("Nothing to show yet")).toBeInTheDocument();
  });

  it("unknown routes show the 404 page", async () => {
    renderAt("/does-not-exist");
    expect(await screen.findByText("This page does not exist.")).toBeInTheDocument();
    expect(within(document.body).getByRole("link", { name: "Back to overview" })).toBeInTheDocument();
  });
});
