import { vi } from "vitest";
import health from "./fixtures/health.json";
import models from "./fixtures/models.json";
import fleet from "./fixtures/fleet.json";
import engine from "./fixtures/engine.json";
import predictMeta from "./fixtures/predict_meta.json";
import predict from "./fixtures/predict.json";
import federated from "./fixtures/federated.json";
import security from "./fixtures/security.json";
import privacy from "./fixtures/privacy.json";

export const fixtures = { health, models, fleet, engine, predictMeta, predict, federated, security, privacy };

const ROUTES = {
  "/api/health": health,
  "/api/models": models,
  "/api/fleet": fleet,
  "/api/predict/meta": predictMeta,
  "/api/predict": predict,
  "/api/federated/results": federated,
  "/api/security/results": security,
  "/api/privacy/results": privacy,
};

/**
 * Replaces global fetch with a mock that serves the fixtures (real API responses computed from synthetic data).
 * options.fail: every request throws like a network failure. options.status/body: every request returns that error.
 */
export function installFetchMock(options = {}) {
  const state = { ...options };
  const mock = vi.fn(async (url) => {
    if (state.fail) throw new TypeError("Failed to fetch");
    if (state.status) {
      return { ok: false, status: state.status, statusText: "error", json: async () => state.body ?? {} };
    }
    const { pathname } = new URL(url, "http://localhost");
    const body = pathname.startsWith("/api/engine/") ? engine : ROUTES[pathname];
    if (!body) return { ok: false, status: 404, statusText: "Not Found", json: async () => ({ detail: "not found" }) };
    return { ok: true, status: 200, statusText: "OK", json: async () => body };
  });
  vi.stubGlobal("fetch", mock);
  return { mock, state };
}
