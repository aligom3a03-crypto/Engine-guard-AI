// Single place that talks to the FastAPI backend. No component builds URLs by hand.
// VITE_API_URL is empty in production (same-origin /api) and optional elsewhere.
const BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, { status, code } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

function toQuery(params) {
  if (!params) return "";
  const entries = Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "");
  return entries.length ? `?${new URLSearchParams(entries).toString()}` : "";
}

async function request(path, { method = "GET", body, params, signal } = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}${toQuery(params)}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new ApiError("Network error", { code: "network" });
  }
  if (!res.ok) {
    let detail = res.statusText;
    let code;
    try {
      const json = await res.json();
      detail = typeof json.detail === "string" ? json.detail : JSON.stringify(json.detail);
      code = json.code;
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(detail, { status: res.status, code });
  }
  return res.json();
}

export const api = {
  health: (opts) => request("/api/health", opts),
  models: (opts) => request("/api/models", opts),
  fleet: (params, opts) => request("/api/fleet", { params, ...opts }),
  engine: (id, params, opts) => request(`/api/engine/${id}`, { params, ...opts }),
  predictMeta: (opts) => request("/api/predict/meta", opts),
  predict: (body, opts) => request("/api/predict", { method: "POST", body, ...opts }),
  federated: (opts) => request("/api/federated/results", opts),
  security: (opts) => request("/api/security/results", opts),
  privacy: (opts) => request("/api/privacy/results", opts),
};
