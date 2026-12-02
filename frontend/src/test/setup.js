import "@testing-library/jest-dom/vitest";

// Recharts' ResponsiveContainer needs ResizeObserver and a measurable box, which jsdom lacks.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ||= ResizeObserverStub;
