import ErrorMessage from "./ErrorMessage.jsx";
import LoadingSpinner from "./LoadingSpinner.jsx";

/** Renders loading / error / data states for a useApi() result. Keeps old data visible while reloading. */
export default function Async({ state, children }) {
  if (state.error) return <ErrorMessage error={state.error} onRetry={state.reload} />;
  if (!state.data) return <LoadingSpinner />;
  return <div style={{ opacity: state.loading ? 0.6 : 1, transition: "opacity .15s" }}>{children(state.data)}</div>;
}
