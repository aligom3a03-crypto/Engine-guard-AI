import { Shield } from "lucide-react";

export default function Hero({ title, subtitle, chips = [] }) {
  return (
    <div className="hero">
      <h1>
        <Shield size={34} /> {title}
      </h1>
      <p>{subtitle}</p>
      <div className="chips">
        {chips.map((c) => (
          <span key={c} className="chip">
            {c}
          </span>
        ))}
      </div>
    </div>
  );
}
