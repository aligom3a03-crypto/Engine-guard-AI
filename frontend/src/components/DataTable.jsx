import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";

/**
 * columns: [{ key, label, align?: "num", sortable?: bool, sortValue?: row => value, render?: row => node }]
 */
export default function DataTable({ columns, rows, rowKey, initialSort, maxHeight = 420, empty }) {
  const [sort, setSort] = useState(initialSort ?? null);

  const sorted = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.key === sort.key);
    if (!col) return rows;
    const val = (r) => (col.sortValue ? col.sortValue(r) : r[col.key]);
    return [...rows].sort((a, b) => {
      const x = val(a);
      const y = val(b);
      if (x === y) return 0;
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x > y ? 1 : -1) * (sort.dir === "desc" ? -1 : 1);
    });
  }, [rows, columns, sort]);

  const toggle = (col) => {
    if (col.sortable === false) return;
    setSort((s) => (s?.key === col.key ? { key: col.key, dir: s.dir === "asc" ? "desc" : "asc" } : { key: col.key, dir: "asc" }));
  };

  return (
    <div className="table-wrap" style={{ maxHeight }}>
      <table className="table">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} className={`${c.align === "num" ? "num" : ""} ${c.sortable === false ? "" : "sortable"}`}
                onClick={() => toggle(c)} aria-sort={sort?.key === c.key ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
                {c.label}
                {sort?.key === c.key && (sort.dir === "asc" ? <ArrowUp size={12} /> : <ArrowDown size={12} />)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.length === 0 && (
            <tr>
              <td colSpan={columns.length} className="muted" style={{ textAlign: "center", padding: 24 }}>
                {empty}
              </td>
            </tr>
          )}
          {sorted.map((r, i) => (
            <tr key={rowKey ? rowKey(r) : i}>
              {columns.map((c) => (
                <td key={c.key} className={c.align === "num" ? "num" : ""}>
                  {c.render ? c.render(r) : r[c.key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
