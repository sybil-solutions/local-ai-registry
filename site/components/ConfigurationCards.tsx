"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { listingRows } from "@/lib/configurations";
import { identity } from "@/lib/labs";
import { Search, useView } from "./RegistryControls";
import { LabMark, DeviceArt, Speed, normalize, cleanName } from "./RegistryUI";
import Icon, { Arrow } from "./Icon";
type Rows = ReturnType<typeof listingRows>;
type Entry = { r: Rows[number]; v: Rows[number]["variants"][number] };
const count = (r: Rows[number]) => r.cards * r.machines;

export default function ConfigurationCards({ rows, showModel = false }: { rows: Rows; showModel?: boolean }) {
  const path = usePathname();
  const [view, set] = useView("choices" + path, { q: "", order: "decode", single: false });
  const { q, order, single } = view;
  const words = q.trim().split(/\s+/).map(normalize);
  const groups = new Map<string, Entry[]>();
  for (const r of rows) {
    if (single && count(r) > 1) continue;
    const key = showModel ? r.modelId : r.hardwareId;
    for (const v of r.variants) {
      const text = normalize(
        [
          r.hardware,
          r.hardwareId,
          r.model,
          r.modelId,
          r.family,
          r.memory + "GB",
          r.host,
          v.label,
          v.key,
          v.context,
          v.status,
          v.requirements,
        ].join(" "),
      );
      if (!words.every((w) => text.includes(w))) continue;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push({ r, v });
    }
  }
  const title = (r: Rows[number]) => (showModel ? r.model : cleanName(r.cardName));
  function compare(a: Entry, b: Entry) {
    if (order === "name") return title(a.r).localeCompare(title(b.r), "en", { numeric: true });
    if (order === "memory") return a.r.memory - b.r.memory;
    const k = order as "context" | "decode" | "prefill";
    return (b.v[k] ?? 0) - (a.v[k] ?? 0);
  }
  const sorted = [...groups]
    .map(([key, items]) => ({ key, items: items.sort(compare) }))
    .sort((a, b) => compare(a.items[0], b.items[0]));
  const unit = showModel ? "model" : "device";
  return (
    <div id="configurations">
      <div className="sectiontitle">
        <h2>{showModel ? "Models you can run" : "Compatible hardware"}</h2>
        <span role="status">
          {groups.size} {unit}
          {groups.size !== 1 ? "s" : ""}
        </span>
      </div>
      <div className="filters">
        <Search
          value={q}
          placeholder={showModel ? "Search models or setups" : "Search devices or setups"}
          change={(q) => set({ ...view, q })}
        />
        {rows.some((r) => count(r) > 1) && (
          <label>
            <input type="checkbox" checked={single} onChange={() => set({ ...view, single: !single })} /> Single device
          </label>
        )}
        <select aria-label="Sort setups" value={order} onChange={(e) => set({ ...view, order: e.target.value })}>
          <option value="decode">Fastest output</option>
          <option value="name">Name A–Z</option>
          <option value="context">Largest context</option>
          <option value="prefill">Fastest input</option>
          <option value="memory">Least memory</option>
        </select>
      </div>
      <div className="choices">
        {sorted.map(({ key, items }) => {
          const { r, v } = items[0];
          const counts = [...new Set(items.map(({ r }) => count(r)))].sort((a, b) => a - b);
          const size = counts.length === 1 && counts[0] === 1 ? "Single device" : counts.join(" / ") + " devices";
          const metric = (entry: Entry) =>
            order === "context" ? (
              <span className="modelSpeed">
                {entry.v.context.toLocaleString("en-US")}
                <small className="unit">tokens</small>
              </span>
            ) : order === "memory" ? (
              <span className="modelSpeed">{entry.r.memory} GB</span>
            ) : (
              <Speed value={order === "prefill" ? entry.v.prefill : entry.v.decode} />
            );
          const intro = (
            <>
              {showModel ? (
                <LabMark lab={identity(r.modelId, r.family).lab} />
              ) : (
                <DeviceArt name={r.cardName} vendor={r.vendor} />
              )}
              <span className="modelName">
                <b>{title(r)}</b>
                <small>
                  {!showModel && r.deviceMemory > 0 ? r.deviceMemory + " GB · " : ""}
                  {size} · {items.length > 1 ? items.length + " setups" : v.label}
                </small>
                {items.length === 1 && r.host && <small>{r.host}</small>}
              </span>
              {metric(items[0])}
            </>
          );
          function recipe(entry: Entry, only = false) {
            const { r, v } = entry;
            const first = v.key === r.variants[0].key;
            return (
              <a
                key={v.key}
                href={v.href}
                className={"modelMain choice" + (only ? "" : " variant")}
                data-recipe={first ? v.key : undefined}
                data-variant-count={first ? r.variants.length : undefined}
              >
                {only ? (
                  intro
                ) : (
                  <>
                    <span className="modelName">
                      {v.label}
                      <small>
                        {r.hardware} · {v.status}
                      </small>
                      {r.host && <small>{r.host}</small>}
                    </span>
                    {metric(entry)}
                  </>
                )}
                <Arrow />
              </a>
            );
          }
          return items.length === 1 ? (
            recipe(items[0], true)
          ) : (
            <details className="variants" key={key}>
              <summary className="modelMain">
                {intro}
                <Icon name="down" />
              </summary>
              {items.map((entry) => recipe(entry))}
            </details>
          );
        })}
        {!groups.size && <p className="missingCard">No matches. Try another name or include more devices.</p>}
      </div>
      <Link className="learn" href="/docs/#speed">
        How to compare these results →
      </Link>
    </div>
  );
}
