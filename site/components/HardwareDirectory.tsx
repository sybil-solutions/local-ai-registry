"use client";
import Link from "next/link";
import type { HardwareDirectoryRow } from "@/lib/configurations";
import { Search, useView } from "./RegistryControls";
import { Back, cleanName, DeviceArt, Support } from "./RegistryUI";
import { matches, Missing } from "./Guided";
import { Arrow } from "./Icon";
export default function HardwareDirectory({ rows }: { rows: HardwareDirectoryRow[] }) {
  const [view, set] = useView("hardware", { q: "", order: "models", vendor: "", only: false });
  const { q, order, vendor, only } = view;
  const found = rows
    .filter((r) => (!vendor || r.vendor === vendor) && (!only || r.models) && matches(r, q))
    .sort((a, b) => {
      const key = order as "memory" | "models" | "bandwidth" | "decode" | "configurations";
      return (
        (order === "name" ? 0 : (b[key] ?? 0) - (a[key] ?? 0)) ||
        a.name.localeCompare(b.name, "en", { numeric: true }) ||
        a.memory - b.memory
      );
    });
  return (
    <main className="library">
      <Back href="/hardware/">Find my hardware</Back>
      <div className="libraryTop">
        <h1>
          All hardware <span role="status">{found.length}</span>
        </h1>
        <Search value={q} change={(q) => set({ ...view, q })} placeholder="Search devices or memory" />
      </div>
      <div className="filters">
        <select aria-label="Brand" value={vendor} onChange={(e) => set({ ...view, vendor: e.target.value })}>
          <option value="">All brands</option>
          {Object.entries({ nvidia: "NVIDIA", amd: "AMD", intel: "Intel", apple: "Apple", cpu: "CPU" }).map(
            ([v, n]) => (
              <option key={v} value={v}>
                {n}
              </option>
            ),
          )}
        </select>
        <select aria-label="Sort devices" value={order} onChange={(e) => set({ ...view, order: e.target.value })}>
          {Object.entries({
            models: "Most models",
            name: "Name A–Z",
            memory: "Memory",
            bandwidth: "Bandwidth",
            configurations: "Most setups",
            decode: "Top speed",
          }).map(([v, n]) => (
            <option key={v} value={v}>
              {n}
            </option>
          ))}
        </select>
        <label>
          <input type="checkbox" checked={only} onChange={() => set({ ...view, only: !only })} /> With recipes
        </label>
      </div>
      {found.map((r) => (
        <div className="deviceLine" key={r.id} data-hardware={r.id}>
          <Link prefetch={false} href={"/gpu/" + r.id + "/"}>
            <DeviceArt name={r.name} vendor={r.vendor} />
            <span className="modelIdentity">
              <b>{cleanName(r.name)}</b>
              <small>
                {r.memory ? r.memory + " GB" : "System RAM"}
                {r.bandwidth ? " · " + r.bandwidth + " GB/s" : ""}
              </small>
            </span>
            <span className="modelUse">
              {r.models
                ? r.configurations +
                  (r.configurations === 1 ? " setup · " : " setups · ") +
                  (r.decode ?? "—") +
                  " tok/s peak"
                : "No recipes yet"}
            </span>
            {!!r.models && (
              <>
                <span className="deviceCount">
                  {r.models} {r.models === 1 ? "model" : "models"}
                </span>
                <Arrow />
              </>
            )}
          </Link>
          {!r.models && <Support card={cleanName(r.name) + " " + r.memory + " GB"} />}
        </div>
      ))}
      {!found.length && <Missing q={q} />}
      <Link className="learn" href="/docs/#speed">
        How to compare peak speeds →
      </Link>
    </main>
  );
}
