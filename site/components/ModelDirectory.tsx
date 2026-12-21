"use client";
import { useRef } from "react";

import { Search, useView } from "./RegistryControls";
import { LabMark, normalize } from "./RegistryUI";
import Icon, { Arrow } from "./Icon";
import { identity, labs } from "@/lib/labs";
import type { ModelDirectoryRow } from "@/lib/configurations";
const orders: Record<string, string> = { hardware: "Most devices", released: "Newest", name: "Name A–Z" };
const initial = { q: "", order: "hardware", lab: "", type: "" };
const groupName = (k: string) => (k === "community" ? "Community" : k ? labs[k]?.[0] || k : "All labs");
const groupMark = (k: string) =>
  k === "community" ? <Icon name="people" /> : k ? <LabMark lab={k} /> : <Icon name="layers" />;
export default function ModelDirectory({ rows }: { rows: ModelDirectoryRow[] }) {
  const [view, set] = useView("models", initial);
  const { q, lab, order, type } = view;

  const dialog = useRef<HTMLDialogElement>(null);
  const models = rows.map((m) => ({ ...m, ...identity(m.id, m.family) }));
  const groups = [...new Set(models.map((m) => m.group))].sort((a, b) =>
    groupName(a).localeCompare(groupName(b), "en"),
  );
  const words = q.trim().split(/\s+/).map(normalize);
  const found = models.filter(
    (m) =>
      (!lab || lab === m.group) &&
      (type === "Text" ? !m.capabilities.includes("Vision") : m.capabilities.includes(type)) &&
      words.every((w) =>
        normalize(
          [m.name, m.id, m.family, m.publisher, m.use, m.capabilities, m.lab, m.group, m.about].join(" "),
        ).includes(w),
      ),
  );
  found.sort((a, b) =>
    order === "name"
      ? a.name.localeCompare(b.name, "en", { numeric: true })
      : order === "released"
        ? b.released.localeCompare(a.released)
        : b.hardware - a.hardware,
  );
  return (
    <main className="library">
      <div className="libraryTop">
        <h1>
          Models <span role="status">{found.length}</span>
        </h1>
        <div className="libraryActions">
          <div className="lookupModel">
            <Search
              placeholder="Search models or labs"
              value={q}
              change={(q) => set({ ...view, q })}
              enter={() => {
                if (found.length === 1) window.location.assign("/models/" + found[0].id + "/");
              }}
            />
          </div>
          <button
            id="labFilter"
            aria-haspopup="dialog"
            aria-controls="labDialog"
            className={lab ? "hasLab" : ""}
            onClick={() => dialog.current?.showModal()}
          >
            {groupMark(lab)}
            <span>{groupName(lab)}</span>
            <Icon name="down" />
          </button>
        </div>
      </div>
      <div className="libraryControls">
        <div id="types" role="group" aria-label="Capability">
          {["", "Reasoning", "Vision", "Text"].map((t) => (
            <button key={t} aria-pressed={t === type} onClick={() => set({ ...view, type: t })}>
              {t === "Text" ? "Text only" : t || "All"}
            </button>
          ))}
        </div>
        <label className="modelOrder">
          <Icon name="sort" />
          <span id="sortName">{orders[order]}</span>
          <Icon name="down" />
          <select aria-label="Sort models" value={order} onChange={(e) => set({ ...view, order: e.target.value })}>
            {Object.entries(orders).map(([v, n]) => (
              <option key={v} value={v}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div id="modelrows">
        {found.map((m) => (
          <a className="modelRow" key={m.id} href={"/models/" + m.id + "/"}>
            <LabMark lab={m.lab} />
            <span className="modelIdentity">
              <b>{m.name}</b>
              <small>{m.publisher}</small>
            </span>
            <span className="modelUse">{m.use || m.capabilities}</span>
            <span className="deviceCount">
              {m.hardware} {m.hardware === 1 ? "device" : "devices"}
            </span>
            <Arrow />
          </a>
        ))}
        {!found.length && (
          <div className="noModels">
            <b>No matching models</b>
            <button onClick={() => set(initial)}>Clear search and filters</button>
          </div>
        )}
      </div>
      <dialog
        id="labDialog"
        aria-labelledby="labTitle"
        ref={dialog}
        onClick={(e) => {
          if (e.target === dialog.current) dialog.current?.close();
        }}
      >
        <div className="labTop">
          <h2 id="labTitle">Model labs</h2>
          <button className="icon" aria-label="Close labs" onClick={() => dialog.current?.close()}>
            <Icon name="x" />
          </button>
        </div>
        <div className="labGrid">
          {["", ...groups].map((k) => (
            <button
              key={k}
              aria-pressed={k === lab}
              onClick={() => {
                set({ ...view, lab: k });
                dialog.current?.close();
              }}
            >
              {groupMark(k)}
              <span>{groupName(k)}</span>
              <small>{models.filter((m) => !k || m.group === k).length}</small>
            </button>
          ))}
        </div>
      </dialog>
    </main>
  );
}
