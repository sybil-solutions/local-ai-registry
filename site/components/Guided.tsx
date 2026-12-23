"use client";
import { useState, useRef } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { detect } from "@/lib/detect";
import type { HardwareDirectoryRow as Row } from "@/lib/configurations";
import { Art, Support, cleanName, normalize } from "./RegistryUI";
import { Search, useView } from "./RegistryControls";
import Icon, { Arrow } from "./Icon";
import Ripple from "./Ripple";

const families = [
  ["nvidia", "NVIDIA", "GeForce RTX, GTX and DGX Spark", 1],
  ["apple", "Apple silicon", "Macs with an M-series chip", 2],
  ["amd", "AMD", "Radeon, Ryzen AI and Instinct", 8],
  ["intel", "Intel", "Arc graphics", 7],
  ["cpu", "CPU only", "Run without a graphics card", 10],
] as const;
export function matches(x: Row, q: string) {
  const key = normalize([x.vendor, x.name, x.memory + "GB", x.id].join(" "));
  return q
    .replace(/\b(?:geforce|graphics|gpu)\b/gi, "")
    .trim()
    .split(/\s+/)
    .every((t) => key.includes(normalize(t)));
}
export function Missing({ q }: { q: string }) {
  return (
    <div className="missingCard">
      <b>Can’t find your device?</b>
      <p>Request support on GitHub with your device name and memory size.</p>
      <Support card={q} />
    </div>
  );
}
export default function Guided({ rows }: { rows: Row[] }) {
  const [state, set] = useView("guide", { vendor: "", q: "" });
  const { vendor, q } = state;
  const router = useRouter();
  const [scan, setScan] = useState<Row[] | null>(null);
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLHeadingElement>(null);
  const results = useRef<HTMLDivElement>(null);
  const group = families.find((x) => x[0] === vendor);
  const all = rows
    .filter((x) => matches(x, q))
    .sort(
      (a, b) =>
        Number(!!b.models) - Number(!!a.models) ||
        a.name.localeCompare(b.name, "en", { numeric: true }) ||
        a.memory - b.memory,
    );
  const hits = vendor ? all.filter((x) => x.vendor === vendor) : scan?.length && !q ? scan : all;
  const visible = hits.length ? hits : all;
  function choose(vendor: string, found: Row[] | null = null) {
    setScan(found);
    set({ vendor, q: "" });
    requestAnimationFrame(() => {
      picker.current?.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    });
  }
  async function check() {
    setBusy(true);
    try {
      choose("", await detect(rows));
    } catch {
      choose("", []);
    } finally {
      setBusy(false);
    }
  }
  return (
    <main id="wizard" className={group || scan ? "choosing" : ""}>
      <Ripple />
      <div className="guideIntro">
        <h1>
          Which AI models
          <br />
          <em>can I run?</em>
        </h1>
        <p>See how fast each model runs on your hardware and how to set it up.</p>
        <button className="accent" onClick={check} disabled={busy}>
          <Icon name="scan" />
          {busy ? "Checking…" : "Detect my GPU"}
        </button>
        <small>Your GPU details stay in this tab.</small>
      </div>
      <div className="guidePicker">
        {group || scan ? (
          <>
            <button className="backlink" onClick={() => choose("")}>
              <Icon name="left" /> All hardware
            </button>
            <h2 ref={picker} tabIndex={-1}>
              {group
                ? vendor === "apple"
                  ? "Choose your Apple chip"
                  : "Choose your " + group[1] + " device"
                : scan?.length
                  ? "Confirm your GPU"
                  : "Choose your GPU"}
            </h2>
            <p>
              {group
                ? vendor === "apple"
                  ? "Match the chip and memory in About This Mac."
                  : "Choose the version with your amount of graphics memory."
                : scan?.length
                  ? "Check the model and memory. Your browser can’t confirm the memory size."
                  : "We couldn’t identify your GPU in this browser. Search for your device below."}
            </p>
            <Search
              value={q}
              placeholder={group ? "Search " + group[1] + " devices" : "Search all hardware"}
              change={(q) => {
                set({ vendor, q });
                results.current?.scrollTo(0, 0);
              }}
              enter={() => {
                if (visible.length === 1) router.push("/gpu/" + visible[0].id + "/");
              }}
            />
            <div ref={results} className="stepresults">
              {!hits.length && all.length > 0 && <p className="otherBrand">Matches from other brands</p>}
              {visible.map((x) => (
                <Link className="tinyrow" prefetch={false} key={x.id} href={"/gpu/" + x.id + "/"}>
                  <span className="tinyname">
                    {cleanName(x.name)} <small>{x.memory ? x.memory + " GB" : "System RAM"}</small>
                  </span>
                  {!x.models && <span className="supportHint">Add support</span>}
                  <Arrow />
                </Link>
              ))}
              {!visible.length && <Missing q={q} />}
            </div>
            <div className="otherway">
              <Link className="textlink" href="/hardware/all/">
                Browse all hardware <Icon name="right" />
              </Link>
              {!!visible.length && (
                <span id="unlisted">
                  Device missing? <Support card={q} />
                </span>
              )}
            </div>
          </>
        ) : (
          <>
            <h2 ref={picker} tabIndex={-1}>
              Choose manually
            </h2>
            <div className="manualBrands">
              {families.map(([v, title, hint, index]) => {
                const content = (
                  <>
                    <Art index={index} />
                    <span>
                      <b>{title}</b>
                      <small>{hint}</small>
                    </span>
                    <Arrow />
                  </>
                );
                return v === "cpu" ? (
                  <Link prefetch={false} className="brandChoice" key={v} href="/gpu/x86-64-avx2-cpu/">
                    {content}
                  </Link>
                ) : (
                  <button className="brandChoice" key={v} onClick={() => choose(v)}>
                    {content}
                  </button>
                );
              })}
            </div>
          </>
        )}
      </div>
    </main>
  );
}
