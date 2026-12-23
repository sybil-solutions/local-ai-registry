import type { CSSProperties, ReactNode } from "react";
import Link from "next/link";
import Icon from "./Icon";
import { labs } from "@/lib/labs";

export function LabMark({ lab }: { lab: string }) {
  const entry = labs[lab];
  if (!entry)
    return (
      <span className="labMark">
        <Icon name="layers" />
      </span>
    );
  return (
    <span
      aria-hidden
      className={"labMark mark-" + lab}
      style={{ "--mark": `url(/photos/labs/${lab}.${entry[1]})` } as CSSProperties}
    />
  );
}
export function Art({ index }: { index: number }) {
  return (
    <span
      aria-hidden
      className="mini"
      style={{ backgroundPosition: `${((index % 4) * 100) / 3}% ${Math.floor(index / 4) * 50}%` }}
    />
  );
}
export function DeviceArt({ name, vendor }: { name: string; vendor: string }) {
  if (/laptop/i.test(name)) return <Art index={3} />;
  if (vendor === "apple") return <Art index={2} />;
  if (/Spark/.test(name)) return <Art index={0} />;
  if (/Instinct|H[12]00|A100|B200|V100|170HX|^L4/.test(name)) return <Art index={9} />;
  if (/Ryzen|CPU/.test(name)) return <Art index={10} />;
  if (vendor === "intel") return <Art index={7} />;
  if (vendor === "amd") return <Art index={8} />;
  if (/PRO 6000|RTX 50(80|90)|PRO 5000/.test(name)) return <Art index={4} />;
  if (/RTX [45]0/.test(name)) return <Art index={5} />;
  if (/RTX (A|PRO)|Ada/.test(name)) return <Art index={7} />;
  return <Art index={1} />;
}
export function Back({ href, children }: { href: string; children: ReactNode }) {
  return (
    <Link className="backlink" href={href}>
      <Icon name="left" />
      {children}
    </Link>
  );
}
export function Speed({ value }: { value: number | null }) {
  return (
    <span className="modelSpeed">
      {value == null ? (
        "—"
      ) : (
        <>
          {value.toLocaleString("en-US")}
          <span className="unit">tok/s</span>
        </>
      )}
    </span>
  );
}
export const repo = "https://github.com/sybil-solutions/local-ai-registry";
export function Support({ card = "", primary = false }: { card?: string; primary?: boolean }) {
  const params = new URLSearchParams({ template: "card.yml" });
  if (card) {
    params.set("card", card);
    params.set("title", "Add support for " + card);
  }
  return (
    <a
      className={"supportLink" + (primary ? " accent" : "")}
      href={repo + "/issues/new?" + params}
      target="_blank"
      rel="noopener noreferrer"
    >
      {primary && <Icon name="github" />}Add support ↗
    </a>
  );
}
export function NoRecipes({ name }: { name: string }) {
  return (
    <div className="supportPanel">
      <h2>No recipes yet</h2>
      <p>
        Request a recipe in the Local AI Registry. Confirm your device name and memory on GitHub, then submit the issue.
      </p>
      <Support primary card={name} />
      <details className="contribute">
        <summary>
          How to test and contribute a recipe <Icon name="down" />
        </summary>
        <p>
          Check the box on the GitHub form to volunteer. If you have the{" "}
          <a href="https://github.com/sybil-solutions/local-ai-recipe-kit#how-to-contribute-a-result">recipe kit ↗</a>,
          you can run <code>python3 tools/probe.py</code> and paste the output into the form. Review it for private
          information first.
        </p>
        <a href={repo + "#adding-or-updating-a-recipe"}>Read the registry’s contribution guide ↗</a>
      </details>
    </div>
  );
}
export const cleanName = (s: string) => s.replace(/\s+\d+\s*gb\b/i, "");
export const normalize = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "");
