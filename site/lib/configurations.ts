import { command as sdkCommand } from "../../sdk/js/index.js";
import { card, cards, models, recipes, short, setupOf, format, engineKind, status, fmtDate, ctxLabel, place, type Recipe } from "./registry";

/** A documented host requirement, split for display: "Host RAM" / "≥ 59.1 GB free". */
export type HostNeed = { label: string; value: string };
/** One recipe of a model on a setup. `tags` say what the catalog found it to be: "Default", "Fastest", "Longest context". */
export type ConfigurationVariant = {
  key: string; label: string; href: string; engine: string; format: string;
  context: number; decode: number | null; prefill: number | null;
  status: string; statusTone: string; statusDetail: string; testedAt: string; command: string;
  requirements: string; machines: number; host: string; needs: HostNeed[]; tags: string[];
};
/** A model on a hardware setup. Its variants are best first: the first is the default (lab/catalog.py decides).
 *  `rank` is the model's place among the models of that setup, 1 for the recommended one. */
export type ConfigurationRow = {
  id: string; hardwareId: string; hardware: string; cardName: string; modelId: string; model: string; family: string;
  memory: number; cards: number; machines: number; rank: number; variants: ConfigurationVariant[];
};

/** A single shell invocation containing the SDK's exact, pinned launch steps. */
function oneCommand(r: Recipe): string {
  const script = sdkCommand(r) as string;
  let delimiter = "LOCAL_AI_RECIPE";
  while (script.split("\n").includes(delimiter)) delimiter += "_";
  return `bash -e <<'${delimiter}'\n${script}\n${delimiter}`;
}

/** A hardware setup: the card, how many in a machine, and how many machines. What a recipe needs of the host beside
 *  the card (RAM, disk, CPUs) belongs to the recipe, so one model on one setup is one card whatever its recipes need. */
const hardwareConfigId = (r: Recipe) => `${r.card}/${r.launch.cards ?? 1}/${r.launch.machines ?? 1}`;

function hostNeeds(r: Recipe): HostNeed[] {
  const needs = r.launch.needs;
  if (!needs) return [];
  const storage = needs.fast_storage === "nvme" ? "NVMe" : needs.fast_storage ?? "";
  return [
    needs.host_ram_gb != null ? { label: "Host RAM", value: `≥ ${needs.host_ram_gb} GB free` } : null,
    needs.disk_gb != null ? { label: "Disk", value: `≥ ${needs.disk_gb} GB${storage ? ` ${storage}` : ""}` } : null,
    needs.cpus != null ? { label: "CPUs", value: `≥ ${needs.cpus} logical` } : null,
  ].filter((n): n is HostNeed => n != null);
}

function hostRequirements(r: Recipe): string {
  const needs = r.launch.needs;
  if (!needs) return "";
  return [
    needs.host_ram_gb != null ? `≥ ${needs.host_ram_gb} GB free host RAM` : "",
    needs.disk_gb != null ? `≥ ${needs.disk_gb} GB ${needs.fast_storage ?? ""} disk` : "",
    needs.cpus != null ? `≥ ${needs.cpus} logical CPUs` : "",
  ].filter(Boolean).join(" · ");
}

export function configurationRows(selected: Recipe[]): ConfigurationRow[] {
  const groups = new Map<string, ConfigurationRow>();
  const order = new Map<string, number>();
  for (const r of selected) {
    const c = card(r.card);
    if (!c) continue;
    const setup = setupOf(r);
    const id = `${r.model}/${hardwareConfigId(r)}`;
    let row = groups.get(id);
    const at = place(r);
    if (!row) {
      row = { id, hardwareId: r.card, hardware: setup.name, cardName: short(c.name), modelId: r.model,
        model: models[r.model]?.name ?? r.model, family: models[r.model]?.family ?? "", memory: setup.vram_gb,
        cards: setup.cards, machines: setup.machines, rank: at.model + 1, variants: [] };
      groups.set(id, row);
    }
    const proof = r.proof[0];
    const evidence = status(r);
    const engine = engineKind(r);
    const quant = format(r);
    // a model with one recipe here has nothing to be the default of, or faster than
    const tags = at.alone ? [] : [at.isDefault ? "Default" : "", at.isFastest ? "Fastest" : "", at.isLongest && !at.isDefault ? "Longest context" : ""].filter(Boolean);
    order.set(r.key, at.recipe);
    row.variants.push({ key: r.key, label: [engine, quant, `${ctxLabel(r.launch.ctx)} context`].filter(Boolean).join(" · "),
      href: `/gpu/${r.card}/${r.slug}/`, engine, format: quant, context: r.launch.ctx,
      decode: proof.tps ?? null, prefill: proof.prefill ?? null, status: evidence.label, statusTone: evidence.tone,
      statusDetail: evidence.detail, testedAt: fmtDate(proof.at), command: oneCommand(r),
      requirements: r.launch.setup ?? "", machines: setup.machines, host: hostRequirements(r), needs: hostNeeds(r), tags });
  }
  for (const row of groups.values()) {
    // best first, as the catalog ranked them: the first variant is the one the card opens on
    row.variants.sort((a, b) => order.get(a.key)! - order.get(b.key)! || a.key.localeCompare(b.key));
    // Short labels can collide (same engine, format and rounded context); fall back to the recipe slug there.
    const seen = new Map<string, number>();
    for (const v of row.variants) seen.set(v.label, (seen.get(v.label) ?? 0) + 1);
    for (const v of row.variants) if (seen.get(v.label)! > 1) v.label += ` · ${v.key.slice(v.key.lastIndexOf("/") + 1)}`;
  }
  return [...groups.values()].sort((a, b) => a.hardware.localeCompare(b.hardware) || a.model.localeCompare(b.model));
}

export type ModelDirectoryRow = {
  id: string; name: string; family: string; about: string; released: string;
  capabilities: string; hardware: number; configurations: number;
};
export function modelDirectoryRows(): ModelDirectoryRow[] {
  const used = new Map<string, { hardware: Set<string>; configurations: Set<string> }>();
  for (const r of recipes) {
    let counts = used.get(r.model);
    if (!counts) { counts = { hardware: new Set(), configurations: new Set() }; used.set(r.model, counts); }
    counts.hardware.add(r.card);
    counts.configurations.add(hardwareConfigId(r));
  }
  return [...used].map(([id, counts]) => {
    const m = models[id];
    return { id, name: m?.name ?? id, family: m?.family ?? "", about: m?.about ?? "",
      released: m?.released ?? "", capabilities: [m?.reasoning ? "Reasoning" : "", m?.vision ? "Vision" : ""].filter(Boolean).join(" · ") || "Text",
      hardware: counts.hardware.size, configurations: counts.configurations.size };
  });
}

export type HardwareDirectoryRow = {
  id: string; name: string; vendor: string; memory: number; bandwidth: number | null;
  models: number; configurations: number; decode: number | null;
};
export function hardwareDirectoryRows(extra: { id: string; name: string; vendor: string; vram_gb: number; bandwidth_gb_s: number | null }[]): HardwareDirectoryRow[] {
  const byHardware = new Map<string, Recipe[]>();
  for (const r of recipes) {
    const rs = byHardware.get(r.card) ?? [];
    rs.push(r); byHardware.set(r.card, rs);
  }
  return [...cards, ...extra].map((c) => {
    const rs = byHardware.get(c.id) ?? [];
    const speeds = rs.map((r) => r.proof[0].tps).filter((n): n is number => n != null);
    return { id: c.id, name: short(c.name), vendor: c.vendor, memory: c.vram_gb,
      bandwidth: c.bandwidth_gb_s, models: new Set(rs.map((r) => r.model)).size,
      configurations: new Set(rs.map(hardwareConfigId)).size,
      decode: speeds.length ? Math.max(...speeds) : null };
  });
}
