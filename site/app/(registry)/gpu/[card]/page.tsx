import type { Metadata } from "next";
import { Back, DeviceArt, NoRecipes, cleanName } from "@/components/RegistryUI";
import Icon from "@/components/Icon";
import { notFound } from "next/navigation";
import HardwarePhoto from "@/components/HardwarePhoto";
import HardwareSpecs from "@/components/HardwareSpecs";
import ConfigurationCards from "@/components/ConfigurationCards";
import { listingRows } from "@/lib/configurations";
import { cards, card, recipes, VENDOR, short, specs, bare, memoryLabel } from "@/lib/registry";

type P = { params: Promise<{ card: string }> };
export const generateStaticParams = () => [...cards, ...bare].map((c) => ({ card: c.id }));

export async function generateMetadata({ params }: P): Promise<Metadata> {
  const id = (await params).card,
    c = card(id),
    h = specs(id);
  if (!c && !h) return {};
  const name = short((c ?? h)!.name);
  return {
    title: `${name} · ${c ? memoryLabel(c) : `${h!.vram_gb} GB`}`,
    description: c
      ? `Explore ${name} specifications, measured model speeds and launch commands.`
      : `View ${name} specifications and request a tested AI recipe for this hardware.`,
  };
}

export default async function Gpu({ params }: P) {
  const id = (await params).card,
    c = card(id),
    h = specs(id);
  if (!c && !h) notFound();
  const hardware = (c ?? h)!;
  const rs = recipes.filter((r) => r.card === id);
  const rows = listingRows(rs);
  const name = cleanName(short(hardware.name));
  return (
    <main className="guidedResults">
      <Back href="/hardware/">Change hardware</Back>
      <div className="chosenDevice">
        <DeviceArt name={name} vendor={hardware.vendor} />
        <div>
          <h1>{name}</h1>
          <p>
            {VENDOR[hardware.vendor]} · {memoryLabel(hardware)}
            {hardware.bandwidth_gb_s != null ? ` · ${hardware.bandwidth_gb_s} GB/s` : ""}
          </p>
        </div>
      </div>
      {h && (
        <details className="moreSpecs">
          <summary>
            Hardware specifications <Icon name="down" />
          </summary>
          <div className="devicehead">
            <HardwarePhoto id={id} />
            <HardwareSpecs h={h} />
          </div>
        </details>
      )}
      {rs.length ? (
        <ConfigurationCards rows={rows} showModel />
      ) : (
        <NoRecipes name={name + " " + memoryLabel(hardware)} />
      )}
    </main>
  );
}
