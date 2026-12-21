import type { Metadata } from "next";
import { identity } from "@/lib/labs";
import { notFound } from "next/navigation";
import { Back, LabMark } from "@/components/RegistryUI";
import ModelCard from "@/components/ModelCard";
import ConfigurationCards from "@/components/ConfigurationCards";
import { listingRows, modelDirectoryRows } from "@/lib/configurations";
import { models, recipes, fmtDate } from "@/lib/registry";
import Icon from "@/components/Icon";

type P = { params: Promise<{ model: string }> };
export const generateStaticParams = () => modelDirectoryRows().map((m) => ({ model: m.id }));

export async function generateMetadata({ params }: P): Promise<Metadata> {
  const m = models[(await params).model];
  return m
    ? {
        title: m.name,
        description: `${m.name}: Hugging Face model card, recorded hardware configurations, decode and prefill speeds, and exact launch commands.`,
      }
    : {};
}

export default async function Model({ params }: P) {
  const id = (await params).model;
  const m = models[id];
  const rs = recipes.filter((r) => r.model === id);
  if (!m || !rs.length) notFound();
  const rows = listingRows(rs);
  const { lab, publisher } = identity(id, m.family);
  return (
    <main className="guidedResults modelPage">
      <Back href="/models/">All models</Back>
      <div className="modelBanner">
        <LabMark lab={lab} />
        <div>
          <h1>{m.name}</h1>
          <p>
            {publisher}
            {m.reasoning && " · Reasoning"}
            {m.vision ? " · Vision" : " · Text"}
          </p>
        </div>
      </div>
      <details className="moreSpecs" id="model-card">
        <summary>
          About this model <Icon name="down" />
        </summary>
        {m.about && <p>{m.about}</p>}
        {m.released && <small>Released {fmtDate(m.released)}</small>}
        <ModelCard modelId={id} />
      </details>
      <ConfigurationCards rows={rows} />
    </main>
  );
}
