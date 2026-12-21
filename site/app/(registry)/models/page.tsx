import ModelDirectory from "@/components/ModelDirectory";
import { modelDirectoryRows } from "@/lib/configurations";
export const metadata = {
  title: "Models",
  description: "Browse local AI models by lab, capability and hardware support.",
};
export default function Models() {
  return <ModelDirectory rows={modelDirectoryRows()} />;
}
