import Guided from "@/components/Guided";
import { hardwareDirectoryRows } from "@/lib/configurations";
import { bare } from "@/lib/registry";
export const metadata = {
  title: "Hardware",
  description: "Find tested local AI models and launch commands for your GPU, Mac or CPU.",
};
export default function Hardware() {
  return <Guided rows={hardwareDirectoryRows(bare)} />;
}
