import HardwareDirectory from "@/components/HardwareDirectory";
import { hardwareDirectoryRows } from "@/lib/configurations";
import { bare } from "@/lib/registry";
export const metadata = { title: "All hardware" };
export default function All() {
  return <HardwareDirectory rows={hardwareDirectoryRows(bare)} />;
}
