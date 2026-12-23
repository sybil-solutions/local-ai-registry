import { SiteFoot, SiteNav } from "@/components/SiteNav";
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <SiteNav />
      <div id="screen">{children}</div>
      <SiteFoot />
    </>
  );
}
