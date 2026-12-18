import Link from "next/link";
import release from "../../dist/release.json";
import copy from "@/lib/landing/copy.json";
import s from "@/app/landing.module.css";

// The header and footer of every page: the landing, the videos page and the registry pages (see (registry)/layout.tsx).
export const X = "https://x.com/0xSero";
export const SYBIL = "https://www.sybilsolutions.ai";
export const PLUGIN = "https://github.com/sybil-solutions/omarchy-local-ai";
export const REGISTRY = "https://github.com/sybil-solutions/local-ai-registry";
// Where the desktop app's releases are published. public/_redirects sends /download/mac and /install.sh to its newest one.
export const RELEASES = "https://github.com/sybil-solutions/local-ai-releases";
const NAV: Record<string, string> = { download: "/download/", "what it is": "/#what", models: "/models/", hardware: "/hardware/", videos: "/videos/", "how it works": "/#how", contribute: "/#contribute", github: REGISTRY, docs: "/docs/", api: "/docs/#api" };

export const list = (v: string | null | undefined) => String(v ?? "").split(",").map((x) => x.trim()).filter(Boolean);

export function SybilSigil({ size = 24 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true" focusable="false" className={s.sigil} fill="none">
      <circle cx="32" cy="32" r="29" stroke="currentColor" strokeWidth="1.6" opacity="0.55" />
      <circle cx="32" cy="32" r="20.5" stroke="currentColor" strokeWidth="1.6" opacity="0.75" />
      <circle cx="32" cy="32" r="12" stroke="currentColor" strokeWidth="1.6" />
      <circle cx="32" cy="32" r="4.5" fill="currentColor" />
    </svg>
  );
}

export function XIcon() {
  return (
    <svg viewBox="0 0 24 24" width="1em" height="1em" aria-hidden="true" className={s.xicon}>
      <path fill="currentColor" d="M18.24 2.25h3.31l-7.23 8.26 8.5 11.24h-6.66l-5.21-6.82-5.97 6.82H1.67l7.73-8.84L1.25 2.25h6.83l4.71 6.23 5.45-6.23Zm-1.16 17.52h1.83L7.08 4.13H5.12l11.96 15.64Z" />
    </svg>
  );
}

export function SiteNav() {
  return (
    <header className={s.nav}>
      <div className={s.navInner}>
        <Link href="/" className={s.brand}>
          <SybilSigil size={24} />
          <span className={s.word}>{copy.word}</span>
        </Link>
        <nav aria-label="Main">
          {list(copy.sNav).map((label) => {
            const href = NAV[label.toLowerCase()] ?? "#";
            return href.startsWith("http") ? <a key={label} href={href}>{label}</a> : <Link key={label} href={href}>{label}</Link>;
          })}
          {copy.sFollow && <a href={X} className={s.btn}><XIcon />{copy.sFollow}</a>}
        </nav>
      </div>
    </header>
  );
}

export function SiteFoot() {
  return (
    <footer className={s.foot}>
      <div className={s.footInner}>
        <div className={s.footBrand}>
          <Link href="/" className={s.brand}>
            <SybilSigil size={24} />
            <span className={s.word}>{copy.word}</span>
          </Link>
          <p>Tested open-weight recipes for hardware you own. Part of Sybil Solutions by 0xSero.</p>
        </div>
        <div className={s.footCols}>
          <div className={s.footCol}>
            <h2>Registry</h2>
            <ul>
              <li><Link href="/hardware/">Hardware</Link></li>
              <li><Link href="/models/">Models</Link></li>
              <li><Link href="/download/">Download</Link></li>
              <li><Link href="/videos/">Videos</Link></li>
              <li><Link href="/docs/">Docs &amp; API</Link></li>
              <li><a href="/api/v2/release.json" title={release.id}>Release {release.id.slice(0, 12)}</a></li>
            </ul>
          </div>
          <div className={s.footCol}>
            <h2>Elsewhere</h2>
            <ul>
              <li><a href={SYBIL}>sybilsolutions.ai</a></li>
              <li><a href={REGISTRY}>GitHub registry</a></li>
              <li><a href={X}>X ({copy.sFooter})</a></li>
            </ul>
          </div>
        </div>
      </div>
    </footer>
  );
}
