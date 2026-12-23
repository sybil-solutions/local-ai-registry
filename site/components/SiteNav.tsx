import Link from "next/link";
import release from "../../dist/release.json";

import Navigation from "./Navigation";

// The header and footer of every page: the landing, the videos page and the registry pages (see (registry)/layout.tsx).
export const X = "https://x.com/0xSero";
export const SYBIL = "https://www.sybilsolutions.ai";
export const PLUGIN = "https://github.com/sybil-solutions/omarchy-local-ai";
export const REGISTRY = "https://github.com/sybil-solutions/local-ai-registry";
// Where the desktop app's releases are published. public/_redirects sends /download/mac and /install.sh to its newest one.
export const RELEASES = "https://github.com/sybil-solutions/local-ai-releases";
export function SybilSigil({ size = 24 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      aria-hidden="true"
      focusable="false"
      className="sigil"
      fill="none"
    >
      <circle cx="32" cy="32" r="29" stroke="currentColor" strokeWidth="1.6" opacity="0.55" />
      <circle cx="32" cy="32" r="20.5" stroke="currentColor" strokeWidth="1.6" opacity="0.75" />
      <circle cx="32" cy="32" r="12" stroke="currentColor" strokeWidth="1.6" />
      <circle cx="32" cy="32" r="4.5" fill="currentColor" />
    </svg>
  );
}

export function XIcon() {
  return (
    <svg viewBox="0 0 24 24" width="1em" height="1em" aria-hidden="true" className="xicon">
      <path
        fill="currentColor"
        d="M18.24 2.25h3.31l-7.23 8.26 8.5 11.24h-6.66l-5.21-6.82-5.97 6.82H1.67l7.73-8.84L1.25 2.25h6.83l4.71 6.23 5.45-6.23Zm-1.16 17.52h1.83L7.08 4.13H5.12l11.96 15.64Z"
      />
    </svg>
  );
}

export function SiteNav() {
  return (
    <header className="siteNav">
      <div>
        <Link href="/" className="brand">
          <SybilSigil size={28} />
          Sybil AI
        </Link>
        <Navigation />
      </div>
    </header>
  );
}
export function SiteFoot() {
  return (
    <footer className="siteFoot">
      <div>
        <Link href="/" className="brand">
          Sybil AI
        </Link>
        <Link href="/hardware/all/">All hardware</Link>
        <Link href="/models/">Models</Link>
        <Link href="/docs/">How it works</Link>
        <Link href="/download/">Download</Link>
        <Link href="/videos/">Videos</Link>
        <a href={REGISTRY}>GitHub ↗</a>
        <a href="/api/v2/release.json" title={release.id}>
          Release {release.id.slice(0, 12)}
        </a>
      </div>
    </footer>
  );
}
