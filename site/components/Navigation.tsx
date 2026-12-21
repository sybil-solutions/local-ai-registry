"use client";
import { useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import Link from "next/link";
import Icon from "./Icon";
const nav = [
  ["Hardware", "/hardware/"],
  ["Models", "/models/"],
  ["How it works", "/docs/"],
];
export default function Navigation() {
  const path = usePathname();
  const [light, setLight] = useState(false);
  const menu = useRef<HTMLDetailsElement>(null);
  function theme(on: boolean) {
    document.documentElement.classList.toggle("dark", !on);
    setLight(on);
  }
  useEffect(() => {
    try {
      theme(localStorage.getItem("sybil-theme") === "light");
    } catch {}
    function close(e: Event) {
      if (menu.current && !menu.current.contains(e.target as Node)) menu.current.open = false;
    }
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape" && menu.current?.open) {
        menu.current.open = false;
        menu.current.querySelector("summary")?.focus();
      }
    }
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", escape);
    };
  }, []);
  useEffect(() => {
    if (menu.current) menu.current.open = false;
  }, [path]);
  const links = nav.map(([title, url]) => (
    <Link
      key={url}
      href={url}
      aria-current={
        (path + "/").startsWith(url) || (url === "/hardware/" && (path === "/" || path.startsWith("/gpu/")))
          ? "page"
          : undefined
      }
    >
      {title}
    </Link>
  ));
  return (
    <>
      <nav aria-label="Main">{links}</nav>
      <Link className="getApp" href="/download/">
        Download <Icon name="download" />
      </Link>
      <details ref={menu} className="navMore">
        <summary aria-label="Menu" className="icon">
          <Icon name="menu" />
        </summary>
        <div
          onClick={() => {
            if (menu.current) menu.current.open = false;
          }}
        >
          {links}
          <Link href="/hardware/all/">All hardware</Link>
          <Link href="/videos/">Videos</Link>
          <a href="/docs/#api">API &amp; SDKs</a>
          <button
            onClick={() => {
              theme(!light);
              try {
                localStorage.setItem("sybil-theme", light ? "dark" : "light");
              } catch {}
            }}
          >
            <Icon name={light ? "moon" : "sun"} />
            {light ? "Dark" : "Light"} mode
          </button>
        </div>
      </details>
    </>
  );
}
