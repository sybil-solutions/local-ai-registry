"use client";
import { useEffect } from "react";
export default function Ripple() {
  useEffect(() => {
    wave();
    const observer = new MutationObserver(wave);
    observer.observe(document.documentElement, { attributeFilter: ["class"] });
    window.addEventListener("resize", wave);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", wave);
    };
  }, []);
  return <canvas id="ripple" aria-hidden />;
}
function wave() {
  const canvas = document.querySelector<HTMLCanvasElement>("#ripple");
  if (!canvas?.offsetWidth) return;
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    r = Math.min(devicePixelRatio * 1.35, 2);
  canvas.width = w * r;
  canvas.height = h * r;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(r, r);
  const dark = document.documentElement.classList.contains("dark");
  ctx.globalCompositeOperation = dark ? "lighter" : "source-over";
  const tau = Math.PI * 2;
  const rows = 77,
    cols = Math.floor(w / 3.3);
  const color = dark ? "255,43,30" : "211,40,30";
  let seed = 35;
  function rand() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  function mesh(u: number, v: number) {
    return (
      0.5 + 0.3 * v - 0.24 * Math.cos(5.6 * u - 1.6 * v) + 0.12 * Math.sin(10 * u + v * 2.7) + 0.09 * Math.cos(4.5 * v)
    );
  }
  for (let j = 0; j < rows; j++) {
    const v = j / (rows - 1),
      fade = 0.34 + 0.66 * Math.sin(v * Math.PI);
    const a = 0.128 * fade * (1 - 0.65 * v);
    if (j % 2 === 0) {
      ctx.beginPath();
      ctx.strokeStyle = "rgba(" + color + "," + a + ")";
      ctx.lineWidth = 0.6;
      for (let i = 0; i <= cols; i++) {
        const u = i / cols;
        ctx.lineTo(w * u, h * mesh(u, v));
      }
      ctx.stroke();
    }
    for (let i = -1; i <= cols; i++) {
      const u = (i + v * 1.5) / cols;
      const y = h * mesh(u, v),
        x = u * w;
      const brightness =
        0.74 * (0.18 + 0.82 * (0.5 + 0.5 * Math.cos(u * 11 + v * 4.6 - 0.4))) * (0.4 + rand() * 0.7) * fade;
      const size = 0.49 + 0.46 * v + 0.32 * rand();
      ctx.fillStyle = "rgba(" + color + "," + brightness + ")";
      ctx.beginPath();
      ctx.arc(x, y, size, 0, tau);
      ctx.fill();
      if (rand() < 0.16) {
        ctx.fillStyle = "rgba(" + color + "," + brightness * 0.47 + ")";
        ctx.fillRect(x + 6 * rand() - 3, y + (rand() - 0.56) * 89, 1, 1);
      }
    }
  }
}
