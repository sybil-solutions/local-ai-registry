const paths = {
  people:
    "M15 20v-1.6a4 4 0 00-4-4H6a4 4 0 00-4 4V20M12 7.5a3.5 3.5 0 11-7 0 3.5 3.5 0 017 0ZM16 4.3a3.5 3.5 0 010 6.5M18 14.5q4 .6 4 4V20",
  adjust:
    "M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  layers: "M2 7l10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5",
  scan: "M3 9V5q0-2 2-2h4m6 0h4q2 0 2 2v4m0 6v4q0 2-2 2h-4m-6 0H5q-2 0-2-2v-4M2 12h20M8 8h8v8H8Z",
  moon: "M20.8 13.5A9 9 0 0 1 10.5 3.2a9 9 0 1 0 10.3 10.3Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  menu: "M3 6h18M3 12h18M3 18h18",
  search: "M18 10.8a7.3 7.3 0 1 1-14.6 0 7.3 7.3 0 1 1 14.6 0ZM16 16l5 5",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4",
  cpu: "M7 5h10q2 0 2 2v10q0 2-2 2H7q-2 0-2-2V7q0-2 2-2M9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  book: "M2 5q6-2 10 1 4-3 10-1v14q-6-2-10 1-4-3-10-1ZM12 6v14",
  terminal: "M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2M6.5 9l3 3-3 3m6 0H17",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v5m0-9v.4",
  x: "M6 6l12 12M6 18 18 6",
  down: "M6 9l6 6 6-6",
  right: "M5 12h14m-6-6 6 6-6 6",
  left: "M19 12H5m6 6-6-6 6-6",
  list: "M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5",
  grid: "M3 3h7v7H3ZM14 3h7v7h-7ZM3 14h7v7H3ZM14 14h7v7h-7Z",
  sort: "M8 20V4m-4 4 4-4 4 4M16 4v16m-4-4 4 4 4-4",
  asc: "M12 20V4m-6 6 6-6 6 6",
  desc: "M12 4v16m-6-6 6 6 6-6",
  copy: "M9 9h12v12H9ZM5 15H3V3h12v2",
  github:
    "M12 .7a11.55 11.55 0 0 0-3.65 22.51c.58.1.79-.25.79-.56v-2.16c-3.22.7-3.9-1.37-3.9-1.37-.52-1.34-1.28-1.7-1.28-1.7-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.04 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.74-1.55-2.57-.29-5.26-1.28-5.26-5.71 0-1.26.45-2.3 1.19-3.11-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.18 1.18a11 11 0 0 1 5.79 0c2.21-1.49 3.18-1.18 3.18-1.18.63 1.59.23 2.77.11 3.06.74.81 1.19 1.85 1.19 3.11 0 4.44-2.7 5.41-5.28 5.7.42.36.79 1.06.79 2.14v3.2c0 .31.21.67.8.56A11.55 11.55 0 0 0 12 .7Z",
};

export default function Icon({ name }: { name: keyof typeof paths }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 24 24"
      strokeLinecap="round"
      strokeLinejoin="round"
      width="1em"
      height="1em"
      strokeWidth="1.8"
      stroke={name === "github" ? "none" : "currentColor"}
      fill={name === "github" ? "currentColor" : "none"}
    >
      <path d={paths[name]} />
    </svg>
  );
}
export function Arrow() {
  return (
    <i className="end">
      <Icon name="right" />
    </i>
  );
}
