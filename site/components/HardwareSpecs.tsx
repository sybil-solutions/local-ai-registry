// A card's spec sheet: memory, compute, throughput per precision, price, and where each came from.
import type { Specs } from "@/lib/registry";

const Rows = ({ title, rows }: { title: string; rows: [string, string][] }) => (
  <div className="table-wrap">
    <div className="table-head">{title}</div>
    <table className="t">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k}>
            <td className="dim" style={{ width: "42%" }}>{k}</td>
            <td>{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);
const tf = (v: number | null) => (v == null ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: 1 }));

export default function HardwareSpecs({ h }: { h: Specs }) {
  const coreRows: [string, string][] = [
    ...h.memory,
    ...h.compute,
    ...(h.products.length ? [["Sold in", h.products.join(", ")] as [string, string]] : []),
  ];
  return (
    <section id="hardware">
      <h2>Hardware specifications</h2>
      <div className="spec-grid">
        <div className="spec-col">
          <Rows title="Memory & architecture" rows={coreRows} />
        </div>
        <div className="spec-col">
          {h.tflops.length > 0 && (
            <div className="table-wrap">
              <div className="table-head">Peak throughput</div>
              <table className="t">
                <thead>
                  <tr>
                    <th>Precision</th>
                    <th className="num">Dense TFLOPS</th>
                    <th className="num">2:4 sparse</th>
                  </tr>
                </thead>
                <tbody>
                  {h.tflops.map(([p, d, s]) => (
                    <tr key={p}>
                      <td className="key">{p}</td>
                      <td className="num">{tf(d)}</td>
                      <td className="num dim">{tf(s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {h.price.length > 0 && <Rows title="Pricing" rows={h.price} />}
        </div>
      </div>
      {h.listings.length > 0 && (
        <div className="table-wrap" style={{ marginTop: 20 }}>
          <div className="table-head">Observed listings</div>
          <table className="t">
            <thead>
              <tr>
                <th>Listing</th>
                <th className="num">Price</th>
                <th>Seen</th>
                <th>Where</th>
              </tr>
            </thead>
            <tbody>
              {h.listings.map((l, i) => (
                <tr key={i}>
                  <td>{l.what}</td>
                  <td className="num">{l.price}</td>
                  <td className="dim" style={{ whiteSpace: "nowrap" }}>{l.at}</td>
                  <td style={{ whiteSpace: "nowrap" }}><a href={l.url} rel="nofollow noopener" target="_blank">{l.publisher} ›</a></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {h.sources.length > 0 && (
        <p className="dim" style={{ fontSize: 13, marginTop: 18 }}>
          Sources: {h.sources.map((s, i) => {
            const n = h.sources.slice(0, i).filter((x) => x.publisher === s.publisher).length;
            return <span key={s.url}>{i ? ", " : ""}<a href={s.url} rel="nofollow noopener" target="_blank" style={{ borderBottom: "1px solid var(--line-2)" }}>{s.publisher}{n ? ` (${n + 1})` : ""}</a></span>;
          })}
        </p>
      )}
    </section>
  );
}
