"use client";
import { Fragment, useState, useEffect, useRef } from "react";
import Link from "next/link";
import Icon, { Arrow } from "./Icon";
import { Speed, LabMark } from "./RegistryUI";
import { identity } from "@/lib/labs";
import type { listingRows } from "@/lib/configurations";
const steps = [
  [
    "Hardware",
    "Choose your hardware",
    "Detect your GPU or choose it by name. Check the memory size to find recipes for your exact device.",
    "hardware",
    "Find my hardware",
  ],
  [
    "Model",
    "Pick a model",
    "Choose a model for your task. Compare how fast it writes in tokens per second and check how many GPUs it needs.",
    "models",
    "Browse models",
  ],
  [
    "Run",
    "Run it locally",
    "Review the recipe, then run its command in your terminal. Prefer a graphical interface? Use the Local AI app.",
    "download",
    "Get the app",
  ],
];
export default function Tour({ examples }: { examples: ReturnType<typeof listingRows> }) {
  const [step, setStep] = useState(0);
  const [pick, setPick] = useState(0);
  const device = "RTX 3060 · 12 GB";
  const row = examples[pick],
    v = row?.variants[0];
  const panel = useRef<HTMLDivElement>(null);
  function show(i: number) {
    setStep(i);
    requestAnimationFrame(() => panel.current?.focus({ preventScroll: true }));
  }
  useEffect(() => {
    function open() {
      const target = document.getElementById(location.hash.slice(1));
      if (target instanceof HTMLDetailsElement) {
        target.open = true;
        target.scrollIntoView();
      }
    }
    open();
    window.addEventListener("hashchange", open);
    return () => window.removeEventListener("hashchange", open);
  }, []);
  return (
    <section className="tour" aria-label="Getting started">
      <div className="tourIntro">
        <h1>How it works</h1>
        <div className="tourSteps" role="group" aria-label="Walkthrough steps">
          {steps.map(([short, title, copy, to, action], i) => (
            <Fragment key={short}>
              <button
                className="tourStep"
                aria-pressed={i === step}
                aria-controls="tourDescription example"
                onClick={() => setStep(i)}
              >
                <span className="stepNumber">{i + 1}</span>
                <span className="stepTitle">{title}</span>
                <span className="shortStep">{short}</span>
              </button>
              {step === i && (
                <div id="tourDescription">
                  <h2>{title}</h2>
                  <p>{copy}</p>
                  <Link className="textlink" href={"/" + to + "/"}>
                    {action} <Icon name="right" />
                  </Link>
                </div>
              )}
            </Fragment>
          ))}
        </div>
      </div>
      <div id="example" role="region" aria-label="Example setup" ref={panel} tabIndex={-1}>
        {step === 0 ? (
          <div className="exampleCover">
            <div className="guideArt" aria-hidden />
            <div className="exampleFoot">
              <div>
                <small>Example setup</small>
                <strong>{device}</strong>
              </div>
              <button className="accent" onClick={() => show(1)}>
                Try example <Icon name="right" />
              </button>
            </div>
          </div>
        ) : step === 1 || !row ? (
          <div className="sampleList">
            <button className="exampleBack" onClick={() => show(0)}>
              <Icon name="left" /> Example setup
            </button>
            <h2>{device}</h2>
            {examples.map((r, i) => {
              const m = identity(r.modelId, r.family);
              return (
                <button
                  key={r.id}
                  className="sampleChoice"
                  onClick={() => {
                    setPick(i);
                    show(2);
                  }}
                >
                  <LabMark lab={m.lab} />
                  <span>
                    <b>{r.model}</b>
                    <small>{m.use}</small>
                  </span>
                  <Speed value={r.variants[0].decode} />
                  <Arrow />
                </button>
              );
            })}
            <Link className="textlink" href="/gpu/rtx-3060-12gb/">
              All models for this GPU <Icon name="right" />
            </Link>
          </div>
        ) : (
          <div className="sampleRecipe">
            <button className="exampleBack" onClick={() => show(1)}>
              <Icon name="left" /> Change model
            </button>
            <div className="chosenExample">
              <LabMark lab={identity(row.modelId, row.family).lab} />
              <div>
                <h2>{row.model}</h2>
                <small>{device}</small>
              </div>
            </div>
            <dl>
              <div>
                <dt>Setup</dt>
                <dd>{v.label}</dd>
              </div>
              <div>
                <dt>Speed</dt>
                <dd>
                  <Speed value={v.decode} />
                </dd>
              </div>
              <div>
                <dt>Test result</dt>
                <dd>{v.status}</dd>
              </div>
            </dl>
            <a className="accent" href={v.href}>
              View recipe <Icon name="right" />
            </a>
          </div>
        )}
      </div>
    </section>
  );
}
