"use client";
import { useEffect, useRef, useState } from "react";
import Icon from "./Icon";

export function Search({
  value,
  placeholder,
  change,
  enter,
}: {
  value: string;
  placeholder: string;
  change: (q: string) => void;
  enter?: () => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    function focus(e: KeyboardEvent) {
      if (
        e.key === "/" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !(e.target instanceof HTMLInputElement) &&
        !document.querySelector("dialog[open]")
      ) {
        e.preventDefault();
        ref.current?.focus();
      }
    }
    window.addEventListener("keydown", focus);
    return () => window.removeEventListener("keydown", focus);
  }, []);
  return (
    <div className="search">
      <Icon name="search" />
      <input
        ref={ref}
        type="search"
        autoComplete="off"
        placeholder={placeholder}
        aria-label={placeholder}
        value={value}
        onChange={(e) => change(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") enter?.();
        }}
      />
      {value ? (
        <button
          type="button"
          className="icon"
          aria-label="Clear search"
          onClick={() => {
            change("");
            ref.current?.focus();
          }}
        >
          <Icon name="x" />
        </button>
      ) : (
        <kbd>/</kbd>
      )}
    </div>
  );
}

// Keep view state on the history entry, without putting searches in URLs.
export function useView<T>(key: string, initial: T) {
  const [value, setValue] = useState(initial);
  useEffect(() => {
    const restore = () => setValue(window.history.state?.[key] ?? initial);
    restore();
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, [key]);
  function update(next: T) {
    setValue(next);
    window.history.replaceState({ ...window.history.state, [key]: next }, "");
  }
  return [value, update] as const;
}
