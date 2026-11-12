import { useState } from "react";
import type { Limits } from "../api";

export function UploadBox({ limits, onPick }: { limits?: Limits; onPick: (file: File) => void }) {
  const [dragging, setDragging] = useState(false);
  const types = limits ? limits.extensions.map((e) => e.replace(".", "")).join(", ") : "mp4, mov, webm, mkv, avi, m4v";
  const length = limits ? `${limits.min_duration_s} to ${limits.max_duration_s} seconds` : "a few seconds";

  return (
    <label
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file) onPick(file);
      }}
      className={`block cursor-pointer rounded-3xl border-2 border-dashed px-6 py-12 text-center transition-colors motion-reduce:transition-none has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-offset-3 has-[:focus-visible]:outline-ink ${
        dragging ? "border-grape bg-mint" : "border-grape/50 bg-mist hover:border-grape hover:bg-lilac/50"
      }`}
    >
      <input
        type="file"
        accept="video/*,.mkv,.avi,.m4v"
        className="sr-only"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onPick(file);
          e.target.value = ""; // choosing the same file again should still work
        }}
      />
      <span aria-hidden="true" className="mx-auto mb-4 grid size-14 place-items-center rounded-full bg-lilac text-grape">
        <svg viewBox="0 0 24 24" className="size-7" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 16V4" />
          <path d="m7 9 5-5 5 5" />
          <path d="M5 20h14" />
        </svg>
      </span>
      <span className="block text-xl font-semibold">Choose a video, or drop it here</span>
      <span className="mt-2 block text-muted">
        One speaker facing the camera, {length} long. Accepted types: {types}. Sound is ignored.
      </span>
    </label>
  );
}
