import type { ReactNode } from "react";
import type { ApiRequestError, PredictResult } from "../api";
import { card, noticeError, noticeWarn } from "../ui";
import { Urdu } from "./Urdu";
import { Viewfinder } from "./Viewfinder";

export type ReadState =
  | { kind: "idle" }
  | { kind: "reading" }
  | { kind: "done"; result: PredictResult }
  | { kind: "error"; error: ApiRequestError };

// What went wrong, in plain words, and what to do about it. The server's own message follows the title.
const HELP: Record<string, { title: string; tip: string }> = {
  NO_FACE: { title: "No face found", tip: "Face the camera so your whole face is in view, about 50 to 70 cm away, with light on your face." },
  MULTIPLE_FACES: { title: "More than one face", tip: "Record one speaker at a time." },
  MOUTH_OUT_OF_FRAME: { title: "The mouth left the frame", tip: "Keep your head still and your mouth inside the picture for the whole clip." },
  LOW_QUALITY: { title: "The mouth isn't clear enough", tip: "Use even light on the face and hold the camera steady." },
  TOO_SHORT: { title: "The clip is too short", tip: "Record the whole phrase, with a moment of closed mouth before it." },
  TOO_LONG: { title: "The clip is too long", tip: "Trim the clip so it holds one phrase." },
  UNSUPPORTED_TYPE: { title: "This file type isn't supported", tip: "Export the clip as mp4 and add it again." },
  TOO_LARGE: { title: "This file is too large", tip: "Trim the clip to one phrase." },
  UNREADABLE: { title: "This file can't be read", tip: "Export the clip again as mp4, or record it with the webcam." },
  NO_FILE: { title: "No clip added", tip: "Add a clip first." },
  NETWORK: { title: "The Ramz server isn't reachable", tip: "Start the backend, then try again." },
  MODEL_NOT_CONNECTED: { title: "The model isn't connected", tip: "Restart the server in demo mode to get sample phrases." },
  INTERNAL: { title: "Something went wrong", tip: "Try again. If it keeps happening, restart the server." },
};

// The soft pastel backdrop behind the viewfinder in every state of the panel.
function Stage({ children }: { children: ReactNode }) {
  return <div className="rounded-3xl bg-linear-to-br from-lilac/70 via-blush/50 to-peach/60 p-3">{children}</div>;
}

function Confidence({ value }: { value: number }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="mx-auto mt-6 max-w-xs">
      <p className="flex justify-between text-sm font-semibold">
        <span>Confidence</span>
        <span>{pct}%</span>
      </p>
      <div
        role="meter"
        aria-label="Confidence"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        className="mt-1 h-3 overflow-hidden rounded-full bg-lilac"
      >
        <div className="h-full rounded-full bg-linear-to-r from-grape to-bloom" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

export function ResultPanel({ state }: { state: ReadState }) {
  return (
    <section aria-labelledby="result-heading" className={`min-h-72 ${card}`}>
      <h2 id="result-heading" className="mb-5 inline-block rounded-full bg-mint px-4 py-1 text-xl font-semibold">
        Phrase
      </h2>
      <div aria-live="polite">
        {state.kind === "idle" && (
          <Stage>
            <Viewfinder className="grid min-h-60 place-items-center">
              <p className="max-w-xs text-center text-ink">
                Add a clip and choose Read this clip. The Urdu phrase will appear here.
              </p>
            </Viewfinder>
          </Stage>
        )}

        {state.kind === "reading" && (
          <Stage>
            <Viewfinder reading className="grid min-h-60 place-items-center">
              <p className="text-center text-lg font-semibold">Reading the clip…</p>
            </Viewfinder>
          </Stage>
        )}

        {state.kind === "error" && (
          <div role="alert" className={noticeError}>
            <p className="font-semibold">{(HELP[state.error.code] ?? HELP.INTERNAL).title}</p>
            <p>{state.error.message}</p>
            <p className="mt-2 text-muted">{(HELP[state.error.code] ?? HELP.INTERNAL).tip}</p>
          </div>
        )}

        {state.kind === "done" && <Done result={state.result} />}
      </div>
    </section>
  );
}

function Done({ result }: { result: PredictResult }) {
  const isSample = result.mode === "mock";
  return (
    <div className="text-center">
      <Stage>
        {/* key restarts the focus-in reveal for every new result */}
        <Viewfinder key={`${result.phrase_id}-${result.processing_ms}`} className="come-into-focus px-4 py-6">
          <p>
            {/* Arbitrary sizes on purpose: named sizes (text-5xl) carry line-height 1 and would squash the Urdu line height, clipping Nastaliq's tall strokes. */}
            <Urdu className="block text-[3rem] text-ink md:text-[3.75rem]">{result.phrase_urdu}</Urdu>
          </p>
        </Viewfinder>
      </Stage>

      <p className="mt-4 text-2xl font-semibold">{result.phrase_roman}</p>
      <p className="text-muted">{result.phrase_english}</p>

      {result.confidence !== null && <Confidence value={result.confidence} />}

      {isSample && (
        <p className={`mx-auto mt-6 max-w-sm font-semibold ${noticeWarn}`}>
          Sample result. This phrase was not read from the lips.
        </p>
      )}

      {result.mouth_preview_url && (
        <figure className="mx-auto mt-6 max-w-xs">
          <video
            src={result.mouth_preview_url}
            controls
            muted
            loop
            playsInline
            className="w-full rounded-2xl bg-ink"
          />
          <figcaption className="mt-1 text-sm text-muted">The mouth crop the model saw.</figcaption>
        </figure>
      )}

      <p className="mt-6 text-sm text-muted">
        {[
          result.processing_ms >= 1 ? `Read in ${result.processing_ms} ms.` : null,
          result.duration_s !== null ? `Clip length ${result.duration_s} seconds.` : null,
        ]
          .filter(Boolean)
          .join(" ")}
      </p>
    </div>
  );
}
