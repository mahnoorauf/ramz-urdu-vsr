import type { ReactNode } from "react";
import type { ApiRequestError, Arch, ArchId, PredictResult, PrepareResult, RankedPhrase, ReadResult } from "../api";
import { card, noticeError, noticeWarn } from "../ui";
import { ArchPicker } from "./ArchPicker";
import { Urdu } from "./Urdu";
import { Viewfinder } from "./Viewfinder";

// Real model: the clip is processed first ("prepared"), then read by the architecture the person chooses.
// Demo (mock) mode keeps the one-step flow: idle, reading, done.
export type ReadState =
  | { kind: "idle" }
  | { kind: "preparing" }
  | { kind: "prepared"; prep: PrepareResult }
  | { kind: "reading"; prep?: PrepareResult; arch?: ArchId }
  | { kind: "done"; result: PredictResult | ReadResult; prep?: PrepareResult }
  | { kind: "error"; error: ApiRequestError };

// Plain words for the quality notes the preprocessing gives (the clip passed, but the answer may be weaker).
function plainWarning(w: string): string {
  if (w.startsWith("length")) return "The speech is shorter or longer than the clips Ramz was trained on, so the answer may be less reliable.";
  if (w.includes("clipped")) return "The mouth is close to the edge of the picture.";
  if (w.includes("occluded")) return "Something may be covering part of the mouth.";
  if (w.includes("face_gaps")) return "The face was lost in some frames.";
  if (w.includes("vfr")) return "The video's frame rate varied and was corrected.";
  return w;
}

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
  SESSION_EXPIRED: { title: "The clip is no longer available", tip: "Choose Process this clip to prepare it again." },
  BAD_REQUEST: { title: "Choose a model", tip: "Process the clip, then choose A, B or C." },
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

function MouthPreview({ url }: { url: string }) {
  return (
    <figure className="mx-auto mt-6 max-w-52">
      <video src={url} controls muted loop playsInline className="w-full rounded-2xl bg-ink" />
      <figcaption className="mt-1 text-sm text-muted">The mouth crop the models see.</figcaption>
    </figure>
  );
}

export function ResultPanel({
  state,
  archs,
  onChoose,
}: {
  state: ReadState;
  archs?: Arch[]; // given only with the real model (two-step flow)
  onChoose?: (arch: ArchId) => void;
}) {
  const twoStep = !!archs && archs.length > 0 && !!onChoose;
  const picker = (chosen?: ArchId, busy = false) =>
    twoStep ? <ArchPicker archs={archs} chosen={chosen} busy={busy} onChoose={onChoose} /> : null;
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
                {twoStep
                  ? "Add a clip and choose Process this clip. Then you choose which model reads it."
                  : "Add a clip and choose Read this clip. The Urdu phrase will appear here."}
              </p>
            </Viewfinder>
          </Stage>
        )}

        {state.kind === "preparing" && (
          <Stage>
            <Viewfinder reading className="grid min-h-60 place-items-center">
              <p className="text-center text-lg font-semibold">Processing the clip: finding the face and the mouth…</p>
            </Viewfinder>
          </Stage>
        )}

        {state.kind === "prepared" && (
          <div>
            <p className="text-lg font-semibold">The clip is ready.</p>
            {state.prep.warnings.length > 0 && (
              <div className={`mt-3 ${noticeWarn}`}>
                <p className="font-semibold">It passed the checks, with notes:</p>
                <ul className="list-disc pl-5">
                  {state.prep.warnings.map((w) => (
                    <li key={w}>{plainWarning(w)}</li>
                  ))}
                </ul>
              </div>
            )}
            {state.prep.mouth_preview_url && <MouthPreview url={state.prep.mouth_preview_url} />}
            {picker()}
          </div>
        )}

        {state.kind === "reading" && (
          <div>
            <Stage>
              <Viewfinder reading className="grid min-h-60 place-items-center">
                <p className="text-center text-lg font-semibold">
                  {state.arch ? `Reading the clip with model ${state.arch}…` : "Reading the clip…"}
                </p>
              </Viewfinder>
            </Stage>
            {picker(state.arch, true)}
          </div>
        )}

        {state.kind === "error" && (
          <div role="alert" className={noticeError}>
            <p className="font-semibold">{(HELP[state.error.code] ?? HELP.INTERNAL).title}</p>
            <p>{state.error.message}</p>
            <p className="mt-2 text-muted">{(HELP[state.error.code] ?? HELP.INTERNAL).tip}</p>
          </div>
        )}

        {state.kind === "done" && (
          <Done
            result={state.result}
            preview={state.prep?.mouth_preview_url ?? null}
            prepMs={state.prep?.processing_ms}
            afterResult={picker("arch" in state.result ? state.result.arch : undefined)}
          />
        )}
      </div>
    </section>
  );
}

function scoreText(r: RankedPhrase): string {
  return r.score_kind === "confidence" ? `${Math.round(r.score * 100)}%` : `margin ${r.score >= 0 ? "+" : ""}${r.score.toFixed(2)}`;
}

function TopThree({ items, arch }: { items: RankedPhrase[]; arch: ArchId }) {
  return (
    <div className="mx-auto mt-6 max-w-sm text-left">
      <h3 className="text-sm font-semibold">The three closest phrases</h3>
      <ol className="mt-1 divide-y divide-lilac">
        {items.map((r) => (
          <li key={r.phrase_id} className="flex items-baseline justify-between gap-3 py-1">
            <span>
              <span className="font-semibold">{r.phrase_roman}</span> <span className="text-muted">({r.phrase_english})</span>
            </span>
            <span className="shrink-0 text-sm tabular-nums">{scoreText(r)}</span>
          </li>
        ))}
      </ol>
      {arch === "A" && (
        <p className="mt-1 text-sm text-muted">
          Model A gives an SVM margin, a distance from its decision line. It is not a percentage, so only the order matters.
        </p>
      )}
    </div>
  );
}

function Done({
  result,
  preview,
  prepMs,
  afterResult,
}: {
  result: PredictResult | ReadResult;
  preview: string | null;
  prepMs?: number;
  afterResult?: ReactNode; // the model picker: sits right under the answer, above the mouth video
}) {
  const isSample = result.mode === "mock";
  const read = "top3" in result ? result : null; // two-step result (real model)
  const previewUrl = read ? preview : (result as PredictResult).mouth_preview_url;
  return (
    <div className="text-center">
      {read && <p className="mb-2 text-sm font-semibold">Read by model {read.arch}: {read.arch_name}</p>}
      <Stage>
        {/* key restarts the focus-in reveal for every new result */}
        <Viewfinder key={`${result.phrase_id}-${read?.arch ?? ""}-${result.processing_ms}`} className="come-into-focus px-4 py-6">
          <p>
            {/* Arbitrary sizes on purpose: named sizes (text-5xl) carry line-height 1 and would squash the Urdu line height, clipping Nastaliq's tall strokes. */}
            <Urdu className="block text-[3rem] text-ink md:text-[3.75rem]">{result.phrase_urdu}</Urdu>
          </p>
        </Viewfinder>
      </Stage>

      <p className="mt-4 text-2xl font-semibold">{result.phrase_roman}</p>
      <p className="text-muted">{result.phrase_english}</p>

      {result.confidence !== null && <Confidence value={result.confidence} />}
      {read && <TopThree items={read.top3} arch={read.arch} />}

      {isSample && (
        <p className={`mx-auto mt-6 max-w-sm font-semibold ${noticeWarn}`}>
          Sample result. This phrase was not read from the lips.
        </p>
      )}

      {read && (
        <p className="mx-auto mt-4 max-w-sm text-sm text-muted">
          Ramz always picks one of its 30 trained phrases, even if the person said something else.
        </p>
      )}

      {afterResult}

      {previewUrl && <MouthPreview url={previewUrl} />}

      <p className="mt-6 text-sm text-muted">
        {[
          result.processing_ms >= 1 ? `Read in ${result.processing_ms} ms.` : null,
          !read && (result as PredictResult).duration_s !== null ? `Clip length ${(result as PredictResult).duration_s} seconds.` : null,
          prepMs !== undefined ? `Processing took ${prepMs} ms.` : null,
        ]
          .filter(Boolean)
          .join(" ")}
      </p>
    </div>
  );
}
