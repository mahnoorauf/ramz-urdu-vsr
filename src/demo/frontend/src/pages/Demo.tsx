import { useEffect, useRef, useState } from "react";
import { ApiRequestError, getHealth, predict } from "../api";
import { ModeNotice } from "../components/ModeNotice";
import { ReadState, ResultPanel } from "../components/ResultPanel";
import { UploadBox } from "../components/UploadBox";
import { Viewfinder } from "../components/Viewfinder";
import { WebcamCapture } from "../components/WebcamCapture";
import { usePageTitle, useLoad } from "../hooks";
import { btnPrimary, btnSecondary, card, noticeError } from "../ui";

type Source = "upload" | "webcam";

function formatSize(bytes: number): string {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function Demo() {
  usePageTitle("Try Ramz");
  const health = useLoad(getHealth);
  const limits = health.data?.limits;

  const [source, setSource] = useState<Source>("upload");
  const [clip, setClip] = useState<File | null>(null);
  const [clipUrl, setClipUrl] = useState<string | null>(null);
  const [state, setState] = useState<ReadState>({ kind: "idle" });
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!clip) {
      setClipUrl(null);
      return;
    }
    const url = URL.createObjectURL(clip);
    setClipUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [clip]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const reset = () => {
    abortRef.current?.abort();
    setClip(null);
    setState({ kind: "idle" });
  };

  const chooseSource = (next: Source) => {
    if (next === source) return;
    reset();
    setSource(next);
  };

  // The server has the final say. These checks only give an instant answer for the common mistakes.
  const accept = (file: File) => {
    abortRef.current?.abort();
    const ext = "." + (file.name.split(".").pop() ?? "").toLowerCase();
    if (limits && !limits.extensions.includes(ext)) {
      setClip(null);
      setState({
        kind: "error",
        error: new ApiRequestError(
          "UNSUPPORTED_TYPE",
          `This file type isn't supported. Use one of: ${limits.extensions.map((e) => e.slice(1)).join(", ")}.`,
        ),
      });
      return;
    }
    if (limits && file.size > limits.max_upload_mb * 1024 * 1024) {
      setClip(null);
      setState({
        kind: "error",
        error: new ApiRequestError(
          "TOO_LARGE",
          `This file is larger than ${limits.max_upload_mb} MB. Trim the clip to the phrase and try again.`,
        ),
      });
      return;
    }
    setClip(file);
    setState({ kind: "idle" });
  };

  const read = async () => {
    if (!clip) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setState({ kind: "reading" });
    try {
      setState({ kind: "done", result: await predict(clip, controller.signal) });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      setState({
        kind: "error",
        error: e instanceof ApiRequestError ? e : new ApiRequestError("INTERNAL", "Something went wrong."),
      });
    }
  };

  const reading = state.kind === "reading";

  return (
    <>
      <h1 className="text-4xl font-semibold md:text-5xl">Try Ramz</h1>
      <p className="mt-4 max-w-[60ch] text-xl text-muted">
        Add a short clip of one speaker facing the camera. Ramz ignores the sound and reads the mouth.
      </p>

      <div className="mt-6 max-w-3xl">
        {health.error ? (
          <div role="alert" className={noticeError}>
            <p className="font-semibold">The Ramz server isn't reachable</p>
            <p>{health.error.message}</p>
          </div>
        ) : (
          <ModeNotice mode={health.data?.mode} />
        )}
      </div>

      <div className="mt-10 grid gap-8 lg:grid-cols-2">
        <section aria-labelledby="clip-heading" className={card}>
          <h2 id="clip-heading" className="mb-5 inline-block rounded-full bg-sky px-4 py-1 text-xl font-semibold">
            Clip
          </h2>

          <div role="group" aria-label="Where the clip comes from" className="mb-5 flex gap-2">
            {(
              [
                ["upload", "Upload a clip"],
                ["webcam", "Record with webcam"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                aria-pressed={source === value}
                onClick={() => chooseSource(value)}
                className={`rounded-full border-2 border-grape px-4 py-2 font-semibold transition-colors motion-reduce:transition-none ${
                  source === value ? "bg-grape text-frame" : "bg-frame/60 text-grape hover:bg-lilac"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {!clip && source === "upload" && <UploadBox limits={limits} onPick={accept} />}
          {!clip && source === "webcam" && (
            <WebcamCapture
              onCapture={(file) => {
                setClip(file);
                setState({ kind: "idle" });
              }}
            />
          )}

          {clip && clipUrl && (
            <div>
              <Viewfinder>
                <video
                  key={clipUrl}
                  src={clipUrl}
                  controls
                  muted
                  playsInline
                  className="aspect-video w-full rounded-2xl bg-ink object-contain"
                />
              </Viewfinder>
              <p className="mt-3 text-muted">
                {clip.name}, {formatSize(clip.size)}. Played without sound.
              </p>
              <div className="mt-4 flex flex-wrap gap-3">
                <button type="button" onClick={read} disabled={reading} className={btnPrimary}>
                  {reading ? "Reading…" : "Read this clip"}
                </button>
                <button type="button" onClick={reset} disabled={reading} className={btnSecondary}>
                  {source === "upload" ? "Choose another clip" : "Record again"}
                </button>
              </div>
            </div>
          )}
        </section>

        <ResultPanel state={state} />
      </div>

      <p className="mt-12 max-w-[64ch] text-muted">
        Your clip is read for this request only and deleted when Ramz is done. Nothing is saved.
      </p>
    </>
  );
}
