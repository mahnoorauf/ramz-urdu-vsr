import { useEffect, useRef, useState } from "react";
import { btnPrimary, noticeError } from "../ui";
import { Viewfinder } from "./Viewfinder";

const MIN_RECORD_S = 1;
const MAX_RECORD_S = 6;
const COUNTDOWN_FROM = 3;

function pickMimeType(): string | undefined {
  const options = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
  return options.find((t) => MediaRecorder.isTypeSupported(t));
}

function describeCameraError(e: unknown): string {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError")
    return "Camera access was blocked. Allow the camera for this page in the address bar, then choose Record with webcam again.";
  if (name === "NotFoundError") return "No camera was found on this device.";
  if (name === "NotReadableError") return "Another app is using the camera. Close it and try again.";
  return "The camera could not start.";
}

type Phase = "starting" | "ready" | "countdown" | "recording";

export function WebcamCapture({ onCapture }: { onCapture: (clip: File) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const timersRef = useRef<number[]>([]);
  const [phase, setPhase] = useState<Phase>("starting");
  const [count, setCount] = useState(COUNTDOWN_FROM);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const clearTimers = () => {
    timersRef.current.forEach((t) => window.clearInterval(t));
    timersRef.current = [];
  };

  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        setError(
          "The camera only works on a secure page. Open Ramz at http://localhost:8000 on the computer that runs it, or upload a clip instead.",
        );
        return;
      }
      try {
        // audio: false, so a webcam clip has no sound track at all, as the project requires.
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => undefined);
        }
        setPhase("ready");
      } catch (e) {
        if (!cancelled) setError(describeCameraError(e));
      }
    })();
    return () => {
      cancelled = true;
      clearTimers();
      const rec = recorderRef.current;
      if (rec && rec.state === "recording") {
        rec.onstop = null; // leaving the page: discard, do not hand a clip to a page that is gone
        rec.stop();
      }
      streamRef.current?.getTracks().forEach((t) => t.stop()); // turn the camera light off
    };
  }, []);

  const startRecording = () => {
    const stream = streamRef.current;
    if (!stream) return;
    const mimeType = pickMimeType();
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = () => {
      clearTimers();
      const type = (recorder.mimeType || mimeType || "video/webm").split(";")[0];
      const ext = type.includes("mp4") ? "mp4" : "webm";
      onCapture(new File(chunks, `webcam-${Date.now()}.${ext}`, { type }));
    };
    recorderRef.current = recorder;
    recorder.start();
    setElapsed(0);
    setPhase("recording");
    const began = performance.now();
    timersRef.current.push(
      window.setInterval(() => {
        const s = (performance.now() - began) / 1000;
        setElapsed(s);
        if (s >= MAX_RECORD_S && recorder.state === "recording") recorder.stop();
      }, 100),
    );
  };

  const begin = () => {
    setPhase("countdown");
    setCount(COUNTDOWN_FROM);
    let n = COUNTDOWN_FROM;
    const timer = window.setInterval(() => {
      n -= 1;
      if (n <= 0) {
        window.clearInterval(timer);
        startRecording();
      } else {
        setCount(n);
      }
    }, 1000);
    timersRef.current.push(timer);
  };

  const stop = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  };

  if (error) {
    return (
      <div role="alert" className={noticeError}>
        <p className="font-semibold">The camera isn't available</p>
        <p>{error}</p>
      </div>
    );
  }

  return (
    <div>
      <Viewfinder reading={phase === "recording"}>
        <div className="relative aspect-video overflow-hidden rounded-2xl bg-ink">
          {/* Mirrored like a mirror so it feels natural; the recorded clip is not mirrored. */}
          <video ref={videoRef} muted playsInline className="size-full object-cover [transform:scaleX(-1)]" />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-1/2 top-1/2 h-[82%] -translate-x-1/2 -translate-y-1/2 aspect-[3/4] rounded-[50%] border-2 border-dashed border-frame/70"
          />
          {phase === "countdown" && (
            <div
              className="absolute inset-0 grid place-items-center bg-ink/40 text-8xl font-semibold text-frame"
              aria-live="assertive"
            >
              {count}
            </div>
          )}
          {phase === "recording" && (
            <p className="absolute left-3 top-3 rounded-full bg-ink/80 px-3 py-1 text-sm font-semibold text-frame">
              Recording {elapsed.toFixed(1)} s
            </p>
          )}
        </div>
      </Viewfinder>

      <p className="mt-3 text-muted">
        {phase === "starting" && "Starting the camera…"}
        {phase === "ready" && "Fit your face inside the oval, about 50 to 70 cm from the camera. Keep your mouth closed for a moment, then say one phrase."}
        {phase === "countdown" && "Get ready. Recording starts in a moment."}
        {phase === "recording" && `Say the phrase, then stop. Recording ends by itself after ${MAX_RECORD_S} seconds.`}
      </p>
      <p className="text-muted">Sound is not recorded.</p>

      <div className="mt-4">
        {(phase === "starting" || phase === "ready") && (
          <button
            type="button"
            onClick={begin}
            disabled={phase === "starting"}
            className={btnPrimary}
          >
            Start recording
          </button>
        )}
        {phase === "recording" && (
          <button
            type="button"
            onClick={stop}
            disabled={elapsed < MIN_RECORD_S}
            className={btnPrimary}
          >
            Stop recording
          </button>
        )}
      </div>
    </div>
  );
}
