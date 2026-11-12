import { noticeWarn } from "../ui";

// Shown whenever the backend is running its sample predictor. It exists so nobody, in a demo,
// a screenshot or a report, can mistake a sample phrase for a real recognition result.
export function ModeNotice({ mode }: { mode: string | undefined }) {
  if (mode !== "mock") return null;
  return (
    <div role="status" className={noticeWarn}>
      <p className="font-semibold">Demo mode</p>
      <p>
        The recognition model isn't connected yet. Ramz shows a sample phrase chosen from the contents of your
        file. It is not a reading of the lips.
      </p>
    </div>
  );
}
