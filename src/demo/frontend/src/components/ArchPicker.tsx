import type { Arch, ArchId } from "../api";
import { btnSecondary } from "../ui";

// Plain-words description of each architecture, and what the 5-fold test measured for it on speakers it had
// never seen (testing-phase report). These are measured results, not a promise for a new recording.
const INFO: Record<ArchId, { title: string; how: string; tested: string }> = {
  A: { title: "Encoder + SVM", how: "A pretrained lip-reading encoder, then a simple classifier.", tested: "83%" },
  B: { title: "Encoder + BiGRU", how: "The same encoder, then a small network that follows the clip over time.", tested: "85%" },
  C: { title: "Lip landmarks + TCN", how: "Only the outline of the lips, no pretrained encoder.", tested: "15%" },
};

export function ArchPicker({
  archs,
  chosen,
  busy,
  onChoose,
}: {
  archs: Arch[];
  chosen?: ArchId;
  busy: boolean;
  onChoose: (arch: ArchId) => void;
}) {
  return (
    <div className="mt-6 text-left">
      <h3 className="text-xl font-semibold">Through which model would you like this clip read?</h3>
      <ul className="mt-3 grid gap-3">
        {archs.map((a) => {
          const info = INFO[a.id];
          const on = chosen === a.id;
          return (
            <li key={a.id}>
              <button
                type="button"
                onClick={() => onChoose(a.id)}
                disabled={busy}
                aria-pressed={on}
                className={`${btnSecondary} block! w-full rounded-2xl! px-5! py-3! text-left ${on ? "bg-lilac! ring-2 ring-grape" : ""}`}
              >
                <span className="block text-lg font-semibold">
                  {a.id}. {info.title}
                </span>
                <span className="mt-1 block text-sm font-normal text-ink">{info.how}</span>
                <span className="block text-sm font-normal text-muted">
                  Tested on speakers it had not seen: about {info.tested} correct (30 phrases, chance is 3%).
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
