import { usePageTitle } from "../hooks";

// Scope text mirrors the project proposal (F26-121), section 3. Keep the two in step.
const IN_SCOPE = [
  "Silent, front-facing video of one cooperative speaker, with the mouth in view.",
  "A fixed list of common Urdu commands and short everyday phrases.",
  "Urdu script as the answer, with Roman Urdu and a confidence score beside it.",
  "Clips uploaded from a file and, where the browser allows it, recorded with the webcam.",
];

const OUT_OF_SCOPE = [
  "Open-vocabulary Urdu speech-to-text, or recognising natural conversation.",
  "Video from far away, from the side, covert footage, or uncontrolled recordings.",
  "Surveillance, or any clinically validated assistive use.",
  "Every Urdu dialect and every phoneme.",
  "Guaranteed real-time performance outside controlled conditions.",
];

const TEAM = ["Muhammad Abdullah", "Rabail Fatima", "Mahnoor Rauf"];

function Bullets({ items }: { items: string[] }) {
  return (
    <ul className="mt-3 max-w-[64ch] list-disc space-y-2 pl-6">
      {items.map((i) => (
        <li key={i}>{i}</li>
      ))}
    </ul>
  );
}

export function About() {
  usePageTitle("About Ramz");
  return (
    <>
      <h1 className="text-4xl font-semibold md:text-5xl">About Ramz</h1>
      <p className="mt-4 max-w-[64ch] text-xl text-muted">
        Ramz is a language-aware, speaker-independent visual speech recognition system for common Urdu phrases. It is
        a controlled research prototype, not a finished product.
      </p>

      <div className="mt-12 grid gap-5 md:grid-cols-2">
        <section aria-labelledby="in-heading" className="rounded-3xl bg-mint p-6 md:p-8">
          <h2 id="in-heading" className="text-2xl font-semibold">What Ramz does</h2>
          <Bullets items={IN_SCOPE} />
        </section>
        <section aria-labelledby="out-heading" className="rounded-3xl bg-blush p-6 md:p-8">
          <h2 id="out-heading" className="text-2xl font-semibold">What Ramz does not do</h2>
          <Bullets items={OUT_OF_SCOPE} />
        </section>
      </div>

      <section className="mt-5 rounded-3xl bg-sky p-6 md:p-8" aria-labelledby="privacy-heading">
        <h2 id="privacy-heading" className="text-2xl font-semibold">Your clips</h2>
        <p className="mt-3 max-w-[64ch]">
          A clip is read for one request and deleted when Ramz is done. Nothing is saved, and the sound in a file is
          never used. The webcam records without sound.
        </p>
      </section>

      <section className="mt-12" aria-labelledby="project-heading">
        <h2 id="project-heading" className="text-2xl font-semibold">The project</h2>
        <dl className="mt-4 grid max-w-3xl overflow-hidden rounded-3xl bg-frame px-6 py-2 shadow-lg shadow-grape/10 ring-1 ring-lilac md:grid-cols-[11rem_1fr]">
          {(
            [
              ["Title", "Ramz: Language-Aware, Speaker-Independent Visual Speech Recognition for Common Urdu Phrases"],
              ["Project ID", "F26-121"],
              ["School", "FAST School of Computing, National University of Computer and Emerging Sciences, Lahore"],
              ["Supervisor", "Mr. Muhammad Kamran"],
              ["Team", TEAM.join(", ")],
            ] as const
          ).map(([term, value]) => (
            <div key={term} className="contents [&:last-child>*]:border-b-0">
              <dt className="border-b border-lilac pt-3 font-semibold md:pb-3">{term}</dt>
              <dd className="border-b border-lilac pb-3 md:pt-3">{value}</dd>
            </div>
          ))}
        </dl>
      </section>
    </>
  );
}
