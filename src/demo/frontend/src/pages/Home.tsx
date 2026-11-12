import { Urdu } from "../components/Urdu";
import { Viewfinder } from "../components/Viewfinder";
import { usePageTitle } from "../hooks";
import { btnPrimary, btnSecondary, card } from "../ui";

// Each use case gets its own pastel, so the four read as four separate ideas at a glance.
const USE_CASES = [
  {
    title: "Noisy places",
    tint: "bg-sky",
    body: "Workshops, traffic and crowded wards drown out speech, but a camera can still see the mouth. Lip reading gives a system a second way to understand a short command.",
  },
  {
    title: "Commands without sound",
    tint: "bg-mint",
    body: "In a library, a quiet office or beside someone asleep, nobody wants to say a command out loud. Mouthing it to a camera works instead.",
  },
  {
    title: "A gap in Urdu research",
    tint: "bg-lilac",
    body: "Published Urdu lip-reading work covers letters, digits and a small set of ten words and ten phrases. Ramz studies everyday commands from many speakers, and tests on speakers the model has never seen.",
  },
  {
    title: "Reviewing recordings",
    tint: "bg-peach",
    body: "When a recording has no usable sound, an investigator can use lip reading to suggest what was said, then check it by eye. Ramz is meant for this kind of human-checked review of lawful, front-facing footage. It is not built for covert or distant video.",
  },
];

const STEPS = [
  {
    title: "Capture a clip",
    tint: "bg-lilac",
    body: "One speaker faces the camera from about 50 to 70 cm, in even light, and says one phrase. Any sound in the file is ignored.",
  },
  {
    title: "Find and crop the mouth",
    tint: "bg-mint",
    body: "Ramz finds the face, lines it up using the eyes, and cuts out the mouth. Each frame becomes a 96 by 96 grayscale image, at 25 frames per second.",
  },
  {
    title: "Pick the phrase",
    tint: "bg-blush",
    body: "A model scores the phrases in the fixed list. A phrase grammar only allows valid commands, so the answer is always a real phrase from the list. Ramz shows the most likely one.",
  },
];

export function Home() {
  usePageTitle("Ramz: Urdu lip reading");
  return (
    <>
      <section className="grid items-center gap-12 lg:grid-cols-[1.25fr_1fr]">
        <div>
          <h1 className="max-w-[18ch] text-4xl font-semibold leading-[1.15] md:text-6xl md:leading-[1.15]">
            Ramz reads <span className="rounded-xl bg-butter px-2 box-decoration-clone">Urdu commands</span> from silent
            video
          </h1>
          <p className="mt-6 max-w-[56ch] text-xl text-muted">
            Record or upload a short clip of a speaker facing the camera. Ramz ignores the sound, looks only at the
            mouth, and shows the Urdu phrase it thinks was said.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#/demo" className={`text-lg ${btnPrimary}`}>
              Try the demo
            </a>
            <a href="#/phrases" className={`text-lg ${btnSecondary}`}>
              See the phrases
            </a>
          </div>
        </div>

        <figure className="text-center">
          <div className="rounded-[2rem] bg-linear-to-br from-lilac via-blush to-peach p-6 shadow-lg shadow-grape/10 md:p-8">
            <Viewfinder className="px-6 py-6">
              {/* Nastaliq line boxes are tall. The em margins pull the glyph to the middle of the frame. */}
              <Urdu className="-mt-[0.7em] mb-[0.4em] block text-[6.5rem] md:text-[9rem]">رمز</Urdu>
            </Viewfinder>
          </div>
          <figcaption className="mt-4 text-muted">Ramz means cipher: a sign that carries a hidden meaning.</figcaption>
        </figure>
      </section>

      <section className="mt-24" aria-labelledby="why-heading">
        <h2 id="why-heading" className="text-3xl font-semibold">
          Why it matters
        </h2>
        <p className="mt-3 max-w-[60ch] text-muted">
          Speech is not always heard, but it is often seen. Four places where reading it from video helps.
        </p>
        <dl className="mt-8 grid gap-5 md:grid-cols-2">
          {USE_CASES.map((u) => (
            <div key={u.title} className={`rounded-3xl p-6 md:p-8 ${u.tint}`}>
              <dt className="text-xl font-semibold">{u.title}</dt>
              <dd className="mt-2 max-w-[60ch]">{u.body}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="mt-24" aria-labelledby="how-heading">
        <h2 id="how-heading" className="text-3xl font-semibold">
          How it works
        </h2>
        <ol className="mt-8 grid gap-5 md:grid-cols-3">
          {STEPS.map((s, i) => (
            <li key={s.title} className={card}>
              <span
                aria-hidden="true"
                className={`grid size-12 place-items-center rounded-full text-2xl font-semibold ${s.tint}`}
              >
                {i + 1}
              </span>
              <h3 className="mt-4 text-xl font-semibold">{s.title}</h3>
              <p className="mt-2">{s.body}</p>
            </li>
          ))}
        </ol>
        <p className="mt-5 rounded-2xl bg-butter px-6 py-4 text-center md:px-8">
          Ramz is a research prototype for a fixed list of everyday commands. It is not speech-to-text for open
          conversation.
        </p>
      </section>
    </>
  );
}
