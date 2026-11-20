import { useEffect, useRef, useState } from "react";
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

// The two videos live in public/, so Vite copies them to the build as-is.
// BASE_URL keeps the paths right wherever the built page is served from.
const asset = (name: string) => `${import.meta.env.BASE_URL}${name}`;

// Both videos are silent. Each comes with the same story in words, for anyone who cannot or would rather not watch.
const VIDEOS = [
  {
    id: "use",
    label: "How to use Ramz",
    src: asset("ramz-how-to-use.mp4"),
    poster: asset("ramz-how-to-use-poster.jpg"),
    aria: "Video showing how to use the Ramz demo page: add a clip, read it, and see the phrase",
    intro:
      "A 1-minute recording of the real demo page, ending in a preview of the result Ramz will show. The clip is a cartoon character, so no real person is on screen.",
    note: (
      <>
        <b>What is real here:</b> the page, the clicks, the upload and the error message are the actual Ramz demo. The
        phrase in the result is a <b>preview</b> of what we expect the trained model to show for this clip, and the
        confidence is an example. The model is not connected yet, so this is not a model result.
      </>
    ),
    transcript: [
      "Open Ramz and choose Try the demo.",
      "Add a clip: upload a file, or record one with your webcam. Use one speaker facing the camera, saying one phrase.",
      "The clip plays without sound, so you can check it is the right one.",
      "Press Read this clip.",
      "Ramz shows the Urdu phrase with Roman Urdu, English and a confidence score. In the video this is a preview of the expected result, with an example confidence. The trained model is not connected yet.",
      "The Phrases page lists every phrase Ramz knows, with a search box.",
      "If a file can't be used, Ramz says why and what to do. Your clip is read for this request only, then deleted. Nothing is saved.",
    ],
  },
  {
    id: "inside",
    label: "How it works inside",
    src: asset("ramz-pipeline-demo.mp4"),
    poster: asset("ramz-pipeline-demo-poster.jpg"),
    aria: "Video showing the steps Ramz takes inside: find the face, cut out the mouth, check the quality, pick the phrase",
    intro:
      "A 42-second walk through the steps, using one example clip. The speaker is a cartoon character, so no real person is on screen.",
    note: (
      <>
        <b>What is real here:</b> steps 1 to 4 are the actual output of the Ramz preprocessing code on this clip. Step 5
        is an illustration. The trained model is not connected yet, so the video does not show a model reading the lips.
      </>
    ),
    transcript: [
      "Capture a clip. One speaker faces the camera and says one phrase. Ramz keeps the pictures only, and ignores the sound in the file.",
      "Find the face. In every frame Ramz finds 478 points on the face. The outer corners of the eyes work like a spirit level, so each picture stays upright and the same size.",
      "Cut out the mouth. Ramz levels the face with the eye line and cuts a square around the mouth. Only this small 96 by 96 grayscale crop goes on to the model, not the background and not the subtitle.",
      "Check the quality. The clip is measured against the limits Ramz was set up with: one face, the mouth inside the picture, enough light, sharp enough, and a sensible length. If a clip fails, Ramz keeps a note saying why.",
      "Pick the phrase. A model scores the phrases in the fixed list and a phrase grammar keeps only valid commands. This last step is an illustration: the trained model is not connected to the demo yet.",
    ],
  },
] as const;

function SeeItWork() {
  const [index, setIndex] = useState(0);
  const v = VIDEOS[index];
  return (
    <section className="mt-24" aria-labelledby="see-heading">
      <h2 id="see-heading" className="text-3xl font-semibold">
        See it work
      </h2>
      <p className="mt-3 max-w-[60ch] text-muted">{v.intro}</p>

      <div role="group" aria-label="Choose a video" className="mt-6 flex flex-wrap gap-2">
        {VIDEOS.map((item, i) => (
          <button
            key={item.id}
            type="button"
            aria-pressed={index === i}
            onClick={() => setIndex(i)}
            className={`rounded-full border-2 border-grape px-4 py-2 font-semibold transition-colors motion-reduce:transition-none ${
              index === i ? "bg-grape text-frame" : "bg-frame/60 text-grape hover:bg-lilac"
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="mt-5 rounded-[2rem] bg-linear-to-br from-lilac via-blush to-peach p-3 shadow-lg shadow-grape/10 md:p-5">
        {/* key remounts the player, so switching videos never keeps the old one playing */}
        <video
          key={v.id}
          controls
          playsInline
          preload="metadata"
          poster={v.poster}
          aria-label={v.aria}
          aria-describedby="see-note"
          className="aspect-video w-full rounded-2xl bg-ink"
        >
          <source src={v.src} type="video/mp4" />
          Your browser can't play this video. The steps are written out below.
        </video>
      </div>

      <p id="see-note" className="mt-4 rounded-2xl bg-butter px-6 py-4 md:px-8">
        {v.note}
      </p>

      <details key={`${v.id}-text`} className="mt-4 rounded-2xl bg-frame px-6 py-4 ring-1 ring-lilac md:px-8">
        <summary className="cursor-pointer font-semibold text-grape">Read the video as text</summary>
        <ol className="mt-4 list-decimal space-y-3 pl-6 marker:font-semibold marker:text-grape">
          {v.transcript.map((line) => (
            <li key={line} className="max-w-[70ch]">
              {line}
            </li>
          ))}
        </ol>
      </details>
    </section>
  );
}

// A small silent loop at the top of the landing page, so the first thing a visitor sees is the product being used.
function HeroVideo() {
  const ref = useRef<HTMLVideoElement>(null);
  // Autoplay is motion the visitor did not ask for, so it is skipped when their system asks to reduce motion.
  const [autoplay] = useState(
    () => typeof window.matchMedia !== "function" || !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const video = ref.current;
    if (!video || !autoplay) return;
    video.muted = true; // browsers only allow autoplay for muted video, and this one has no sound anyway
    video.play().catch(() => undefined); // if the browser still refuses, the poster and the controls are there
  }, [autoplay]);
  return (
    <figure className="mt-8 max-w-md">
      <div className="rounded-3xl bg-linear-to-br from-lilac via-blush to-peach p-2 shadow-md shadow-grape/10">
        <video
          ref={ref}
          autoPlay={autoplay}
          muted
          loop
          playsInline
          controls
          preload="auto"
          poster={asset("ramz-how-to-use-poster.jpg")}
          aria-label="Silent tour of the Ramz demo page: add a clip, read it, and see the phrase"
          className="aspect-video w-full rounded-2xl bg-ink"
        >
          <source src={asset("ramz-how-to-use.mp4")} type="video/mp4" />
        </video>
      </div>
      <figcaption className="mt-2 text-sm text-muted">A one-minute tour of the demo. Use full screen to see it bigger.</figcaption>
    </figure>
  );
}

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
          <HeroVideo />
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

      <SeeItWork />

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
