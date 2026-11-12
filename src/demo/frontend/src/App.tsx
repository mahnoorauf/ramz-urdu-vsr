import { useEffect, useRef } from "react";
import { Urdu } from "./components/Urdu";
import { Route, hrefFor, useRoute } from "./hooks";
import { About } from "./pages/About";
import { Demo } from "./pages/Demo";
import { Home } from "./pages/Home";
import { Phrases } from "./pages/Phrases";

const NAV: [Route, string][] = [
  ["home", "Home"],
  ["demo", "Demo"],
  ["phrases", "Phrases"],
  ["about", "About"],
];

export default function App() {
  const route = useRoute();
  const mainRef = useRef<HTMLElement>(null);
  const firstRender = useRef(true);

  // A new page starts at the top and moves keyboard focus into the content.
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    window.scrollTo(0, 0);
    mainRef.current?.focus({ preventScroll: true });
  }, [route]);

  return (
    <>
      <a
        href="#/"
        onClick={(e) => {
          e.preventDefault();
          mainRef.current?.focus();
        }}
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:rounded-full focus:bg-ink focus:px-4 focus:py-2 focus:text-frame"
      >
        Skip to content
      </a>

      <header className="border-b border-lilac bg-frame/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 gap-y-1 px-4 py-2 md:px-8">
          <a href="#/" className="flex items-center gap-3 text-2xl font-semibold">
            <span>Ramz</span>
            <Urdu className="text-3xl leading-[1.5]! text-grape">رمز</Urdu>
          </a>
          <nav aria-label="Main">
            <ul className="flex flex-wrap gap-1">
              {NAV.map(([r, label]) => (
                <li key={r}>
                  <a
                    href={hrefFor(r)}
                    aria-current={route === r ? "page" : undefined}
                    className={`inline-block rounded-full px-4 py-2 font-semibold transition-colors motion-reduce:transition-none ${
                      route === r ? "bg-lilac text-ink" : "text-muted hover:bg-lilac/60 hover:text-ink"
                    }`}
                  >
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main ref={mainRef} tabIndex={-1} className="mx-auto max-w-6xl px-4 py-12 outline-none md:px-8 md:py-16">
        {route === "home" && <Home />}
        {route === "demo" && <Demo />}
        {route === "phrases" && <Phrases />}
        {route === "about" && <About />}
      </main>

      <footer className="border-t border-lilac bg-lilac/50">
        <p className="mx-auto max-w-6xl px-4 py-6 text-muted md:px-8">
          Ramz is a research prototype. FAST School of Computing, FAST-NUCES Lahore. Project F26-121.
        </p>
      </footer>
    </>
  );
}
