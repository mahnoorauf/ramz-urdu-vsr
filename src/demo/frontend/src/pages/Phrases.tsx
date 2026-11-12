import { useMemo, useState } from "react";
import { getPhrases } from "../api";
import { Urdu } from "../components/Urdu";
import { useLoad, usePageTitle } from "../hooks";
import { noticeError } from "../ui";

export function Phrases() {
  usePageTitle("Phrases Ramz knows");
  const { data, error, loading } = useLoad(getPhrases);
  const [query, setQuery] = useState("");

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!data) return [];
    return data.phrases.filter((p) => !q || `${p.urdu} ${p.roman} ${p.english}`.toLowerCase().includes(q));
  }, [data, query]);

  return (
    <>
      <h1 className="text-4xl font-semibold md:text-5xl">Phrases Ramz knows</h1>

      {loading && <p className="mt-4 text-muted">Loading the phrase list…</p>}

      {error && (
        <div role="alert" className={`mt-6 max-w-3xl ${noticeError}`}>
          <p className="font-semibold">The phrase list isn't available</p>
          <p>{error.message}</p>
        </div>
      )}

      {data && (
        <>
          <p className="mt-4 max-w-[64ch] text-xl text-muted">
            Ramz only chooses from a fixed list. {data.counts.recorded_phrases} phrases have been recorded so far. The
            phrase grammar allows {data.counts.grammar_phrases} in all, built from {data.counts.words_grammar} words;
            the other {data.counts.grammar_phrases - data.counts.recorded_phrases} have not been recorded yet.
          </p>

          <div className="mt-8 max-w-md">
            <label htmlFor="filter" className="block font-semibold">
              Filter phrases
            </label>
            <input
              id="filter"
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Type Urdu, Roman Urdu or English"
              className="mt-1 w-full rounded-full border-2 border-grape/50 bg-frame px-5 py-2 placeholder:text-muted focus:border-grape"
            />
          </div>

          <p className="mt-4 text-muted" aria-live="polite">
            Showing {rows.length} of {data.phrases.length}.
          </p>

          {rows.length === 0 ? (
            <p className="mt-6 max-w-md rounded-2xl bg-butter px-5 py-4">
              No phrase matches “{query}”. Try a shorter word.
            </p>
          ) : (
            <div className="mt-2 overflow-x-auto rounded-3xl bg-frame shadow-lg shadow-grape/10 ring-1 ring-lilac">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="bg-lilac">
                    <th scope="col" className="px-5 py-3 font-semibold">Urdu</th>
                    <th scope="col" className="px-5 py-3 font-semibold">Roman Urdu</th>
                    <th scope="col" className="px-5 py-3 font-semibold">English</th>
                    <th scope="col" className="hidden px-5 py-3 text-right font-semibold md:table-cell">Words</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((p) => (
                    <tr key={p.id} className="align-middle transition-colors even:bg-mist hover:bg-mint/60 motion-reduce:transition-none">
                      <td className="px-5 py-1 text-left">
                        <Urdu className="text-2xl">{p.urdu}</Urdu>
                      </td>
                      <td className="px-5 py-2 font-semibold">{p.roman}</td>
                      <td className="px-5 py-2 text-muted">{p.english}</td>
                      <td className="hidden px-5 py-2 text-right text-muted md:table-cell">{p.word_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </>
  );
}
