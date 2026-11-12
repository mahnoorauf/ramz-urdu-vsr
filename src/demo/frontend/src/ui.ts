// The shared look: one place for the shapes that repeat on every page (buttons, cards, notices),
// so Home, Demo and the rest always speak the same visual language.
// Colours come from the @theme block in styles.css; each pastel only ever sits behind ink or muted text.

const press = "transition-colors motion-reduce:transition-none disabled:opacity-50";

/** The one strong call to action on a screen. */
export const btnPrimary = `inline-block rounded-full bg-grape px-6 py-3 font-semibold text-frame not-disabled:hover:bg-ink ${press}`;

/** Everything else you can press. */
export const btnSecondary = `inline-block rounded-full border-2 border-grape bg-frame/60 px-6 py-3 font-semibold text-grape not-disabled:hover:bg-lilac ${press}`;

/** A raised white panel with a soft lilac edge. */
export const card = "rounded-3xl bg-frame p-6 shadow-lg shadow-grape/10 ring-1 ring-lilac md:p-8";

/** Good-to-know messages, such as Demo mode and the sample-result tag. */
export const noticeWarn = "rounded-2xl bg-butter px-5 py-4 ring-1 ring-ink/15";

/** Something went wrong. Always paired with words, never colour alone. */
export const noticeError = "rounded-2xl bg-blush px-5 py-4 ring-1 ring-bloom/50";
