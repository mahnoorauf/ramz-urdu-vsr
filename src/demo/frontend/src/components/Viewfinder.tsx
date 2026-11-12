import type { ReactNode } from "react";

// Four corner brackets: the shape of the box Ramz crops around the mouth. It frames the hero word,
// the clip preview and the recognised phrase, so one motif ties the whole page together.
// While Ramz is reading a clip the brackets breathe; that is the only idle motion on the page.
// Each bracket is rounded on its outer corner, to match the soft shapes around it.
const corner = "pointer-events-none absolute size-7 border-bloom";

export function Viewfinder({
  children,
  reading = false,
  className = "",
}: {
  children: ReactNode;
  reading?: boolean;
  className?: string;
}) {
  const pulse = reading ? "brackets-breathe" : "";
  return (
    <div className={`relative p-4 ${className}`}>
      <span aria-hidden="true" className={`${corner} left-0 top-0 rounded-tl-xl border-l-3 border-t-3 ${pulse}`} />
      <span aria-hidden="true" className={`${corner} right-0 top-0 rounded-tr-xl border-r-3 border-t-3 ${pulse}`} />
      <span aria-hidden="true" className={`${corner} bottom-0 left-0 rounded-bl-xl border-b-3 border-l-3 ${pulse}`} />
      <span aria-hidden="true" className={`${corner} bottom-0 right-0 rounded-br-xl border-b-3 border-r-3 ${pulse}`} />
      {children}
    </div>
  );
}
