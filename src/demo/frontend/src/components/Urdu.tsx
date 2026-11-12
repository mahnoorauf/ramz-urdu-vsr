import type { ReactNode } from "react";

// Urdu text must be marked up as Urdu and right to left, or punctuation and mixed text render wrongly.
export function Urdu({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <span lang="ur" dir="rtl" className={`urdu font-normal ${className}`}>
      {children}
    </span>
  );
}
