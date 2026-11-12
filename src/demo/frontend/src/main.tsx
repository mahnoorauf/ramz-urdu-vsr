import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
// Fonts ship inside the build, so the page looks right with no internet (the lab network on demo day).
import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource/noto-nastaliq-urdu/400.css";
import "./styles.css";
import App from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
