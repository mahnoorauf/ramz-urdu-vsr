import { useEffect, useState } from "react";
import { ApiRequestError } from "./api";

// ----------------------------------------------------------------------------- routing
// Hash routes (#/demo) need no server setup, so the built page works from the FastAPI server,
// from a plain static folder, or from a USB stick on demo day.
export type Route = "home" | "demo" | "phrases" | "about";
const ROUTES: Route[] = ["home", "demo", "phrases", "about"];

function parseHash(hash: string): Route {
  const name = hash.replace(/^#\/?/, "").split("?")[0];
  return ROUTES.find((r) => r === name) ?? "home";
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export const hrefFor = (r: Route) => (r === "home" ? "#/" : `#/${r}`);

// ----------------------------------------------------------------------------- data loading
export interface Loaded<T> {
  data?: T;
  error?: ApiRequestError;
  loading: boolean;
}

export function useLoad<T>(load: () => Promise<T>): Loaded<T> {
  const [state, setState] = useState<Loaded<T>>({ loading: true });
  useEffect(() => {
    let alive = true;
    load().then(
      (data) => alive && setState({ data, loading: false }),
      (e) =>
        alive &&
        setState({
          error: e instanceof ApiRequestError ? e : new ApiRequestError("INTERNAL", "Something went wrong."),
          loading: false,
        }),
    );
    return () => {
      alive = false;
    };
    // load is a stable module-level function in every caller
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return state;
}

export function usePageTitle(title: string) {
  useEffect(() => {
    document.title = title;
  }, [title]);
}
