// Talks to the FastAPI backend in src/demo/backend. Response shapes mirror server.py.

export interface Limits {
  min_duration_s: number;
  max_duration_s: number;
  max_upload_mb: number;
  extensions: string[];
}
export interface Health {
  status: "ok";
  mode: string; // "mock" until the real model is connected, then "model"
  duration_check: boolean;
  limits: Limits;
}
export interface Phrase {
  id: string;
  urdu: string;
  roman: string;
  english: string;
  word_count: number;
}
export interface PhraseCounts {
  recorded_phrases: number;
  grammar_phrases: number;
  words_recorded: number;
  words_grammar: number;
}
export interface PhrasesResponse {
  phrases: Phrase[];
  counts: PhraseCounts;
}
export interface PredictResult {
  status: "ok";
  mode: string;
  phrase_id: string;
  phrase_urdu: string;
  phrase_roman: string;
  phrase_english: string;
  confidence: number | null;
  mouth_preview_url: string | null; // data: URL of a short mp4 of the mouth crop, when the model returns one
  processing_ms: number;
  duration_s: number | null;
}

export class ApiRequestError extends Error {
  code: string;
  constructor(code: string, message: string) {
    super(message);
    this.code = code;
  }
}

interface ErrorBody {
  status?: string;
  code?: string;
  message?: string;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiRequestError(
      "NETWORK",
      "Can't reach the Ramz server. Check that the backend is running, then try again.",
    );
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* not JSON: handled below */
  }
  const err = (body ?? {}) as ErrorBody;
  if (!res.ok || err.status === "error") {
    throw new ApiRequestError(err.code ?? "INTERNAL", err.message ?? "Something went wrong on the server.");
  }
  return body as T;
}

export const getHealth = () => request<Health>("/api/health");
export const getPhrases = () => request<PhrasesResponse>("/api/phrases");

export function predict(clip: File, signal?: AbortSignal) {
  const form = new FormData();
  form.append("video", clip, clip.name);
  return request<PredictResult>("/api/predict", { method: "POST", body: form, signal });
}
