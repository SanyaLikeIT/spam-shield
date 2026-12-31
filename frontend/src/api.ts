import Papa from "papaparse";

export type Task = "sms" | "email" | "toxicity";
export type Language = "en" | "es" | "de";
export type Device = "cpu" | "cuda";
export type Method = "linear" | "shap" | "lime" | "masking";
export type Label = "spam" | "ham" | "toxic" | "non_toxic";
export type Choice = { task: Task; model: string; device: Device };
export type Settings = Choice & { language: Language };
export interface Model {
  name: string;
  task: Task;
  family: string;
  version: string;
  languages: Language[];
  available_devices: Device[];
  research_only: Device[];
  explanations: Method[];
  limit: number;
}
export interface Prediction extends Choice {
  label: Label;
  decision: "pass" | "review" | "flag";
  score: number;
  version: string;
  language: Language;
  policy_version: string;
  research_only: boolean;
  explanations: Method[];
}
export interface Result {
  predictions: Prediction[];
  elapsed_ms: number;
}
export interface Explanation {
  prediction: Prediction;
  method: Method;
  elapsed_ms: number;
  attribution: {
    effects: (number | { block: string; column: number; value: number })[];
    positions?: number[];
    spans?: [number, number][];
  };
}
export type Action = "accept" | "correct" | "skip";
export type Operation =
  | { action: "undo" | "reset" }
  | { action: "accept" | "skip"; row_id: string }
  | { action: "correct"; row_id: string; label: Label };
export interface Row {
  row_id: string;
  row_number: number;
  prediction: Prediction;
  action: Action | null;
  reviewed_label: Label | null;
}
export interface State {
  rows: Row[];
  pending: string[];
  can_undo: boolean;
}
export interface Imported {
  session: string;
  state: State;
  elapsed_ms: number;
}

const reasons: Record<string, string> = {
  busy: "Another request is running. Please retry in a moment.",
  model_unavailable:
    "Model unavailable. Check the registry and device, then refresh.",
  inference_timeout: "Prediction timed out. Try a smaller batch.",
  storage_unavailable:
    "PostgreSQL is unavailable. Your review stays in this session.",
  session_expired:
    "This review session expired. Clear it to start a new import.",
  unsupported_request: "Check the message, language and model selection.",
  session_capacity:
    "The server has reached its session limit. Close an earlier review.",
  file_too_large: "Choose a CSV file up to 1 MiB.",
  invalid_action: "The review changed. Refresh the queue before continuing.",
};
export class UIError extends Error {
  constructor(
    message: string,
    readonly code?: string,
  ) {
    super(message);
  }
}
export function errorText(error: unknown) {
  return error instanceof UIError
    ? error.message
    : "Cannot reach the local API. Check the server and retry.";
}

const api = "http://127.0.0.1:8000";
export async function request(path: string, init: RequestInit = {}) {
  const timeout = AbortSignal.timeout(130000);
  let response: Response;
  try {
    response = await fetch(api + path, {
      ...init,
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      signal: timeout,
    });
  } catch (error) {
    if (timeout.aborted)
      throw new UIError("The local API did not respond in time.");
    throw error;
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new UIError(
      reasons[body.error] ??
        "The request failed. Check your input and try again.",
      typeof body.error === "string" ? body.error : undefined,
    );
  }
  return response;
}
export async function json<T>(path: string, init?: RequestInit): Promise<T> {
  return (await request(path, init)).json();
}
export function post<T>(
  path: string,
  body: unknown,
  headers: Record<string, string> = {},
) {
  return json<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
  });
}
export function choice({ task, model, device }: Settings): Choice {
  return { task, model, device };
}
export async function analyze(
  settings: Settings,
  text: string,
  extra: Choice[],
): Promise<Result> {
  const message = { text, language: settings.language };
  const primary = choice(settings);
  if (extra.length)
    return post<Result>("/compare", { message, choices: [primary, ...extra] });
  const result = await post<{ prediction: Prediction; elapsed_ms: number }>(
    "/predict",
    { ...primary, message },
  );
  return { predictions: [result.prediction], elapsed_ms: result.elapsed_ms };
}
export const sessionHeaders = (session: string) => ({
  "X-Review-Session": session,
});
export async function download(
  session: string,
  name: "scores.csv" | "decisions.csv",
) {
  const response = await request("/review/export/" + name, {
    headers: sessionHeaders(session),
  });
  const href = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}
export const messageValid = (s: string) =>
  Boolean(s.trim()) && !s.includes("\0") && Array.from(s).length <= 16384;
export function parseCSV(bytes: ArrayBuffer): string[] {
  if (bytes.byteLength > 1048576) throw new UIError(reasons.file_too_large!);
  let data: string;
  try {
    data = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new UIError("Save the CSV as UTF-8.");
  }
  const parsed = Papa.parse<string[]>(data, { delimiter: ",", preview: 1002 });
  const header = parsed.data.shift();
  if (
    !header ||
    !["text", "text,id", "id,text"].includes(header.join(",")) ||
    !header.includes("text") ||
    header.length > 2
  )
    throw new UIError("Use a text column and optionally an id column.");
  const rows = parsed.data;
  if (rows.at(-1)?.length === 1 && rows.at(-1)?.[0] === "") rows.pop();
  if (
    parsed.errors.length ||
    !rows.length ||
    rows.length > 1000 ||
    data.includes("\0")
  )
    throw new UIError("Choose a valid CSV with 1 to 1,000 data records.");
  const column = header.indexOf("text");
  return rows.map((row, index) => {
    const text = row[column] ?? "";
    if (row.length !== header.length || !messageValid(text))
      throw new UIError(
        "Invalid text or columns in record " + (index + 1) + ".",
      );
    return text;
  });
}
export async function importCSV(settings: Settings, file: File) {
  if (file.size > 1048576) throw new UIError(reasons.file_too_large!);
  const bytes = await file.arrayBuffer();
  const messages = parseCSV(bytes);
  const result = await json<Imported>(
    "/review/import?" + new URLSearchParams({ ...settings }),
    {
      method: "POST",
      body: bytes,
      headers: { "Content-Type": "text/csv" },
    },
  );
  if (
    result.state.rows.length !== messages.length ||
    result.state.rows.some((r, i) => r.row_number !== i + 1)
  ) {
    await request("/review", {
      method: "DELETE",
      headers: sessionHeaders(result.session),
    });
    throw new UIError("Row alignment failed. Check the CSV format.");
  }
  return { ...result, messages };
}
