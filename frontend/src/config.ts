import type { Device, Label, Language, Model, Settings, Task } from "./api";
export const languages = { en: "English", es: "Spanish", de: "German" };
export const tasks = {
  sms: "SMS spam",
  email: "Email spam",
  toxicity: "Toxicity",
};
export const methods = {
  linear: "Linear",
  lime: "LIME",
  shap: "SHAP",
  masking: "Masking",
};
export const opposite: Record<Label, Label> = {
  spam: "ham",
  ham: "spam",
  toxic: "non_toxic",
  non_toxic: "toxic",
};
export const readable = (v: string) => v.replaceAll("_", " ");
export const pct = (v: number) => (v * 100).toFixed(1) + "%";
export const duration = (v: number) => v.toFixed(1) + " ms";
// Keep the original development verdict and surface later holdout failures separately.
export const exceededOnTest = (model: string, device: Device) =>
  model === "onnx_student_int8" && device === "cpu";
export function modelName(name: string) {
  const names: Record<string, string> = {
    selected: "Tuned linear SVC",
    teacher: "BERT · Teacher",
    student: "DistilBERT · Student",
    distilled: "DistilBERT · Distilled",
    roberta: "RoBERTa",
    xlm_pooled: "XLM-R · Pooled",
    xlm_english: "XLM-R · English",
    minilm_english: "MiniLM · English",
    minilm_pooled: "MiniLM · Pooled",
  };
  return (
    names[name] ??
    readable(name).replace(
      /\b(char|word|union|onnx|svc|nb|fp16|fp32|int8)\b/g,
      (w) => w.toUpperCase(),
    )
  );
}
export const sample = (task: Task, lang: Language) => {
  if (task === "email")
    return "Hi team, the library meeting has moved to Thursday at 10. I will bring the updated schedule.";
  if (task === "sms")
    return "Congratulations! You won a free weekend trip for two. Reply YES to claim your prize today.";
  return {
    en: "I disagree with the proposal. Can we review the details together?",
    es: "No estoy de acuerdo con la propuesta. ¿Podemos revisar los detalles juntos?",
    de: "Ich sehe das anders. Können wir den Vorschlag zusammen besprechen?",
  }[lang];
};
export function pick(
  models: Model[],
  task: Task,
  language: Language = "en",
  name = "selected",
  device: Device = "cpu",
): Settings {
  const candidates = models.filter(
    (m) =>
      m.task === task &&
      m.languages.includes(language) &&
      m.available_devices.length,
  );
  const model = candidates.find((m) => m.name === name) ?? candidates[0];
  return {
    task,
    language,
    model: model?.name ?? "",
    device: model?.available_devices.includes(device)
      ? device
      : (model?.available_devices[0] ?? "cpu"),
  };
}
