import {
  ChevronDown,
  Cpu,
  Globe2,
  Layers,
  SlidersHorizontal,
} from "lucide-react";
import type { ReactNode } from "react";
import type { Device, Language, Model, Settings, Task } from "./api";
import { exceededOnTest, languages, modelName, pick, tasks } from "./config";

export function Select({
  icon,
  title,
  value,
  options,
  onChange,
  disabled = false,
}: {
  icon?: ReactNode;
  title: string;
  value: string;
  options: [string, string, boolean?][];
  onChange: (s: string) => void;
  disabled?: boolean;
}) {
  return (
    <label className="select">
      <span>
        {icon}
        {title}
      </span>
      <span className="control">
        <select
          value={value}
          onChange={(e) => onChange(e.target.value)}
          disabled={disabled}
        >
          {options.map(([id, text, off]) => (
            <option key={id} value={id} disabled={off}>
              {text}
            </option>
          ))}
        </select>
        <ChevronDown size={16} />
      </span>
    </label>
  );
}

export interface ControlsProps {
  models: Model[];
  value: Settings;
  change: (s: Settings) => void;
  disabled: boolean;
}
export function Controls({ models, value, change, disabled }: ControlsProps) {
  const { task, language, model, device } = value;
  const list = models.filter(
    (m) => m.task === task && m.languages.includes(language),
  );
  const current = list.find((m) => m.name === model);
  return (
    <>
      <fieldset className="controls card" disabled={disabled}>
        <Select
          title="Task"
          icon={<SlidersHorizontal />}
          value={task}
          options={Object.entries(tasks)}
          onChange={(t) => change(pick(models, t as Task))}
        />
        <Select
          title="Language"
          icon={<Globe2 />}
          value={language}
          options={
            task === "toxicity"
              ? Object.entries(languages)
              : [["en", "English"]]
          }
          onChange={(l) =>
            change(pick(models, task, l as Language, model, device))
          }
        />
        <Select
          title="Model"
          icon={<Layers />}
          value={model}
          options={
            list.length
              ? list.map((m) => [
                  m.name,
                  modelName(m.name) +
                    (m.available_devices.length ? "" : " · unavailable"),
                  !m.available_devices.length,
                ])
              : [["", "Unavailable"]]
          }
          onChange={(name) =>
            change(pick(models, task, language, name, device))
          }
        />
        <Select
          title="Device"
          icon={<Cpu />}
          value={device}
          options={["cpu", "cuda"].map((d) => [
            d,
            d.toUpperCase(),
            !current?.available_devices.includes(d as Device),
          ])}
          onChange={(d) => change({ ...value, device: d as Device })}
        />
      </fieldset>
      {!current && (
        <p role="status" className="notice">
          No local model is available for this task. Prepare the model registry
          and refresh.
        </p>
      )}
      {current &&
        (current.research_only.includes(device) ||
          exceededOnTest(current.name, device)) && (
          <p role="status" className="notice">
            Research only. This variant exceeded the conversion limits.
          </p>
        )}
    </>
  );
}
