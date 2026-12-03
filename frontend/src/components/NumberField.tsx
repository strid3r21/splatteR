import React, { useEffect, useState } from "react";

interface Props {
  id?: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  /** used when the field is left empty or invalid */
  fallback?: number;
}

/**
 * Number input that can be cleared and retyped freely: the text is kept as typed and
 * only parsed, clamped and committed when it is a valid number, and tidied up on blur.
 * (Clamping a controlled <input type="number"> on every keystroke snaps an emptied
 * field straight back to its old value, so it can't be backspaced on phones.)
 */
export const NumberField: React.FC<Props> = ({ id, value, onChange, min, max, step, fallback }) => {
  const [text, setText] = useState(String(value));
  const [editing, setEditing] = useState(false);

  // follow outside changes while not typing
  useEffect(() => {
    if (!editing) setText(String(value));
  }, [value, editing]);

  const clamp = (v: number) => Math.min(max ?? Infinity, Math.max(min ?? -Infinity, v));

  return (
    <input
      id={id}
      type="text"
      inputMode={step !== undefined && step % 1 !== 0 ? "decimal" : "numeric"}
      value={text}
      onFocus={() => setEditing(true)}
      onChange={(e) => {
        const t = e.target.value.replace(",", ".");
        if (!/^-?\d*\.?\d*$/.test(t)) return; // digits only
        setText(t);
        const v = Number(t);
        // commit in-range values as they are typed; the rest waits for blur
        if (t !== "" && t !== "." && t !== "-" && Number.isFinite(v) && v === clamp(v)) onChange(v);
      }}
      onBlur={() => {
        setEditing(false);
        const v = Number(text);
        const next = text.trim() === "" || !Number.isFinite(v) ? fallback ?? value : clamp(v);
        onChange(next);
        setText(String(next));
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
      }}
    />
  );
};
