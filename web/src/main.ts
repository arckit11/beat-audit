import { drawHistory, drawScale, type Point } from "./charts";
import { combinedInterval, usualInterval, type Evidence, type Interval, type Prior } from "./stats";

interface Strip {
  signal: string; // base64, one signed byte per sample
  beats: number[];
  pvc: number[];
  called: number[];
}

interface Patient {
  letter: string;
  kind: string;
  unflagged: number;
  flagged: number;
  modelBurden: number;
  trueBurden: number;
  strips: Strip[];
}

interface Demo {
  rate: number;
  prior: Prior;
  patients: Patient[];
}

const LIMIT = 0.1;
const SKIP = 25;

const find = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const percent = (value: number) => `${(100 * Math.min(Math.max(value, 0), 1)).toFixed(1)}%`;
const range = (one: Interval) => `${percent(one.low)} to ${percent(one.high)}`;
const count = (values: number[]) => values.reduce((total, value) => total + value, 0);
const plural = (value: number, word: string) => `${value} ${word}${value === 1 ? "" : "s"}`;

const demo = (await (await fetch("./demo.json")).json()) as Demo;
let patient = demo.patients[0]!;
let answers: number[][] = []; // for each checked strip, which beats were marked as PVC
let marks: boolean[] = [];
let history: Point[] = [];
let revealed = false;

function drawStrip(): void {
  const strip = patient.strips[answers.length];
  const holder = find("trace");
  holder.replaceChildren();
  const done = strip === undefined;
  find<HTMLButtonElement>("submit").disabled = done;
  find<HTMLButtonElement>("skip").disabled = done;
  find("strip-title").textContent = done ? "All strips are checked" : `Strip ${answers.length + 1}`;
  if (done) return;

  const signal = Int8Array.from(atob(strip.signal), (letter) => letter.charCodeAt(0));
  const path = Array.from(signal, (value, i) => `${i ? "L" : "M"}${i} ${(127 - value).toFixed(0)}`).join("");
  holder.innerHTML = `<svg viewBox="0 -6 ${signal.length} 266" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/></svg>`;

  // Each beat gets the space up to halfway to its neighbours, so the targets never overlap.
  marks = strip.beats.map(() => false);
  strip.beats.forEach((beat, i) => {
    const before = strip.beats[i - 1];
    const after = strip.beats[i + 1];
    const left = before === undefined ? 0 : (before + beat) / 2;
    const right = after === undefined ? signal.length : (beat + after) / 2;
    const button = document.createElement("button");
    button.type = "button";
    button.style.left = `${(100 * left) / signal.length}%`;
    button.style.width = `${(100 * (right - left)) / signal.length}%`;
    button.innerHTML = `<span>${i + 1}</span> <span class="tag"></span>`;
    button.addEventListener("click", () => toggle(i));
    holder.append(button);
    label(button, i);
  });
}

function label(button: Element, i: number): void {
  const on = marks[i] ?? false;
  button.setAttribute("aria-pressed", String(on));
  button.setAttribute("aria-label", `Beat ${i + 1}${on ? " PVC" : ""}`);
  button.querySelector(".tag")!.textContent = on ? "PVC" : "";
}

function toggle(i: number): void {
  const button = find("trace").querySelectorAll("button")[i];
  if (!button) return;
  marks[i] = !marks[i];
  label(button, i);
}

function evidence(checked: number): Evidence {
  const strips = patient.strips.slice(0, checked);
  const pick = (flagged: boolean, value: (i: number) => number) =>
    strips.flatMap((strip, i) => (count(strip.called) > 0 === flagged ? [value(i) / 10] : []));
  return {
    prior: demo.prior,
    sizes: [patient.unflagged, patient.flagged],
    modelBurden: patient.modelBurden,
    yUnflagged: pick(false, (i) => count(answers[i]!)),
    yFlagged: pick(true, (i) => count(answers[i]!)),
    fFlagged: pick(true, (i) => count(strips[i]!.called)),
  };
}

function verdict(one: Interval): string {
  if (one.high < LIMIT) return "Enough: the range is below 10%.";
  if (one.low > LIMIT) return "Enough: the range is above 10%.";
  return "Still unclear: the range includes 10%.";
}

function drawResult(): void {
  const checked = answers.length;
  find("checked").textContent = String(checked);
  find("model").textContent = percent(patient.modelBurden);
  const latest = history.at(-1);
  find("audited").textContent = latest ? range(latest.audited) : "No range yet";
  find("verdict").textContent = latest ? verdict(latest.audited) : "Check a strip to get a first range.";
  const usual = latest?.usual;
  let claim = "It needs at least four strips.";
  if (usual) {
    const width = usual.high - usual.low;
    claim =
      width < 0.0005
        ? `${percent(usual.middle)} exactly, with no error range at all, after only ${plural(checked, "strip")}. Nothing it saw varied, so it looks certain.`
        : `${range(usual)}, from the same ${plural(checked, "strip")}.`;
  }
  find("usual").textContent = claim;
  const truth = revealed ? patient.trueBurden : undefined;
  drawScale(find("scale"), LIMIT, patient.modelBurden, latest, truth);
  drawHistory(find("history"), LIMIT, history, truth);
  find("reveal").setAttribute("aria-pressed", String(revealed));
  find("reveal").textContent = revealed ? "Hide the reference burden" : "Show the reference burden";
  let told = "";
  if (truth !== undefined) {
    told = `Reference burden: ${percent(truth)}.`;
    if (latest) {
      const inside = truth >= latest.audited.low && truth <= latest.audited.high;
      told += inside ? " It is inside your range." : " It is outside your range.";
    }
  }
  find("truth").textContent = told;
}

function record(): void {
  const checked = answers.length;
  const now = evidence(checked);
  // The usual formula needs two strips in each group before it can be used.
  const enough = now.yUnflagged.length > 1 && now.yFlagged.length > 1;
  history.push({ checked, audited: combinedInterval(now), usual: enough ? usualInterval(now) : undefined });
}

function submit(): void {
  const strip = patient.strips[answers.length];
  if (!strip) return;
  const mine = marks.map(Number);
  const same = mine.filter((mark, i) => mark === strip.pvc[i]).length;
  answers.push(mine);
  record();
  find("feedback").textContent =
    `Strip ${answers.length}: you agreed with the reference on ${same} of 10 beats. ` +
    `PVCs marked: you ${count(mine)}, reference ${count(strip.pvc)}, model ${count(strip.called)}.`;
  drawStrip();
  drawResult();
}

function skip(): void {
  const next = patient.strips.slice(answers.length, answers.length + SKIP);
  next.forEach((strip, i) => {
    answers.push(strip.pvc);
    if (i % 5 === 4 || i === next.length - 1) record();
  });
  find("feedback").textContent = `The reference labels were used for ${plural(next.length, "strip")}.`;
  drawStrip();
  drawResult();
}

function start(chosen: Patient): void {
  patient = chosen;
  answers = [];
  history = [];
  revealed = false;
  find("feedback").textContent = "";
  drawStrip();
  drawResult();
}

demo.patients.forEach((one, i) => {
  const choice = document.createElement("label");
  choice.innerHTML = `<input type="radio" name="patient" ${i ? "" : "checked"} /><span>${one.letter}. ${one.kind}</span>`;
  choice.querySelector("input")!.addEventListener("change", () => start(one));
  find("patients").append(choice);
});
find("submit").addEventListener("click", submit);
find("skip").addEventListener("click", skip);
find("restart").addEventListener("click", () => start(patient));
find("reveal").addEventListener("click", () => {
  revealed = !revealed;
  drawResult();
});
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const inChoices = event.target instanceof HTMLInputElement;
  if (/^[0-9]$/.test(event.key)) toggle((Number(event.key) + 9) % 10);
  // Enter on a focused button or link must keep its own meaning.
  else if (event.key === "Enter" && (inChoices || !(event.target as Element).closest("button, a"))) submit();
  else return;
  event.preventDefault();
});
window.addEventListener("resize", drawResult);
start(patient);
