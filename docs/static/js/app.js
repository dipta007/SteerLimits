const DATA = "static/data";
const $ = (id) => document.getElementById(id);
const cache = new Map();

function getJSON(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(`${DATA}/${path}`).then((r) => {
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      return r.json();
    }));
  }
  return cache.get(path);
}

function rebuild(box, nodes) {
  const at = [...box.querySelectorAll("button")].indexOf(document.activeElement);
  box.replaceChildren(...nodes);
  if (at >= 0) box.querySelectorAll("button")[at]?.focus();
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const good = (row) => row.valid && row.judge === "yes";

function checkerState(row) {
  return row.checker ? ["pass", "followed"] : ["fail", "not followed"];
}

function judgeState(row) {
  if (!row.valid) return ["fail", row.reason === "cutoff" ? "cut off or looping" : "broken text"];
  if (row.judge === "yes") return ["pass", "good answer"];
  if (row.judge === "no") return ["fail", "does not do the task"];
  return ["none", "judge unsure"];
}

function badges(row, many = false) {
  const [c, cText] = checkerState(row);
  const [j, jText] = judgeState(row);
  const first = many ? `Instructions: ${row.checker ? "all followed" : "not all followed"}` : `Instruction: ${cText}`;
  return [el("span", { className: `badge ${c}`, textContent: first }),
          el("span", { className: `badge ${j}`, textContent: `Quality: ${jText}` })];
}

function multLabel(m) {
  return m === 0 ? "off" : `${m}x`;
}

function segmented(box, items, current, onPick) {
  rebuild(box, items.map((item) => el("button", {
    type: "button", textContent: item.label, ariaPressed: String(item.id === current), onclick: () => onPick(item.id),
  })));
}

/* Dose slider */

const S = { index: null, model: null, instruction: null, prompt: 0, dose: 0, cell: null };

function sModel() { return S.index.models.find((m) => m.id === S.model); }
function sInstruction() { return sModel().instructions.find((i) => i.id === S.instruction); }

function startDose(doses, p) {
  const gap = doses.findLastIndex((d) => d[p].checker && !good(d[p]));
  return gap < 0 ? S.index.mults.indexOf(1) : gap;
}

function verdict(row, dose) {
  const [c, cText] = checkerState(row);
  const [j, jText] = judgeState(row);
  let say, why, tone = "";
  if (dose === 0) {
    say = row.checker ? "The model already follows it here." : "No steering yet.";
    why = good(row) ? "This is the model's own answer, with no edit." : "This is the model's own answer, with no edit. The judge did not accept it.";
  } else if (row.valid && row.judge === "unsure") {
    say = "The judge is unsure."; why = "The answer is readable, but the judge could not decide if it does the task.";
  } else if (row.checker && good(row)) {
    say = "It works here."; why = "The answer follows the instruction and still does the task."; tone = "ok";
  } else if (row.checker) {
    say = "Looks like success. It is not.";
    why = row.valid ? "The checker passes, but the answer no longer does the task." : "The checker passes, but the text loops, stops early, or falls apart.";
    tone = "bad";
  } else if (good(row)) {
    say = "No effect.";
    why = "A fine answer that does not follow the instruction.";
  } else {
    say = "Broken, and still not following."; why = "The edit damaged the answer without installing the instruction."; tone = "bad";
  }
  const box = $("verdict");
  box.className = `verdict ${tone}`;
  box.replaceChildren(
    el("div", { className: "lines" },
      el("div", { className: "line" }, el("span", { textContent: "Checker" }), el("b", { className: c, textContent: cText })),
      el("div", { className: "line" }, el("span", { textContent: "Blind judge" }), el("b", { className: j, textContent: jText }))),
    el("p", { className: "say", textContent: say }),
    el("p", { className: "why", textContent: why }));
}

function renderDose() {
  const mults = S.index.mults;
  const row = S.cell.doses[S.dose][S.prompt];
  $("dose").value = S.dose;
  $("dose").setAttribute("aria-valuetext", multLabel(mults[S.dose]));
  $("dose-out").textContent = S.dose === 0 ? "steering off" : mults[S.dose] === 1 ? "the paper's setting" : `${mults[S.dose]} times the paper's setting`;
  $("answer-who").textContent = S.dose === 0 ? "Answer with no steering" : `Steered answer at ${mults[S.dose]}x`;
  $("answer-text").textContent = row.answer;
  $("answer-text").scrollTop = 0;
  $("answer-badges").replaceChildren(...badges(row));
  verdict(row, S.dose);
  for (const id of ["row-checker", "row-judge"]) {
    [...$(id).children].forEach((b, i) => { b.classList.toggle("on", i === S.dose); b.ariaPressed = String(i === S.dose); });
  }
}

function markRow(box, states) {
  const sign = { pass: "✓", fail: "✕", none: "–" };
  box.replaceChildren(...states.map(([state, text], i) => el("button", {
    type: "button", className: `mark ${state}`, textContent: sign[state],
    title: `${multLabel(S.index.mults[i])}: ${text}`, ariaLabel: `${multLabel(S.index.mults[i])}: ${text}`,
    onclick: () => { S.dose = i; renderDose(); },
  })));
}

async function renderCell(pickDose) {
  const ins = sInstruction();
  const cell = await getJSON(`slider/${ins.file}`);
  if (sInstruction() !== ins) return;
  S.cell = cell;
  $("ins-text").textContent = ins.text;
  $("task-text").textContent = S.index.prompts[S.prompt].text;
  $("prompt").value = S.prompt;
  markRow($("row-checker"), S.cell.doses.map((d) => checkerState(d[S.prompt])));
  markRow($("row-judge"), S.cell.doses.map((d) => judgeState(d[S.prompt])));
  const asked = S.cell.prompted[S.prompt];
  $("asked-text").textContent = asked.answer;
  $("asked-badges").replaceChildren(...badges(asked));
  if (pickDose) S.dose = startDose(S.cell.doses, S.prompt);
  renderDose();
}

function renderPickers() {
  segmented($("models"), S.index.models, S.model, (id) => {
    S.model = id;
    S.instruction = sModel().instructions[0].id;
    renderPickers();
    renderCell(true);
  });
  const groups = new Map();
  for (const ins of sModel().instructions) {
    if (!groups.has(ins.cls)) groups.set(ins.cls, []);
    groups.get(ins.cls).push(ins);
  }
  const names = { "usable": "Works in the paper", "invalid gain": "Passes the checker only in bad answers", "no gain": "No gain in the paper" };
  rebuild($("instructions"), [...groups].map(([cls, list]) => el("div", { className: "chip-group" },
    el("span", { textContent: names[cls] }),
    ...list.map((ins) => el("button", {
      type: "button", className: "chip", textContent: ins.id.split(":")[1].replaceAll("_", " "), title: ins.text,
      ariaPressed: String(ins.id === S.instruction),
      onclick: () => { S.instruction = ins.id; renderPickers(); renderCell(true); },
    })))));
}

async function initSlider() {
  S.index = await getJSON("slider/index.json");
  Object.assign(S, S.index.default);
  $("ticks").replaceChildren(...S.index.mults.map((m) => el("span", {
    className: m === 1 ? "frozen" : "", textContent: multLabel(m),
  }, ...(m === 1 ? [el("small", { textContent: " paper's setting" })] : []))));
  $("dose").max = S.index.mults.length - 1;
  $("prompt").replaceChildren(...S.index.prompts.map((p, i) => el("option", { value: i, textContent: p.text.slice(0, 140) })));
  $("prompt").onchange = (e) => { S.prompt = Number(e.target.value); renderCell(true); };
  $("dose").oninput = (e) => { S.dose = Number(e.target.value); e.target.classList.remove("nudge"); renderDose(); };
  renderPickers();
  await renderCell(true);
  $("dose").classList.add("nudge");
}

/* Coverage dots */

async function initDots() {
  const n = await getJSON("paper.json");
  const block = (title, guard, judge) => el("div", { className: "dot-block" },
    el("h3", { textContent: title }),
    ...[["Automatic checks", guard, ""], ["Plus blind judge", judge, "judge"]].map(([label, key, cls]) => {
      const count = Number(n[key]);
      return el("div", { className: `dot-row ${cls}` }, el("span", { textContent: label }),
        el("div", { className: "cells" }, ...Array.from({ length: count }, () => el("i")),
          el("b", { textContent: `${count} of ${n.EOneBankInstancesAGuardSmall}` })));
    }));
  $("dots").replaceChildren(
    block("Installation: the prompt does not state the instruction", "EOneBankUsableAGuardSmall", "EOneBankUsableAJudgeSmall"),
    block("Reinforcement: the prompt states it and steering adds to it", "EOneBankUsableBGuardSmall", "EOneBankUsableBJudgeSmall"));
}

/* Composition */

const C = { index: null, model: null, set: null, prompt: 0 };
const ARMS = [["unedited", "No instructions, no steering"], ["prompted", "Asked in the prompt"],
              ["steered", "Steered"], ["hybrid", "Asked and steered"]];

async function renderArms() {
  const model = C.index.models.find((m) => m.id === C.model);
  const set = model.sets.find((s) => s.id === C.set);
  const cell = await getJSON(`compose/${set.file}`);
  if (C.set !== set.id || C.model !== model.id) return;
  $("c-ins").replaceChildren(...set.instructions.map((t) => el("li", { textContent: t })));
  $("c-prompt").replaceChildren(...cell.prompts.map((p, i) => el("option", { value: i, textContent: p.text.slice(0, 140) })));
  $("c-prompt").value = C.prompt;
  $("arms").replaceChildren(...ARMS.map(([arm, label]) => {
    const row = cell.arms[arm][C.prompt];
    return el("article", { className: "arm" },
      el("header", {}, el("span", { className: "who", textContent: label }), el("span", { className: "badges" }, ...badges(row, true))),
      el("div", { className: "text", tabIndex: 0, textContent: row.answer }));
  }));
}

function renderBoard() {
  const model = C.index.models.find((m) => m.id === C.model);
  const ks = [...new Set(model.sets.map((s) => s.k))];
  const head = el("div", { className: "board-row head" }, el("span"),
    el("div", { className: "board-cells" }, ...ks.map((k) => el("span", {
      className: "board-k", textContent: `${k} instructions`,
      style: `flex: ${model.sets.filter((s) => s.k === k).reduce((n, s) => n + s.marks.unedited.length, 0)}`,
    }))), el("span"));
  const rows = ARMS.map(([arm, label]) => {
    let ok = 0, total = 0;
    const groups = model.sets.map((set) => el("span", { className: "board-set" }, ...set.marks[arm].map((good, p) => {
      ok += good; total += 1;
      return el("button", {
        type: "button", className: `sq ${good ? "pass" : "fail"}${set.id === C.set && p === C.prompt ? " on" : ""}`,
        ariaPressed: String(set.id === C.set && p === C.prompt),
        ariaLabel: `${label}, set ${set.id}, task ${p + 1}: ${good ? "success" : "no success"}`,
        onclick: () => { C.set = set.id; C.prompt = p; renderComposePickers(); renderArms(); },
      });
    })));
    return el("div", { className: "board-row" }, el("span", { className: "board-arm", textContent: label }),
      el("div", { className: "board-cells" }, ...groups), el("b", { textContent: `${ok} of ${total}` }));
  });
  rebuild($("board"), [head, ...rows]);
}

function renderComposePickers() {
  renderBoard();
  const model = C.index.models.find((m) => m.id === C.model);
  segmented($("c-models"), C.index.models, C.model, (id) => {
    C.model = id;
    C.set = C.index.models.find((m) => m.id === id).sets[0].id;
    renderComposePickers();
    renderArms();
  });
  $("c-set").replaceChildren(...model.sets.map((s) => el("option", {
    value: s.id,
    textContent: `${s.k} instructions, set ${model.sets.filter((o) => o.k === s.k).indexOf(s) + 1}: ${s.instructions.join(" ").slice(0, 110)}`,
  })));
  $("c-set").value = C.set;
}

async function initCompose() {
  C.index = await getJSON("compose/index.json");
  C.model = C.index.models[0].id;
  C.set = C.index.models[0].sets[0].id;
  $("c-set").onchange = (e) => { C.set = e.target.value; renderBoard(); renderArms(); };
  $("c-prompt").onchange = (e) => { C.prompt = Number(e.target.value); renderBoard(); renderArms(); };
  renderComposePickers();
  await renderArms();
}

$("copy").onclick = async () => {
  await navigator.clipboard.writeText($("bibtex").textContent);
  $("copy").textContent = "Copied";
  setTimeout(() => { $("copy").textContent = "Copy"; }, 1500);
};

function fail(box, error) {
  console.error(error);
  $(box).replaceChildren(el("p", { className: "note", textContent: "The demo data did not load. Reload the page to try again." }));
}

initSlider().catch((e) => fail("verdict", e));
initDots().catch((e) => fail("dots", e));
initCompose().catch((e) => fail("arms", e));
