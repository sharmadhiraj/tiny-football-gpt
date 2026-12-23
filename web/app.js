import { TinyFootballGPT } from "./gpt.js";
import { scoreAddsUp } from "./score.js";

const STAGES = {
  0: "Untrained. It picks words at random.",
  100: "10 seconds of training. It found common words and names, but no order.",
  300: "30 seconds of training. It knows the shape of a match, but cannot keep score.",
  1000: "Under 2 minutes of training. It knows the squads. The score adds up in about 1 match in 3.",
  5000: "9 minutes of training. The score adds up in about 8 matches in 10. Players can still appear twice.",
};
const PAUSE = 30; // milliseconds between words, so you can read along

const $ = (id) => document.getElementById(id);
const about = await fetch("model/about.json").then((answer) => answer.json());
const models = {};
let run = 0;

function make(parent, tag, text = "", className = "") {
  const element = parent.appendChild(document.createElement(tag));
  element.textContent = text;
  element.className = className;
  return element;
}

function fill(select, options, chosen) {
  select.replaceChildren(...options.map((name) => new Option(name)));
  select.value = options.includes(chosen) ? chosen : options[0];
}

function showTeams() {
  const teams = about.teams[$("season").value];
  fill($("home"), teams, $("home").value || "Arsenal");
  fill($("away"), teams, $("away").value || "Spurs");
  keepApart($("away"), $("home"));
}

function keepApart(select, other) {
  if (select.value === other.value) select.selectedIndex = (select.selectedIndex + 1) % select.length;
}

function showStages() {
  for (const steps of Object.keys(STAGES)) {
    const label = make($("stages").querySelector("div"), "label", Number(steps).toLocaleString("en"));
    const input = make(label, "input");
    Object.assign(input, { type: "radio", name: "stage", value: steps, checked: steps === "5000" });
  }
}

const stage = () => document.querySelector("[name=stage]:checked").value;

function load(steps) {
  models[steps] ??= fetch(`model/${steps}.bin`).then(async (answer) => {
    if (!answer.ok) throw new Error(answer.status);
    return new TinyFootballGPT(about, await answer.arrayBuffer());
  });
  models[steps].catch(() => delete models[steps]);
  return models[steps];
}

// One line of the match. Minutes get their own column.
class Row {
  constructor(isTeam) {
    this.element = make($("lines"), "div", "", isTeam ? "row team" : "row");
    this.place = this.element;
    this.isTeam = isTeam;
  }

  add({ word, options }) {
    const text = this.element.textContent;
    if (!text && !this.isTeam && /^\d+$/.test(word)) {
      this.element.classList.add("event");
      this.place = make(this.element, "span");
    }
    const shown = make(this.place, "b", word);
    shown.options = options;
    if (word === "'" && this.place !== this.element) this.place = make(this.element, "span");
    if (word === " GOAL") this.element.classList.add("goal");
    if (!text && (word === "HT" || word === "FT")) this.element.classList.add("whistle");
  }
}

function showScore(line) {
  const score = /^(HT|FT|.*GOAL!) /.test(line) && line.match(/\[?(\d+)\]?-\[?(\d+)\]?/);
  if (score) $("score").textContent = `${score[1]}-${score[2]}`;
  return line.match(/^(HT|FT|\d+(?:\+\d+)?')/)?.[1];
}

async function writeMatch() {
  const mine = ++run;
  const home = $("home").value, away = $("away").value;
  const start = `Premier League ${$("season").value} | ${home} v ${away}\n`;
  $("learned").textContent = STAGES[stage()];
  $("lines").replaceChildren();
  closeOptions();
  [$("home-name").textContent, $("score").textContent, $("away-name").textContent] = [home, "0-0", away];
  $("status").textContent = "Loading the model";
  let model;
  try {
    model = await load(stage());
  } catch {
    if (mine === run) $("status").textContent = "The model did not load. Please try again.";
    return;
  }
  if (mine !== run) return;
  $("status").textContent = "Writing";
  let match = start, row = null, count = 0;
  for (const next of model.write(start)) {
    match += next.word;
    if (next.word === "\n") {
      const moment = row && showScore(row.element.textContent);
      if (moment) $("status").textContent = moment;
      row = null;
      continue;
    }
    row ??= new Row(count++ < 2);
    row.add(next);
    await new Promise((done) => setTimeout(done, PAUSE));
    if (mine !== run) return;
  }
  if (row) showScore(row.element.textContent);
  $("status").textContent = scoreAddsUp(match) ? "✓ The score adds up" : "✗ The score does not add up";
}

function showOptions(chosen) {
  closeOptions();
  chosen.classList.add("chosen");
  const picked = chosen.textContent;
  $("options").querySelector("p").textContent = "The next word could have been:";
  const list = $("options").querySelector("ol");
  list.replaceChildren();
  const options = chosen.options.some(({ word }) => word === picked)
    ? chosen.options : [...chosen.options.slice(0, 4), { word: picked, rare: true }];
  for (const { word, chance, rare } of options) {
    const item = make(list, "li", "", word === picked ? "picked" : "");
    make(item, "span", { "\n": "new line", "\x03": "the end" }[word] ?? word.trim());
    make(item, "i").style.width = rare ? "1%" : `${Math.max(1, chance * 100)}%`;
    make(item, "output", rare ? "rare" : chance < 0.01 ? "<1%" : `${Math.round(chance * 100)}%`);
  }
  $("options").hidden = false;
}

function closeOptions() {
  document.querySelector(".chosen")?.classList.remove("chosen");
  $("options").hidden = true;
}

$("season").addEventListener("change", showTeams);
$("home").addEventListener("change", () => keepApart($("away"), $("home")));
$("away").addEventListener("change", () => keepApart($("home"), $("away")));
$("stages").addEventListener("change", writeMatch);
$("fixture").addEventListener("submit", (event) => {
  event.preventDefault();
  writeMatch();
});
$("lines").addEventListener("click", ({ target }) => target.options && showOptions(target));
$("options").querySelector("button").addEventListener("click", closeOptions);
document.addEventListener("keydown", ({ key }) => key === "Escape" && closeOptions());

fill($("season"), Object.keys(about.teams));
showTeams();
showStages();
writeMatch();
