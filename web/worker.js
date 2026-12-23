// Runs the model in the background, so the page never freezes while it writes.
import { TinyFootballGPT } from "./gpt.js";

const PAUSE = 30; // milliseconds between words, so you can read along
const models = {};
let latest = 0;

async function get(file) {
  const answer = await fetch(`model/${file}`);
  if (!answer.ok) throw new Error(`${file}: ${answer.status}`);
  return answer;
}

async function load(steps) {
  models[steps] ??= new TinyFootballGPT(
    await (await get("about.json")).json(), await (await get(`${steps}.bin`)).arrayBuffer(),
  );
  return models[steps];
}

self.onmessage = async ({ data: { run, steps, start } }) => {
  latest = run;
  try {
    const model = await load(steps);
    for (const next of model.write(start)) {
      if (run !== latest) return;
      self.postMessage({ run, next });
      await new Promise((done) => setTimeout(done, PAUSE));
    }
    self.postMessage({ run, done: true });
  } catch {
    self.postMessage({ run, failed: true });
  }
};
