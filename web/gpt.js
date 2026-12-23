// The same tiny GPT as model/gpt.py in plain JavaScript, reading one word at a time.

const PIECE = / ?[\p{L}_]+(?:['’-][\p{L}_]+)*| ?\d+| ?[^\p{L}\d_\s]|\s/gu;
const END = "\x03";

export function unpack(buffer, tensors) {
  const weights = {};
  let place = 0;
  for (const [name, [rows, columns]] of tensors) {
    const sizes = new Float32Array(buffer, place, rows);
    place += rows * 4;
    if (!columns) {
      weights[name] = sizes;
      continue;
    }
    const steps = new Int8Array(buffer, place, rows * columns);
    place += Math.ceil((rows * columns) / 4) * 4;
    weights[name] = new Float32Array(steps);
    for (let i = 0; i < steps.length; i++) weights[name][i] *= sizes[Math.floor(i / columns)];
  }
  return weights;
}

function multiply(table, x, bias) {
  const out = new Float32Array(bias);
  for (let row = 0, i = 0; row < out.length; row++) {
    let sum = 0;
    for (let column = 0; column < x.length; column++) sum += table[i++] * x[column];
    out[row] += sum;
  }
  return out;
}

function normalize(x, weight, bias) {
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const spread = Math.sqrt(x.reduce((sum, value) => sum + (value - mean) ** 2, 0) / x.length + 1e-5);
  return x.map((value, i) => ((value - mean) / spread) * weight[i] + bias[i]);
}

function gelu(x) {
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
  const tail = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const below = 0.5 * tail * Math.exp(-z * z);
  return x * (x < 0 ? below : 1 - below);
}

const add = (a, b) => a.map((value, i) => value + b[i]);

function softmax(scores) {
  const top = Math.max(...scores);
  const parts = scores.map((score) => Math.exp(score - top));
  const total = parts.reduce((a, b) => a + b, 0);
  return parts.map((part) => part / total);
}

export class TinyFootballGPT {
  constructor(about, buffer) {
    this.config = about.config;
    this.words = about.words;
    this.number = new Map(about.words.map((word, i) => [word, i]));
    this.weights = unpack(buffer, about.tensors);
  }

  encode(text) {
    return text.match(PIECE).map((word) => this.number.get(word));
  }

  // Turns the numbers by an angle that grows with the place of the word (rotary position).
  markPlace(x, start, place) {
    const half = this.config.dim / this.config.heads / 2;
    for (let i = 0; i < half; i++) {
      const angle = place * 10000 ** (-i / half), a = x[start + i], b = x[start + half + i];
      x[start + i] = a * Math.cos(angle) - b * Math.sin(angle);
      x[start + half + i] = a * Math.sin(angle) + b * Math.cos(angle);
    }
  }

  // Looks back at all earlier words and collects what fits.
  attention(name, x, memory) {
    const { dim, heads } = this.config, size = dim / heads, w = this.weights;
    const all = multiply(w[`${name}.query_key_value.weight`], x, w[`${name}.query_key_value.bias`]);
    const query = all.slice(0, dim), key = all.slice(dim, 2 * dim), value = all.slice(2 * dim);
    for (let start = 0; start < dim; start += size) {
      this.markPlace(query, start, memory.length);
      this.markPlace(key, start, memory.length);
    }
    memory.push({ key, value });
    const collected = new Float32Array(dim);
    for (let start = 0; start < dim; start += size) {
      const fit = softmax(memory.map((earlier) => {
        let sum = 0;
        for (let i = start; i < start + size; i++) sum += query[i] * earlier.key[i];
        return sum / Math.sqrt(size);
      }));
      memory.forEach((earlier, word) => {
        for (let i = start; i < start + size; i++) collected[i] += fit[word] * earlier.value[i];
      });
    }
    return multiply(w[`${name}.output.weight`], collected, w[`${name}.output.bias`]);
  }

  // Reads one word and scores every possible next word.
  read(word, memory) {
    const { dim, layers } = this.config, w = this.weights;
    let x = w["word.weight"].slice(word * dim, (word + 1) * dim);
    for (let i = 0; i < layers; i++) {
      const name = `layers.${i}`;
      const norm = (part) => normalize(x, w[`${name}.${part}.weight`], w[`${name}.${part}.bias`]);
      x = add(x, this.attention(`${name}.attention`, norm("attention_norm"), memory[i]));
      const thought = multiply(w[`${name}.think.0.weight`], norm("think_norm"), w[`${name}.think.0.bias`]).map(gelu);
      x = add(x, multiply(w[`${name}.think.2.weight`], thought, w[`${name}.think.2.bias`]));
    }
    return multiply(w["word.weight"], normalize(x, w["norm.weight"], w["norm.bias"]), w["scores.bias"]);
  }

  likeliest(chances, count = 5) {
    const order = Array.from(chances.keys()).sort((a, b) => chances[b] - chances[a]);
    return order.slice(0, count).map((i) => ({ word: this.words[i], chance: chances[i] }));
  }

  // Yields the match word by word, each picked by chance, with the likeliest options it had.
  *write(start, temperature = 0.65) {
    const memory = Array.from({ length: this.config.layers }, () => []);
    let scores;
    for (const word of this.encode(start)) scores = this.read(word, memory);
    while (memory[0].length < this.config.context) {
      const chances = softmax(scores.map((score) => score / temperature));
      let left = Math.random();
      let chosen = chances.findIndex((chance) => (left -= chance) < 0);
      if (chosen < 0) chosen = chances.indexOf(Math.max(...chances));
      if (this.words[chosen] === END) return;
      yield { word: this.words[chosen], options: this.likeliest(chances) };
      scores = this.read(chosen, memory);
    }
  }
}
