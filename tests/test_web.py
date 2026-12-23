import json
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from model.export import packed
from model.gpt import Config, TinyFootballGPT
from tests.test_check import GOOD

WEB = Path(__file__).parent.parent / "web"


@unittest.skipUnless(shutil.which("node"), "needs Node")
class WebTest(unittest.TestCase):
    def node(self, script, **files):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("gpt", "score"):
                shutil.copy(WEB / f"{name}.js", Path(folder, f"{name}.mjs"))
            for name, content in files.items():
                Path(folder, name).write_bytes(content)
            Path(folder, "run.mjs").write_text('import fs from "fs";\n' + script)
            return json.loads(subprocess.run(["node", "run.mjs"], cwd=folder, capture_output=True, check=True).stdout)

    def test_browser_model_gives_the_same_scores(self):
        torch.manual_seed(1)
        model = TinyFootballGPT(Config(vocab=10, context=16, dim=24, heads=2, layers=2)).eval()
        weights = {name: t for name, t in model.state_dict().items() if name != "scores.weight"}
        about = {"config": asdict(model.config), "words": list("abcdefghij"),
                 "tensors": [[name, list(t.shape)] for name, t in weights.items()]}
        scores = self.node(
            'import { TinyFootballGPT } from "./gpt.mjs";\n'
            'const file = fs.readFileSync("weights");\n'
            'const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.length);\n'
            'const model = new TinyFootballGPT(JSON.parse(fs.readFileSync("about")), buffer), memory = [[], []];\n'
            'console.log(JSON.stringify([3, 1, 4, 1, 5].map((word) => Array.from(model.read(word, memory)))));',
            weights=b"".join(map(packed, weights.values())), about=json.dumps(about).encode(),
        )
        with torch.no_grad():
            expected = model(torch.tensor([[3, 1, 4, 1, 5]]))[0]
        self.assertTrue(torch.allclose(expected, torch.tensor(scores), atol=5e-3))

    def test_browser_checks_the_score(self):
        matches = [GOOD, GOOD.replace("FT Reds 1-1", "FT Reds 2-1"), GOOD.replace("Reds 1-[1]", "Reds [2]-0")]
        result = self.node(
            'import { scoreAddsUp } from "./score.mjs";\n'
            'console.log(JSON.stringify(JSON.parse(fs.readFileSync("matches")).map(scoreAddsUp)));',
            matches=json.dumps(matches).encode(),
        )
        self.assertEqual([True, False, False], result)


if __name__ == "__main__":
    unittest.main()
