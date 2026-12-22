"""Download the evaluation data, pinned to exact revisions, into data/.

  data/wikitext2_test.txt, data/wikitext2_valid.txt   raw WikiText-2
  data/arc_easy.json                                  1,000 fixed ARC-Easy test questions
"""

import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
WIKITEXT = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3")
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
QUESTIONS = 1000


def table(repo, revision, name):
    return pq.read_table(hf_hub_download(repo, name, repo_type="dataset", revision=revision)).to_pydict()


def main():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    for split, name in (("test", "test"), ("validation", "valid")):
        rows = table(*WIKITEXT, f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")["text"]
        (out / f"wikitext2_{name}.txt").write_text("".join(rows), encoding="utf-8")

    data = table(*ARC, "ARC-Easy/test-00000-of-00001.parquet")
    questions = []
    for question, choices, answer in zip(data["question"], data["choices"], data["answerKey"]):
        # A few questions label their options 1-4; use letters throughout.
        letters = "ABCDE"[: len(choices["text"])]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, choices["text"]))
        questions.append(
            {
                "prompt": f"{question}\n{options}\nAnswer with the letter of the correct option only.",
                "letters": letters,
                "answer": letters[choices["label"].index(answer)],
            }
        )
    random.Random(0).shuffle(questions)
    (out / "arc_easy.json").write_text(json.dumps(questions[:QUESTIONS]))
    print({p.name: p.stat().st_size for p in out.iterdir()})


if __name__ == "__main__":
    sys.exit(main())
