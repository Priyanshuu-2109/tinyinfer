"""Write tokenizer test cases with HuggingFace's token ids to <out>/tokenizer_cases.json."""

import argparse
import json
import random
import sysconfig
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]

HAND_WRITTEN = [
    "", " ", "  ", "\n", "\r\n", "\t", " \n ", "\n\n\n", "a\n\n b", "a  \n  b", "   leading", "trailing   ",
    "a b  c   d    e", "\u00a0nbsp\u00a0", "\u3000wide\u3000space", "\u2028line\u2029para", "tab\tsep\t\tx",
    "I'm you're we've he'll she'd it's don't", "I'M YOU'RE WE'VE HE'LL SHE'D IT'S DON'T", "it'\u017f 'x '' '", "'s", "'",
    "12345 3.14159 1e-10 0xFF 1,000,000", "\u00bd \u2167 \u0663\u0664 \u4e00\u4e8c", "x=1;y=2", "a.b.c...", "?!?!\n\n", " !\r\nx",
    "e\u0301 \u00e9 o\u0302\u0323 \u1ed9", "\u1112\u1161\u11ab \ud55c \u1100\u1161", "\u212b \u2126 \u03a9", "\u0344 \u0958",
    "\U0001f600 \U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1ee\U0001f1f3 \u2764\ufe0f \U0001f44d\U0001f3fd",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3002", "\u4f60\u597d\uff0c\u4e16\u754c\uff01", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35",
    "<|im_start|>user\nhi<|im_end|>\n", "<|im_start|", "<|endoftext|><|endoftext|>", "a<|im_end|>b", "<tool_call>{}</tool_call>",
    "\x00\x01\x1c\x1d\x1e\x1f\x7f\x85", "\ufeffbom", "\ufffd", "a" * 300, " " * 100, "\n" * 50, "ab" * 100, "=" * 80,
    "def f(x):\n    return x ** 2  # comment\n", "SELECT * FROM t WHERE a <> 'b';", "https://example.com/a?b=c&d=%20#e",
    "$\\frac{1}{2}$ \u2211\u222b\u221e\u2260\u2264", "C:\\Users\\x\\file.txt", "\u201cquotes\u201d \u2014 dash \u2026",
]

CHATS = [
    [("user", "Hello")],
    [("system", "Be brief."), ("user", "What is 2+2?")],
    [("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "Tell me a joke.\n\nPlease.")],
    [("system", ""), ("user", " spaces \n")],
    [("user", "\u65e5\u672c\u8a9e\u3067 \U0001f600")],
]


def generated(rng):
    """Random mixtures: per-script strings, whitespace-heavy strings and mutated real text."""
    scripts = [(0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x5FF), (0x600, 0x6FF), (0x900, 0x97F),
               (0x1100, 0x11FF), (0x1E00, 0x1FFF), (0x2000, 0x2BFF), (0x3000, 0x30FF), (0x4E00, 0x9FFF),
               (0xAC00, 0xD7A3), (0x1F300, 0x1FAFF)]
    for _ in range(3000):
        mix = rng.sample(scripts, rng.randint(1, 3)) + [(0x20, 0x7E)]
        yield "".join(chr(rng.randint(*rng.choice(mix))) for _ in range(rng.randint(1, 60)))
    for _ in range(1500):
        yield "".join(rng.choice(" \n\r\t\u00a0\u2003'ab1.,sS") for _ in range(rng.randint(1, 40)))


def every_code_point():
    """Each code point next to a letter, a digit, a space and a combining mark."""
    # Every plane with assigned characters: 0-3 and 14. The rest is unassigned or private use.
    points = [c for c in [*range(0x40000), *range(0xE0000, 0xE0200)] if not 0xD800 <= c < 0xE000]
    for i in range(0, len(points), 512):
        yield "".join(f"a{chr(c)}1{chr(c)} {chr(c)}\u0301" for c in points[i : i + 512])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", type=Path, default=ROOT / "tools/reference/out")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(0)

    texts = HAND_WRITTEN + list(generated(rng)) + list(every_code_point())
    # Real code: slices of the Python standard library.
    for path in sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py"))[:150]:
        source = path.read_text(encoding="utf-8")
        for _ in range(4):
            start = rng.randrange(max(1, len(source)))
            texts.append(source[start : start + rng.randint(20, 800)])

    # The backend directly: what is under test is tokenizer.json, not transformers' wrappers.
    backend = tokenizer.backend_tokenizer
    cases = []
    for text in texts:
        ids = backend.encode(text, add_special_tokens=False).ids
        cases.append({"text": text, "ids": ids, "decoded": backend.decode(ids, skip_special_tokens=False)})
    chats = []
    for chat in CHATS:
        messages = [{"role": r, "content": c} for r, c in chat]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chats.append({"messages": messages, "ids": backend.encode(rendered, add_special_tokens=False).ids})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokenizer_cases.json").write_text(json.dumps({"text": cases, "chat": chats}))
    print(f"{len(cases)} strings, {sum(len(c['ids']) for c in cases)} tokens, {len(chats)} chats")


if __name__ == "__main__":
    main()
