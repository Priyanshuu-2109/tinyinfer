"""Shared code of the mixed-precision study."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench"))
from common import RESULTS, SAFETENSORS_DIR, engine, environment, save  # noqa: E402, F401

EMBEDDING = "model.embed_tokens.weight"
TYPES = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
}
CONFIG = json.loads((SAFETENSORS_DIR / "config.json").read_text())
LAYERS = CONFIG["num_hidden_layers"]
CALIBRATION = ROOT / "data/wikitext2_valid.txt"  # ranks the tensors
HELD_OUT = ROOT / "data/wikitext2_test.txt"  # judges the policies
BYTES_PER_WEIGHT = {"bf16": 2.0, "q8": 34 / 32, "q4": 18 / 32}


def tensor_name(layer, kind):
    return f"model.layers.{layer}.{TYPES[kind]}.weight"


def all_tensors():
    """Every weight matrix as (name, layer, type); the embedding has layer None."""
    rows = [(tensor_name(layer, kind), layer, kind) for layer in range(LAYERS) for kind in TYPES]
    return rows + [(EMBEDDING, None, "embedding / head")]


def parameters(kind):
    h, f = CONFIG["hidden_size"], CONFIG["intermediate_size"]
    kv = h // CONFIG["num_attention_heads"] * CONFIG["num_key_value_heads"]
    return {"q": h * h, "k": kv * h, "v": kv * h, "o": h * h, "gate": f * h, "up": f * h, "down": h * f,
            "embedding / head": CONFIG["vocab_size"] * h}[kind]


def model_megabytes(default, tensors):
    """Size of the weight matrices under a precision map."""
    return sum(parameters(kind) * BYTES_PER_WEIGHT[tensors.get(name, default)] for name, _, kind in all_tensors()) / 1e6


def run_with_map(command, default, tensors, **options):
    """Run an engine command with a per-tensor precision map."""
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump({"default": default, "tensors": tensors}, f)
        f.flush()
        return engine(command, precision=f.name, **options)
