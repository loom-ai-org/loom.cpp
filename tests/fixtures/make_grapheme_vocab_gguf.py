#!/usr/bin/env python3
"""Generates the PhoneVITS GGUF fixtures for test_grapheme_vocab.cpp (ADR-150).

phonevits_<config>.gguf  the phone table and grapheme table of a real phoonnx PhoneVITS voice config
                         (phonevits_parity.json), with that config's reference rows as `test.parity.*`
                         keys: `texts` and, parallel to it, `ids` as comma-separated strings.
                         The `default` file also declares `loom.text.default_input = "graphemes"`.
phonevits_nfd_<config>.gguf  the same from phonevits_nfd_parity.json, whose phone table holds U+0303.
phonevits_low_first_id.gguf   `first_id` below the phone table size: refused at load.
phonevits_bad_space_id.gguf   `space_id` a grapheme id rather than a phone id: refused at load.

Requires: pip install gguf
"""
import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

TOPOLOGY_JSON = '{"version": 1, "nodes": []}'
HERE = Path(__file__).parent


def _table(id_map):
    by_id = sorted(id_map.items(), key=lambda kv: kv[1])
    assert [i for _, i in by_id] == list(range(by_id[0][1], by_id[0][1] + len(by_id))), "id gap"
    return [s for s, _ in by_id], by_id[0][1]


def _write(out_path: Path, config, *, first_id=None, space_id=None, default_input=None) -> None:
    phones, _ = _table(config["phoneme_id_map"])
    graphemes, first = _table(config["grapheme_id_map"])
    pm = config["phoneme_id_map"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out_path), "loom-grapheme-vocab-fixture")
    w.add_string("loom.architecture", "grapheme_vocab_test")
    w.add_string("model.graph_topology", TOPOLOGY_JSON)
    w.add_tokenizer_model("phonemes")
    w.add_array("tokenizer.ggml.tokens", phones)
    w.add_int32("tokenizer.ggml.phoneme.bos_id", pm["^"])
    w.add_int32("tokenizer.ggml.phoneme.eos_id", pm["$"])
    w.add_int32("tokenizer.ggml.phoneme.blank_id", pm["_"])
    w.add_bool("tokenizer.ggml.phoneme.interleave_blank", True)
    w.add_array("tokenizer.ggml.grapheme.tokens", graphemes)
    w.add_int32("tokenizer.ggml.grapheme.first_id", first if first_id is None else first_id)
    w.add_int32("tokenizer.ggml.grapheme.space_id", pm[" "] if space_id is None else space_id)
    if default_input is not None:
        w.add_string("loom.text.default_input", default_input)
    rows = config["rows"]
    w.add_array("test.parity.texts", [r["text"] for r in rows])
    w.add_array("test.parity.ids", [",".join(map(str, r["ids"])) for r in rows])
    # GgufModel::load() needs one tensor; nothing reads it.
    w.add_tensor("test.placeholder", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    data = json.loads((HERE / "phonevits_parity.json").read_text(encoding="utf-8"))
    nfd = json.loads((HERE / "phonevits_nfd_parity.json").read_text(encoding="utf-8"))
    _write(out_dir / "phonevits_nfd_default.gguf", nfd["default"])
    _write(out_dir / "phonevits_nfd_lower.gguf", nfd["lower"])
    _write(out_dir / "phonevits_default.gguf", data["default"], default_input="graphemes")
    _write(out_dir / "phonevits_lower.gguf", data["lower"])
    n_phones = len(data["default"]["phoneme_id_map"])
    _write(out_dir / "phonevits_low_first_id.gguf", data["default"], first_id=n_phones - 1)
    _write(out_dir / "phonevits_bad_space_id.gguf", data["default"], space_id=n_phones)


if __name__ == "__main__":
    main()
