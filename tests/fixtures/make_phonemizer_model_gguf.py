#!/usr/bin/env python3
"""GGUF fixtures for test_phonemizer_model.cpp (ADR-152): a phonemizer script that calls functions of the
file's driver script. The driver runs no graph, so the test needs no weights of its own.

  phonemizer_model_test.gguf      a "phonemes" voice. Its driver has `tag` (two values for each id:
                                  id * scale and id + 0.5), `count` (a number result), `fail` (an error)
                                  and `infer`, which `loom.phonemizer.models` does not list. `phonemize`
                                  calls `tag` and `count` and returns the first value of each row. A first
                                  character "1" to "5" makes one wrong call instead: an unlisted function,
                                  a model that fails, an input that is a string, an input name that is a
                                  number, an array entry that is not a number.
  phonemizer_model_requires.gguf  requires a host function no engine has, which load must refuse.
  phonemizer_model_twice.gguf     a model listed twice, which load must refuse.
  phonemizer_model_absent.gguf    a listed model that the driver does not define, which the bind must refuse.

Requires: pip install gguf
"""
import sys

import numpy as np
from gguf import GGUFWriter

DRIVER = r'''
function tag(inputs)
  local out = {}
  for i = 1, #inputs.ids do
    out[#out + 1] = inputs.ids[i] * inputs.scale
    out[#out + 1] = inputs.ids[i] + 0.5
  end
  return out
end
function count(inputs) return #inputs.ids end
function fail(inputs) error("the model failed") end
function infer(inputs) return {} end
'''

SCRIPT = r'''
local wrong_calls = {
  [49] = function(cps) return phonemizer_model("infer", {ids = cps}) end,
  [50] = function(cps) return phonemizer_model("fail", {ids = cps}) end,
  [51] = function(cps) return phonemizer_model("tag", {ids = "text", scale = 2}) end,
  [52] = function(cps) return phonemizer_model("tag", {cps}) end,
  [53] = function(cps) return phonemizer_model("tag", {ids = {97, "b"}, scale = 2}) end,
}

function phonemize(cps, lang)
  if wrong_calls[cps[1]] then wrong_calls[cps[1]](cps) end
  local rows = phonemizer_model("tag", {ids = cps, scale = 2})
  if #rows ~= 2 * #cps or phonemizer_model("count", {ids = cps}) ~= #cps then return {33} end   -- "!"
  local ipa = {}
  for i = 1, #cps do
    if rows[2 * i] ~= cps[i] + 0.5 then return {33} end
    ipa[i] = rows[2 * i - 1]
  end
  return ipa
end
'''


def write(path, models=("tag", "count", "fail"), requires=("phonemizer_data", "phonemizer_model")):
    w = GGUFWriter(path, "phonemizer_model_test")
    w.add_string("loom.task", "text-to-speech")
    w.add_string("loom.input.kind", "text")
    w.add_string("loom.output.kind", "audio")
    w.add_uint32("loom.sample_rate", 16000)
    w.add_string("loom.text.frontend", "phonemes")
    w.add_string("model.driver_script", DRIVER)
    # A model load needs a topology; the driver runs none.
    w.add_string("model.graph_topology", '{"version": 1, "nodes": []}')
    w.add_string("loom.phonemizer.kind", "lua")
    w.add_string("loom.phonemizer.script", SCRIPT)
    w.add_array("loom.text.languages", ["x"])
    w.add_array("loom.phonemizer.requires", list(requires))
    w.add_array("loom.phonemizer.models", list(models))
    w.add_string("tokenizer.ggml.model", "phonemes")
    w.add_array("tokenizer.ggml.tokens", ["<blank>", "<bos>", "<eos>", "Â", "Ä"])
    w.add_int32("tokenizer.ggml.phoneme.bos_id", 1)
    w.add_int32("tokenizer.ggml.phoneme.eos_id", 2)
    w.add_int32("tokenizer.ggml.phoneme.blank_id", -1)
    w.add_bool("tokenizer.ggml.phoneme.interleave_blank", False)
    w.add_tensor("marker", np.zeros(1, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


test, requires, twice, absent = sys.argv[1:5]
write(test)
write(requires, requires=("phonemizer_data", "phonemizer_blob"))
write(twice, models=("tag", "count", "tag"))
write(absent, models=("tag", "absent"))
