---
type: adr
status: proposed
date: 2026-12-06
domain: model-coverage
tags: [tts, phonemizer, orthography2ipa, text-front-end, lua, tokenizer]
supersedes: []
---

# ADR-152: A Phonemizer Script Calls a Model of Its File Through the Driver

Serves [Epic-07](../epics/epic-07-text-frontends-and-tokenizers.md). Amends
[ADR-145](adr-145-a-phoneme-voice-carries-its-rule-based-phonemizer.md) (a phoneme voice carries its rule-based
phonemizer). Follows [ADR-147](adr-147-a-models-scripts-run-in-a-sandbox.md) (a model's scripts run in a sandbox)
and [ADR-003](adr-003-per-model-complexity-in-the-exporter.md) (per-model complexity in the exporter).

## Context

Rules do not read every word. Three steps of a phonemizer are small statistical models:

* **A part-of-speech tag selects the reading of a homograph.** Portuguese *sede* is /ˈsɛdɨ/ (a seat) or /ˈsedɨ/
  (thirst). orthography2ipa reads it through a tagger.
* **Arabic text has no short vowels.** A diacritizer restores them before the rules run. The rawi ensemble does it
  with two BiLSTM networks, and it runs in loom as a model of its own (16 topologies and a driver, 0 argmax
  differences against the ONNX model on 24,477 characters with F32 weights).
* **A stress model** marks the stressed syllable where the spelling does not show it.

In Python each of these is a plugin that runs its own model. A file that carries its phonemizer (ADR-145) has no
such step: the script runs in a Lua state of its own with one host function, `phonemizer_data(lang)`, which returns
a string. No tensor and no graph call reaches that state. The graph calls (`loom.run_subgraph`,
`loom.run_bi_recurrent_and_retain` and the rest) are on the driver's bridge, in the driver's state. So a voice whose
language needs a model has a text door in Python and no text door in loom.

orthography2ipa adds one operation to its IR for this: a stage that sends ids to a named model and reads the
result. The interpreter holds no code for a model architecture. This ADR is the loom side of that operation.

## Options

* **The phonemizer script in the driver's state.** ADR-145 rejected it: the interpreter's globals would be in the
  driver's state, and each host would carry the branch.
* **The graph API in the phonemizer's state.** The script would call `loom.run_subgraph` itself. Then each model's
  graph sequence is in the phonemizer script, the modules and their caches belong to two states, and the rules
  script is no longer the same text for every file.
* **A host function that reads weights as bytes**, with the model evaluated in Lua. It serves a linear model only.
  A network needs the graph engine.
* **A host function that calls a declared function of the file's driver.** Chosen. The file's driver is where the
  engine already runs a model, with its modules, caches and device. The phonemizer script names a function and
  gives it numbers.

## Decision

### The host function

The phonemizer's state gets a second host function, defined before the script runs:

`phonemizer_model(name, inputs) -> result`

* `name` is an entry of `loom.phonemizer.models`. Each entry is the name of a global function in the driver's
  state, which the file's driver script (`model.driver_script`) defines. The list is an allow-list: the script
  cannot call a function that the list does not name, for example the voice's own `infer`. The file's author
  writes the list and the driver, so the list is a declaration, not a security boundary.
* `inputs` is a table of named values. Each value is a number or an array of numbers. They reach the driver
  function as `inputs.<name>`, as the arguments of `LoomLuaBridge::call` do.
* `result` is a number or an array of numbers, as the driver function returns it. A result has no shape: the caller
  knows the count of units it sent and the count of classes the model has, and it checks the length.

A wrong call is a Lua error in the script, so `phonemize` throws `loom::Error`: a name that is not in the list, an
input name that is not a string, a value that is not a number or an array of numbers, and an error in the driver
function. The phonemizer's state stays usable.

The engine has no code for a model. The exporter writes the model's topologies and its driver function into the
file (ADR-003), next to the voice's own.

### The bridge

`RuleBasedPhonemizer::load` reads the file's keys only, so it still runs on a metadata-only load. A host that runs
models gives the phonemizer its bridge: `Tokenizer::bind_models(bridge)`. The bind refuses a listed name that is
not a global function of the driver's state (`LoadError`). Until a host binds a bridge, a call of `phonemizer_model` is an
error that says so. A host with no weights gets that error, not a wrong reading.

`loom_cli` and the web JS API bind in this change. loom-py binds in its own repository.

### What a file requires

`loom.phonemizer.requires` lists the host functions that the script needs. Load refuses a file that names a host
function the engine does not have. An engine older than this ADR does not read the key, and the script gets a Lua
error at its first call of the function.

### The keys

| Key | Value |
| :--- | :--- |
| `loom.phonemizer.models` | optional, a string array: the driver functions the phonemizer script can call |
| `loom.phonemizer.requires` | optional, a string array: the host functions the script needs (`phonemizer_data`, `phonemizer_model`) |

A file without the keys behaves as before.

## Measured

The change adds `tests/ci/test_phonemizer_model.cpp`, against a driver that runs no graph. It checks the values
that go to a driver function and come back (an array, a number, a non-integer value), the five calls the engine
refuses, each by its message, the error before a bind, and the three files that load or the bind must refuse.

Not measured: a file with a real model behind the call. The rawi ensemble is the first candidate. Its driver
function `infer(tokens)` returns T × 75 logits, and one line in the driver gives it the name and the input that the
phonemizer script uses.

## Consequences

* **Positive:** a voice whose language needs a tagger, a diacritizer or a stress model has a text door on every
  host, with the model in the same signed file.
* **Positive:** one mechanism for every model. A linear tagger is a small graph (Gather, ReduceSum, Add), and it
  uses the same call as a BiLSTM.
* **Negative:** such a phonemizer is not a pure function of its text, which ADR-145 states for a rules script.
  Logits differ between backends and weight types. The exporter of a model must gate the labels against its
  reference on a golden set, for each weight type, as the rawi export does.
* **Negative:** such a file needs its weights and a device to phonemize. A file with rules only still needs
  neither.
* **Negative:** the phonemizer call holds its lock while the driver function runs, and the driver function runs on
  the bridge that the voice uses. A host that calls one model from several threads must run `phonemize` under the
  same lock as its other calls on that bridge.
* **Limit:** a script still has no instruction or memory limit (ADR-147). A driver function that a script calls in
  a loop has the cost of each call.
