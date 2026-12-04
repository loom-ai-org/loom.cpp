---
type: adr
status: proposed
date: 2026-12-04
domain: model-coverage
tags: [tts, vits, phonevits, graphemes, tokenizer, text-front-end, phoonnx]
supersedes: []
---

# ADR-150: A Phoneme Voice With a Grapheme Table Takes Written Text

Serves [Epic-07](../epics/epic-07-text-frontends-and-tokenizers.md). Builds on
[ADR-145](adr-145-a-phoneme-voice-carries-its-rule-based-phonemizer.md), which lets a phoneme voice carry its
phonemizer.

## Context

A phoonnx PhoneVITS voice is a VITS voice trained on two views of each utterance: its phones and its written
characters. After training, phoonnx bakes both into one embedding table, so the exported graph is an ordinary
VITS graph. The id space has two ranges: the phone ids first, and the grapheme ids after the last phone id.
The voice then reads written text with no phonemizer, and a caller can still give phones for a word that the
voice reads wrongly.

Today a `"phonemes"` voice has one table, `tokenizer.ggml.tokens`, and `PhonemeVocab::encode` matches its input
over all of it. If the grapheme symbols went into that table, phone input would be read wrongly. With phones
`a ɡ s t o` and graphemes `a c g o s t`, the IPA input `cato` gives the grapheme id of `c`, where a file with
the phones only skips `c` and reports it. A grapheme is not a phone, and one table cannot say which is which.

What phoonnx does at inference, read from its code (`phoonnx_train/preprocess.py` for training, and the
PhoneVITS tokenizer of its inference adapter):

| Step | Text | A `[[...]]` span |
| :--- | :--- | :--- |
| Unicode form | NFC | as written |
| Whitespace | each whitespace character gives the id of the phone table's `" "` symbol | looked up as the `" "` symbol |
| Lookup | one id for each character, from the grapheme map | the phone table |
| Unknown symbol | dropped, with a warning | dropped |
| Between two symbols | nothing | the blank, as the phone assembly declares it |
| Around the run | nothing | nothing |
| Around the whole input | BOS before, EOS after | |

Number and date expansion, and any diacritization, run before these steps, in the caller's text front end. The
voice config records two of them: `text_casing` and `inference.add_diacritics`.

## Options

1. **One table and a kind for each symbol** (`tokenizer.ggml.phoneme.symbol_kinds`). An engine that does not
   read the kinds reads phone input wrongly, as above. Rejected.
2. **A name for the engine** (`loom.model.engine = "phonevits"`), with the text rules fixed in the engine for
   that name. Hosts and the engine branch on declared facts, never on a name or an architecture
   (`docs/HIGH-LEVEL-API.md`). Rejected.
3. **A second table, and each text rule as a declared fact.** Chosen.

## Decision

### The keys

`tokenizer.ggml.tokens` keeps the phones only, in id order, with the `tokenizer.ggml.phoneme.*` assembly keys as
they are. A file without the keys below reads exactly as before.

| Key | Type | Value |
| :--- | :--- | :--- |
| `tokenizer.ggml.grapheme.tokens` | str[] | the written characters the voice was trained on, one NFC codepoint each, in id order |
| `tokenizer.ggml.grapheme.first_id` | int32 | the id of the first entry. The ids are contiguous, and `first_id` is the size of `tokenizer.ggml.tokens` or more |
| `tokenizer.ggml.grapheme.space_id` | int32 | the id that each whitespace character of the text gives. It is a phone id (the word separator the voice was trained with) |
| `loom.text.default_input` | str | `"graphemes"` or `"phonemes"`: what a host's text door does with text when the file allows both. Absent means `"phonemes"` |

The file has no key for the list of input modes. A host derives it from facts: the grapheme table allows
written text, the phone table allows phones, and `loom.phonemizer.kind` (ADR-145) allows text read through the
phonemizer.

### The grapheme reading

`loom::GraphemeVocab` loads when the file has `tokenizer.ggml.grapheme.tokens`. `encode(text)` does these
steps in order:

1. Split the text at `[[` and `]]`. The delimiters are fixed in the engine and have no key. A `[[` with no
   `]]` after it is text.
2. For each part outside a span: `nfc_normalize`, then one id for each codepoint. A whitespace codepoint
   gives `space_id`, and a run of whitespace gives one id for each character. A codepoint that is not in the
   table is skipped and counted, as `PhonemeVocab` skips an unknown symbol. The case of the text is not
   changed: `B` is read only when `B` is in the table.
3. For each span: the phone lookup of `PhonemeVocab` (longest match), with the blank between two symbols when
   `tokenizer.ggml.phoneme.interleave_blank` is true. No blank, BOS or EOS goes around the span, and the span
   is not normalized. `[[ab]]` gives `a, blank, b`. A span with no known symbol gives nothing.
4. Nothing goes between a span and the ids beside it, and nothing goes between two adjacent spans. BOS goes before the whole sequence and EOS after it,
   from `tokenizer.ggml.phoneme.bos_id` and `eos_id`.

The whitespace codepoints are those for which Python's `str.isspace()` is true, because the voice was trained
with that test: U+0009 to U+000D, U+001C to U+0020, U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029,
U+202F, U+205F and U+3000.

The phone assembly keys other than `interleave_blank`, `bos_id` and `eos_id` do not apply to this reading.

### The doors

* `loom::Tokenizer::encode(text)` on a `"phonemes"` file keeps its meaning: the text is phones.
* `loom::Tokenizer::encode_graphemes(text, size_t* unknown)` is the new call. It throws for a file with no
  grapheme table.
* The text door of a host (`text2speech.infer(text)`, `loom_cli`) reads `loom.text.default_input`. With
  `"graphemes"` it calls `encode_graphemes`. With `"phonemes"` it does what it does today, which with a
  phonemizer in the file is ADR-145's path. A caller selects the other reading with an argument of the door,
  and the door refuses a reading the file cannot do.

### What the file does not carry

* **Normalization.** Number and date expansion is the caller's text front end, as ADR-145 decides for the
  phonemizer. A digit that is not in the grapheme table is skipped and counted.
* **Diacritization.** A voice trained on diacritized text needs diacritized input, and the engine has no
  diacritizer. The exporter refuses a voice whose config has `inference.add_diacritics: true`. A later ADR can
  declare the requirement when a voice needs it.
* **Casing.** phoonnx can change the case of the text before training and inference (`text_casing`: Python's
  `str.lower`, `str.upper` or `str.casefold` on the whole string). `str.lower` is not a map of one codepoint
  to one codepoint (`İ` gives two, and Greek final sigma depends on its position), and the engine has only
  such a map. The exporter accepts `text_casing: ignore` and refuses the other values. A later amendment can
  add a casing key with rules that the engine and phoonnx share.

### The exporter

The VITS export config reads a baked PhoneVITS checkpoint (`<stem>.baked.ckpt` and its `.json`) and writes the
keys above. The `loom.text.*` key goes through `TTSVitsExportConfig.contract()`. It refuses:

* an id gap or an id clash in either map, and a grapheme id below the last phone id;
* a grapheme that is not one NFC codepoint;
* a config with no `" "` in its phone map;
* a `text_casing` other than `ignore`;
* `fold_compounds: false` with a phone symbol of more than one codepoint, because the engine's span lookup
  matches the longest symbol;
* `inference.add_diacritics: true`;
* a config that declares a phone framing other than the one its `tokenizer.ggml.phoneme.*` keys state.

`check_ids_fit` covers the grapheme ids, because they index the same embedding table.

## Measured

`tests/ci/test_grapheme_vocab.cpp` reads texts with and without spans through two fixtures of pt-PT voice
configs. Each fixture has two configs (`text_casing: ignore` and `lower`) with the same phone table. The
phone table of the second fixture holds U+0303. The reference ids are the ids of the phoonnx PhoneVITS
tokenizer for each text as written (`tests/fixtures/phonevits_parity.json`,
`tests/fixtures/phonevits_nfd_parity.json`).

| Fixture | Config | Rows | Identical | Declared difference |
| :--- | :--- | :--- | :--- | :--- |
| first | `ignore` | 25 | 24 | 1 |
| first | `lower` | 25 | 24 | 1 |
| U+0303 phone | `ignore` | 10 | 7 | 3 |
| U+0303 phone | `lower` | 10 | 7 | 3 |

The ids of the `lower` rows are the tokenizer's ids for the text before casing, so the reader reads that text.

Two known differences in a span, both for input that is not written in the table's own symbols:

* phoonnx reads an unknown uppercase letter as its lowercase (`[[BOM]]` as `[[bom]]`).
* phoonnx splits an unknown precomposed character with NFD only when every codepoint of the NFD form is in
  the phone table. Otherwise it drops the character.

`PhonemeVocab` does neither, here or for other phone input, and skips the symbol. The declared rows:

| Text | phoonnx | Engine |
| :--- | :--- | :--- |
| `[[BOM]]` | `1, 11, 0, 21, 0, 19, 2` | `1, 2` |
| `[[bão]]`, `ã` precomposed | `1, 11, 0, 10, 0, 29, 0, 21, 2` | `1, 11, 0, 21, 2` |
| `[[BÃO]]`, `Ã` decomposed | `1, 11, 0, 10, 0, 29, 0, 21, 2` | `1, 29, 2` |
| `[[BÃO]]`, `Ã` precomposed | `1, 11, 0, 10, 0, 29, 0, 21, 2` | `1, 2` |

The decomposed `[[bão]]` gives the phoonnx ids by plain lookup, because a span is not normalized. phoonnx
reads the precomposed `[[BÃO]]` as its lowercase and then splits it.

The audio of the two runtimes is not compared yet: that needs a baked PhoneVITS checkpoint.

## Consequences

* **Positive:** phone input to a PhoneVITS file is read correctly by an engine that knows nothing of this ADR,
  because the phone table holds phones only.
* **Positive:** a PhoneVITS voice needs no phonemizer on a loom host, and a file can still carry one (ADR-145)
  for a caller who wants it.
* **Negative:** one more vocabulary class and one more reading in the text door.
* **Order:** this ADR, then the engine reader, then the exporter change (loom-exporter #103).
