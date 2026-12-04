---
type: adr
status: accepted
date: 2026-12-04
tags: [high-level-api, contract, fill-mask, embeddings, modernbert, ettin, engine, loom-py]
supersedes: []
---

# ADR-151: A Masked Language Model Answers Two Interfaces

## Context

The Ettin suite ([Epic-03](../epics/epic-03-model-coverage.md#the-ettin-suite-modernbert-as-encoder-and-decoder))
has ModernBERT encoders published as masked language models. Two things are done with such a file: filling the
`[MASK]`s in a text, which is what it was trained for, and reading the encoder's rows, which is what people
build a classifier or another head on. loom had an interface for neither, and one file had never answered more
than one interface: `ModelContract::interface_name()` is the modality pair, and a file declares one pair.

The user decided that an encoder file answers both, 2026-12-04.

## Options

For what a filled mask is, in the contract's terms:

1. **`text` out, so `text2text`.** Every host that finds a `text2text` file offers generation on it, and a
   bidirectional encoder cannot generate.
2. **`class` out, one answer per mask.** The classes are the file's own vocabulary.
3. **A new output kind.** It would be one more interface name for one more reading of a distribution over
   classes, which [ADR-062](adr-062-a-classifier-says-how-many-answers-it-gives.md) decided against for audio.

For the second interface:

4. **Two files.** Doubles the Hub repos and stores the encoder twice.
5. **A list of pairs in the contract.** Every reader of `loom.input.kind`/`loom.output.kind` would have to
   learn it.
6. **The entry points the file already lists.** `loom.entry_points` names the driver's functions, and
   `loom.output.embedding_dim` is already the width of an embedding row.

## Decision

Options 2 and 6.

1. **The pair is `text` to `class`, at a new granularity, `loom.output.granularity = "mask"`:** one distribution
   per `[MASK]` in the input. The task is `fill-mask`. There is no `loom.labels`: the class ids are token ids.
   The mask is `tokenizer.ggml.mask_token_id`, never a spelling.
2. **A text file that lists `embed` in `loom.entry_points` and declares `loom.output.embedding_dim` also answers
   `text2embeddings`**, one row per token. `ModelContract::interfaces()` returns every interface a file
   answers. `interface_name()` still returns the pair.
3. **Two graphs, `encoder` and `mlm_head`.** Both interfaces need the first. The head is the widest matrix in the
   file (hidden x 50368), and the driver runs it on the masked rows only.
4. **The driver returns `(id, probability)` pairs, best first, not the distribution**, which is where this leaves
   ADR-062. A VAD's row is two numbers and this one is 50368, so `loom.top_k_row` reduces it before it reaches
   Lua. The probabilities are a softmax over the whole row.
5. **Each mask is filled on its own.** One pass, no iteration between masks, as transformers' `fill-mask`
   pipeline does.
6. **Which row answers for a mask is measured at export and stored in the driver (`MASK_ROW`).** Ettin's six
   encoders retrained from decoders kept the decoder's one-token offset: the row before a mask predicts the masked
   word, and the mask's own row predicts the word after it. Over 59 masked words, `ettin-enc-from-dec-17m` is right
   on 69% one row early and on 0% at the mask; `ettin-encoder-17m` is right on 76% at the mask and 0% before it. No
   config key says which a checkpoint is, so `measure_mask_row` masks every word of four sentences and compares the
   two rows. Following transformers here would mean an answer of "." for "The capital of France is [MASK].": its
   fill-mask pipeline reads at the mask. The logits are transformers' either way; only the row differs.
7. **No pooling in the file or the engine.** `text2embeddings` returns every token's row, the framing tokens
   included, and loom-py's result has a `mean()`. These are base encoders, trained for no particular pooling, so
   one written into the file would be a claim the checkpoint does not make.
8. **An added token can swallow the whitespace before it** (`tokenizer.ggml.lstrip_token_ids`). ModernBERT's
   `[MASK]` does: "is [MASK]." is `is`, `[MASK]`, `.`. The rule runs before the ordinary added-token match, because
   this vocabulary also has added tokens that are runs of spaces, which would otherwise take them first.

## Consequences

* **A host that predates this refuses the file rather than misreading it.** loom-py 1.0.0 sees `text2class` and
  calls the token classifier, and the driver stops with `attempt to call field 'top_k_row' (a nil value)`.
* **The files need an engine with `loom.top_k_row`**, so they are published after the release that carries it.
  Embeddings alone would run on an older engine, but its tokenizer would put a space in front of `[MASK]`. Ettin's decoders use none of this and run on 1.0.0.
* An embedder with no second job (`loom.output.kind = "embeddings"`, text in) already works: `loom::text::embed`
  calls `infer` for it. A sentence-embedding model does claim a pooling, and would return one row
  (`granularity = "clip"`), which `embed` does not read yet.
* A BERT or RoBERTa masked LM needs its own wrappers in the exporter and nothing in the engine.
