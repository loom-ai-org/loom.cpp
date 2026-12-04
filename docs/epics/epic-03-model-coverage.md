---
type: epic
status: active
domain: model-coverage
last_updated: 2026-12-04
---

# Epic-03: Model Coverage

## 1. Context and Scope

The measure of the data-driven design is how cheaply a new architecture arrives. This epic covers which
models ship, which family template each belongs to, and the roadmap for the rest — with the standing
acceptance criterion that **a new family should need no engine work**.

**Thirty models are published** at
[huggingface.co/loom-ai-org](https://huggingface.co/loom-ai-org) as of 2026-09-17, every one of them
re-exported and card-gated for `1.0.0-rc10`; nothing exported and verified is waiting to be published.
**Family 11 is closed**: DAC, SNAC and EnCodec cover the uniform, multi-rate and recurrent shapes a
codec decoder comes in, and Qwen3-TTS's tokenizer adds the chunked-attention one. **Family 4 is closed
on three checkpoints**, covering the three architectures HF's `AutoModelForCTC` resolves. **Family 5 is
closed on two** — SenseVoice-Small and Paraformer-zh. Each is a single GGUF carrying its own
topologies, driver and — where the architecture has one — its vocabulary, with the two deliberate
exceptions where a codec is its own file ([ADR-022](../adrs/adr-022-dia-and-its-codec-stay-two-files.md)).

Two checkpoints are verified and deliberately **not** published, for different reasons.
`omniASR-CTC-300M-v2` is family 4's third structural witness: its own documented processor path
transcribes garbage and loom reproduces that exactly, so the export is right and the checkpoint's
declared front end disagrees with its weights. `bert-base-NER` is family 12's first checkpoint and
stays in the export sweep as a **structural witness only** — DistilBERT-NER was chosen as the
family's published English NER representative, and shipping both would put two cards on the Hub for
one task and one vocabulary. A family proves itself on several checkpoints and publishes one per
task; that is the rule these two are instances of, not an omission in either case.

## 2. Architectural Overview

### Shipped families

| domain | models | template |
|---|---|---|
| **Language** | Qwen3-0.6B-Base, LFM2-350M (monolithic *and* modular), SmolLM2-360M-Instruct, Gemma-3-270M-it, Ettin decoders (six sizes, 17M to 1B) | `causal_lm_export.py` |
| **Masked language model** | Ettin encoders and encoders from decoders (ModernBERT, six sizes each, 17M to 1B): fill-mask and embeddings from one file ([ADR-151](../adrs/adr-151-a-masked-language-model-answers-two-interfaces.md)) | `masked_lm_export.py` |
| **ASR — NeMo encoders** | Conformer-CTC-small, Parakeet-TDT-0.6B, Parakeet-RNNT-0.6B, GigaAM v3, Nemotron 3.5 ASR Streaming 0.6B (language-prompted, 40 locales), Nemotron-Labs-Unified-ASR 0.6B (offline mode of the unified offline/streaming FastConformer RNN-T, 25 European languages, language prompt folded into an embedding row; NeMo 3.0) | `nemo_asr_export.py`, `transducer_export.py`, `nemotron_asr_export.py`, `nemotron_unified_export.py` |
| **ASR — Zipformer** | Zipformer small, Zipformer small streaming (upstream's chunk loop in the driver, [ADR-097](../adrs/adr-097-a-streaming-checkpoint-runs-its-chunk-loop-behind-the-one-pass-door.md)) | `zipformer_export.py`, `zipformer_streaming_export.py` |
| **ASR — CNN + transformer + CTC** | any HF `*ForCTC` (HuBERT, data2vec-audio, wav2vec 2.0) | `ctc_asr_export.py` |
| **ASR — SANM / FunASR** | SenseVoice-Small | `sanm_asr_export.py` |
| **ASR — SANM + CIF** | Paraformer-zh | `paraformer_export.py` |
| **ASR — encoder-decoder** | Whisper-small, Moonshine Streaming tiny and small, Moonshine (v1) tiny | `whisper_export.py`, `moonshine_export.py`, `moonshine_v1_export.py` |
| **ASR — composition** | Qwen3-ASR-0.6B, Granite-Speech-4.0-1B, LFM2.5-Audio-1.5B (speech to text; the first hybrid conv/attention LM in the family), oruk-loop-153M (Qwen3-ASR-1.7B distilled into two looped stacks: the loop kept, the vocabulary remapped to its 36,974 kept tokens, long audio cut at quiet points, [ADR-094](../adrs/adr-094-a-speech-lm-recognizer-is-cut-at-quiet-points-and-its-cache-holds-one-piece.md)) | `speech_lm_export.py`, `lfm25_audio_export.py`, `oruk_loop_export.py` |
| **ASR — streaming decoder over codec codes** | Kyutai STT 1B en-fr (run as Kyutai's `moshi` runs it, [ADR-068](../adrs/adr-068-kyutai-stt-follows-moshi-not-the-transformers-port.md); a ring KV cache, [ADR-066](../adrs/adr-066-a-uniform-sliding-window-is-a-ring-kv-cache.md)) | `kyutai_stt_export.py` |
| **TTS — flow matching** | Matcha-TTS, SupertonicTTS, F5-TTS | `flow_matching_export.py`, `f5_tts_export.py` |
| **TTS — other** | Kokoro-82M, StyleTTS2, VITS (piper), Vaniq-Edge (upstream VITS, 24 kHz) | `multi_phase_export.py`, `vits_export.py` |
| **TTS — tiny distilled students** | sanoTTS: 26 piperlite voices (0.51M-1.83M, 14 languages) and 2 nano voices (heart, heart-nano), from upstream's GPL scripts in a pinned clone ([ADR-070](../adrs/adr-070-a-gpl-upstream-is-a-reference-not-a-dependency.md)); Vocetta2 276K / 500K / 1M (the nano line re-trained, MIT); AuroraTTS-100K (a BiGRU and a harmonic-plus-noise DSP synthesizer, no neural vocoder); tiny-voca (4.5M, two voices, a source-filter head whose pulse train splits at the frame -- float64 phase per frame from the driver, the rest in the graph -- dizione phonemes, [ADR-133](../adrs/adr-133-tiny-voca-renders-its-pulse-train-in-the-driver-and-speaks-a-sentence-at-a-time.md), [ADR-134](../adrs/adr-134-tiny-voca-splits-its-pulse-train-at-the-frame-and-draws-torch-noise-in-the-engine.md)); Paradee 1.3 (7.88M, Kokoro distilled: eight of its voices in English, Hindi, French and Spanish; Kokoro's own text side and AdaIN trunk at smaller widths through Kokoro's phases, and a frame-rate source-filter head whose sine-bank phase the driver carries per frame, [ADR-135](../adrs/adr-135-paradee-reuses-kokoros-phases-and-carries-its-voices-as-rows.md)); kale-tts-1-tiny (45.7M, ten designed voices: an Ettin ModernBERT word encoder and K20Text in place of ALBERT, the Kokoro-fine-tuned teacher's predictor, Paradee's source-filter head; exported from the PyTorch release with kale-tts-1-base as its teacher, and upstream's JavaScript front end as the `kale_tts` tokenizer kind, [ADR-142](../adrs/adr-142-kale-tts-runs-its-javascript-front-end-in-the-engine.md)) | `sanotts_export.py`, `vocetta2_export.py`, `auroratts_export.py`, `tiny_voca_export.py`, `paradee_export.py`, `kale_tts_export.py` |
| **TTS — mel AR + HiFi-GAN** | SpeechT5 (`microsoft/speecht5_tts` + `speecht5_hifigan`) | `speecht5_export.py`, `speecht5_voices.py` |
| **TTS — LM hidden rows + Vocos** | Soprano-1.1-80M (text front end: the reference's regexes run by `loom::PyRegex`, [ADR-067](../adrs/adr-067-a-regex-rule-table-ships-its-reference-patterns.md)) | `soprano_export.py` |
| **TTS — masked diffusion over codec codes** | OmniVoice (k2-fsa, 600+ languages: a bidirectional Qwen3-0.6B unmasking eight HiggsAudio-v2 codebooks in 32 steps, the codec's decoder and its encoder in the same file; voice design and cloning; [ADR-131](../adrs/adr-131-omnivoice-ships-as-one-file-and-streams-a-text-chunk-at-a-time.md)) | `omnivoice_export.py` |
| **TTS — LM + depthformer codes + LFM2 detokenizer** | LFM2.5-Audio-1.5B (text to speech, four voices as voice files) | `lfm25_audio_export.py`, `lfm25_audio_voices.py` |
| **Token classification** | any HF `*ForTokenClassification` (BERT-NER, DistilBERT-NER) | `token_classification_export.py` |
| **Audio classification / embedding** | TitaNet-large (speaker embedding), MarbleNet frame VAD, Silero VAD v6, ECAPA-TDNN VoxLingua107 (language id), pyannote segmentation-3.0 | `audio_classification_export.py` |
| **Audio codec (decode)** | DAC-44kHz, SNAC-24kHz | `audio_codec_export.py` |
| **Audio codec + recurrence** | EnCodec-32kHz | `encodec_export.py` |
| **Audio codec + chunked attention** | Qwen3-TTS-Tokenizer-12Hz | `qwen3_tts_export.py` (companion) |
| **Audio codec + blocked attention, stereo** | MOSS-Audio-Tokenizer-v2 | `moss_audio_tokenizer_export.py` |
| **Text → codec tokens** | Dia-1.6B, Qwen3-TTS-12Hz-0.6B-Base, MOSS-TTS-Local-Transformer-v1.5, Audio8-TTS-Realistic-0.6B | `dia_export.py`, `qwen3_tts_export.py`, `moss_tts_export.py`, `audio8_tts_export.py` |
| **Text → music codec tokens** | MusicGen Small (decodes through EnCodec-32kHz) | `musicgen_export.py` |
| **Text encoder-decoder** | flan-t5-small (and every `model_type: t5`) | `t5_export.py` |
| **Translation LM** | PLaMo 3 translate 0.8B (PFN; sliding-window + full layers, YaRN, MQA, its own unigram tokenizer, a PFML3 prompt built by the driver, [ADR-132](../adrs/adr-132-plamo-translates-through-a-prompt-its-driver-builds.md)) | `plamo_export.py` |

The two LFM2 entries are the *same checkpoint exported two ways*, which is how the engine's two
decomposition paths stay honest about producing the same model.

Each ASR model takes a **raw waveform**: the mel front end is inside the graph, not in front of it.

### The composition template, and why it was cheap

The audio-encoder + projector + causal-LM family is the largest group on the roadmap — ~19 converters,
~36 models. The finding that made it cheap: **the prompt needs no concatenation anywhere.**

"Inject audio embeddings into the prompt" reads as though something must build one `inputs_embeds` out
of text and audio embeddings, which would need a backend-side concatenation of two retained tensors —
an engine op that does not exist. It is not needed. Attention is causal and the decoder is KV-cached,
so a call at `n_past = k` over `n` rows writes cells `[k, k+n)` and attends over `[0, k+n)`: **feeding
a prompt as N successive cached calls is the same arithmetic as feeding it concatenated.** Measured
against HF before any component was written. `PromptSegments` is that walk, and it stops one segment
short so the final text segment is the decode loop's own first iteration.

### The family-3 template contract

A leaf owns the encoder; segmented prefill needs no concat; chunk arithmetic is per-model
(Qwen3-ASR 1 s / 13 frames, Granite 12 s / 120).

### Family 12, and what a family is supposed to cost

Family 12 — BERT-family token classifiers, `text` in and one class per token out — is the roadmap's
smallest template and the first non-audio task, and it is here as the **measurement of the acceptance
criterion** rather than for its coverage. It needed no new engine primitive: `WordPieceVocab` already
read its vocabulary, and `loom.argmax_rows` already performed its reduction (built for Conformer-CTC's
frame-wise head in P4.0.17). Its whole orchestration is one component — `TokenLabelsEpilogue`, which is
`CtcGreedyEpilogue` with the collapse removed, because for a token classifier the alignment between row
*i* and token *i* IS the answer. The synthesized driver is five lines.

It also proves the registry off audio. `loom.task = "token-classification"` with
`loom.output.kind = "class"` is the first export whose contract's non-audio half is exercised end to
end, and it turned `Text2Class` from a `_Planned` interface into an answered one
([ADR-013](../adrs/adr-013-one-door-per-task.md)).

What it did cost is one door in the engine, `loom::text::classify` — per-TASK by the §2 rule of
[HIGH-LEVEL-API](../HIGH-LEVEL-API.md), because whether the framing tokens an encode adds come back
labelled is a policy two hosts would otherwise decide independently. And one tracing rule, recorded as
[ADR-019](../adrs/adr-019-family-12-needs-no-attention-mask.md): **every tensor the model needs is
derived from an input, never computed from `.shape[1]`** — the mask, `token_type_ids` and
`position_ids` alike, because `transformers` computes all three from the Python-level sequence length
and a traced graph bakes each of them.

**It is the first family here proved on a second, structurally different checkpoint**, which is what
the "modular-export generality is unproven" item asks of a template and what this one now has.
DistilBERT has no token-type embeddings, no `position_ids` argument and `.transformer` where BERT has
`.encoder`; the template absorbs all three by reading `base.forward`'s signature rather than its name,
and the two exports produce identical graph inputs and identical drivers. The first version of ADR-019
generalised from BERT alone and was falsified within a day, which is the argument for the second
checkpoint stated as cheaply as it can be.

Verified against `transformers` on the tensor rather than on the argmax (the *tensor oracle, not token
oracle* standing rule), over 138 tokens: max |Δ| 1.24e-05 (BERT) and 5.72e-06 (DistilBERT), worst
sentence cosine 0.99999988 for both, 138/138 argmax, and the engine's own WordPiece encode identical to
HF's ids. The sabotage arm — the same graph against a different sentence's reference — reads 11.94 and
9.54.

#### The third checkpoint, where the TOKENIZER was the new thing (2026-09-04)

BERT and DistilBERT are structurally different **encoders** and the same WordPiece vocabulary with the
same CoNLL-03 head, so what the first two checkpoints left untested was the other half of the door.
`oliverguhr/fullstop-punctuation-multilang-large` — XLM-R, SentencePiece Unigram, 250,002 pieces, a
punctuation-restoration head — is the third, and it moved nothing in the template and two things
either side of it.

**The tokenizer half cost one reader.** A fairseq-derived checkpoint's ids are not its protobuf's piece
order: `transformers`' converter re-heads the vocabulary and shifts every piece by one, so writing the
proto verbatim yields a file that loads, decodes to readable text, and is off by one against the
embedding table everywhere. The fix is to read the ids off the `tokenizer.json` the checkpoint already
ships and keep the piece TYPES and the normalizer from the protobuf —
[ADR-027](../adrs/adr-027-the-protobuf-owns-pieces-the-fast-tokenizer-owns-ids.md), whose seam
(`tokenizer.json`'s presence) is why the six NeMo SentencePiece models in the sweep are byte-identical.
Engine encode now matches `AutoTokenizer` on 8/8 multilingual sentences including the `<s> … </s>`
framing. **No engine change**: `loom::Vocab`'s UGM Viterbi already did all of it, and had simply never
been handed a vocabulary this family produced.

**The template half cost three lines and a retro.** XLM-R numbers positions from `padding_idx + 1`, so
the family's 0-based `loom.range(0, n_tokens)` read two rows of the position table that were trained as
padding — max |Δ| 7.040 in the logits with **24 of 27 argmaxes still agreeing**
([Retro-039](../retros/retro-039-position-zero-was-not-row-zero.md)). `_position_offset` reads it off
the table's own `padding_idx`, the wrapper adds it, and the artifact's contract is unchanged for every
member. The same offset shortens the family's cap: XLM-R's 514-row table serves 512 tokens.

**The engine half cost one KV in one list.** `loom::text::classify` strips the framing an encode added,
and read BOS/SEP/PAD only — so a SentencePiece checkpoint's trailing `</s>` came back labelled. The
framing is per-TOKENIZER, not per-task.

Verified the same way as the first two, over 70 tokens: max |Δ| **4.196e-05**, cosine 0.999999973,
70/70 argmax, sabotage arm 17.49. The larger delta than BERT's is the model — 24 layers at width 1024
against 12 at 768.

### The Ettin suite: ModernBERT as encoder and decoder

The user's pick, 2026-12-04. jhu-clsp trained ModernBERT's architecture as an encoder and as a decoder on the same
data, in six sizes from 17M to 1B parameters, and then retrained each decoder as an encoder (`enc-from-dec`). That is
18 checkpoints with one tokenizer and two graphs. MIT. Upstream's fourth group (`dec-from-enc`) is the decoders'
architecture and was not asked for.

**The decoders go through the generic causal-LM path**, and needed two corrections there. Both were silent:

* **The local attention window was lost.** `config.json` says `local_attention: 128` and transformers' config class
  derives `sliding_window = 64` from it. `_attention_windows` read the raw file, found no window, and exported every
  local layer as full attention. Over the first 64 positions that file matches transformers to 5e-5, and past them it
  picked another token at 90 of 176. The exporter now reads the config as transformers loaded it. No other causal LM
  here resolves differently.
* **The pretokenizer fell back to `qwen2`.** The tokenizer is ModernBERT's without the closing `[SEP]`, and the hash
  that identifies it covers the framing ids.

**The encoders are a new family, `masked_lm_export.py`**: an `encoder` graph and an `mlm_head` graph, two interfaces
([ADR-151](../adrs/adr-151-a-masked-language-model-answers-two-interfaces.md)), and dense `ATTENTION` nodes over an
in-graph mask. The band is built from `position_ids`, because the library's is built from the traced length.

**The encoders from decoders predict a masked word one row early.** Upstream's retraining kept the decoder's offset.
The exporter measures it and the driver reads the right row (ADR-151, decision 6). transformers' fill-mask pipeline
does not, and answers "." for "The capital of France is `[MASK]`."

Against transformers 4.57.6 in float32, on real text (the encoders at 12, 64, 65, 66, 130 and 400 tokens; the
decoders on 240 tokens, one at a time through the cache and after a 100-token prefill), every argmax is equal:

| Size | F32 file | Encoder | Encoder from decoder | Decoder |
|---|---|---|---|---|
| 17m | 69 MB | 3.3e-5 | 8.6e-5 | 5.3e-5 |
| 32m | 130 MB | 2.3e-4 | 1.2e-4 | 7.2e-5 |
| 68m | 276 MB | 6.0e-4 | 1.4e-4 | 3.7e-5 |
| 150m | 601 MB | 5.3e-4 | 1.8e-4 | 1.8e-4 |
| 400m | 1.59 GB | 2.9e-4 | 1.8e-3 | 1.0e-4 |
| 1b | 4.13 GB | 6.7e-5 | 1.6e-4 | 3.5e-5 |

The numbers are the largest logit difference over every length and row; the largest logits are 24 to 63. The two
largest are rounding at one token each, checked on the hidden states against the same weights in float64:
`enc-from-dec-400m` at 400 tokens is off by 7.7e-4 in loom and 1.3e-3 in transformers' float32, and `encoder-68m` at
65 tokens by 1.2e-3 in loom and 4.7e-3 in transformers.

The tokenizer agrees with transformers on 6400 texts, half of them built from markers, whitespace and Unicode edge
cases. `tests/gate/test_e2e_ettin.cpp` holds one 17M file of each group to transformers' numbers on 200-token prompts.

### Family 11, and the bug that had no symptom

Family 11 — neural audio codec decoders, `audio_codes` in and a waveform out — is family 10's
connector: an AR codec-token LM (~20 models whose LM half already exports) emits integers and is
silent without it. DAC is the first leaf.

Like family 12 it needed **no new engine primitive** — the whole decode path lowers to ops the
dialect already had, because the HiFi-GAN/iSTFT half was exported inside families 7/8/9 and Snake
decomposes into Kokoro's SnakeBeta ops. And like family 12, the real work was tracing rather than
architecture. Two findings worth carrying to the next codec:

* **The RVQ loop is a graph fact and unrolls**, correctly: `from_codes` is a Python loop over N
  codebook lookups, and N is a property of the checkpoint, not of the input. No hparam the driver
  reads, no Lua loop.
* **The dynamic axis broke on a rank-reducing slice.** `audio_codes[:, i, :]` drops the codebook axis,
  and the exporter's shape walk bailed on any squeezing slice — so the length came back as a literal
  `1`, and every transposed convolution downstream was cropped to `(1-1)*stride + kernel - pad`.
  **Nothing raised.** The export succeeded, the audio was correct, and the model returned one frame's
  worth of samples for every input. It is the sharpest instance yet of the standing lesson: an export
  that runs is not an export that works, and the only thing that catches this class is asserting on
  the emitted shapes rather than on the call.

Verified against `transformers` on the waveform, on real speech at two clip lengths: max |Δ| 1.85e-04
(2 s) and 2.22e-04 (5 s), cosine ~1.0. Sabotage arm — the same graph against a different clip's
reference — 1.14.

#### EnCodec: both blockers closed, and a third that was never named

**Shipped 2026-09-12.** The scoping below was written before the work and is kept because it was
half right in an instructive way: the two blockers it named were real, and neither was where the
difficulty actually lay.

* **Blocker 1 (dynamic padding) was one line, and is now PROVED rather than argued.** All 10
  `EncodecConv1d` on the decode path have stride 1 and their extra padding is 0 at every length, so
  the patch is a constant — re-derived from the real modules by
  `tests/ci/test_encodec_export.py` every run rather than trusted from a comment.
* **Blocker 2 (the LSTM) needed no new machinery at all.** `RecurrentPhase` has traced a stacked
  `nn.LSTM` into per-timestep cell topologies since Parakeet's prediction network, and
  `loom.run_recurrent` runs one in C++. What was missing was the DRIVER-side call, now `RecurrentCall`
  — one Lua call per layer, where `run_bi_lstm` loops timesteps in Lua.
* **The blocker nobody named cost the most.** EnCodec crops with `x[..., left : shape[-1] - right]`,
  and MIL retires its symbolic algebra through a shape-derived slice — `8*is0 + 8` in, a fresh opaque
  `is118` out. The exporter's rule for an unknown symbol is to substitute the root axis, so a crop that
  should read `8*n_codes + 2` was emitted as `n_codes + 2` and the model decoded 4 seconds of audio
  into 200 samples. No error anywhere. [Retro-044](../retros/retro-044-mil-retires-the-algebra-and-the-walk-substitutes-the-root.md)
  has the two-part fix and the general lesson.

**One engine change: `ELU`** — EnCodec's SEANet decoder activates with it where every vocoder in
families 7-9 uses LeakyReLU. `ggml_elu` already existed unexposed, so it is one registration, one
topology rule (guarding `alpha != 1`, which ggml's is fixed at) and one line in the shape walk.

**The contract is unchanged and the export shape is not**, which is
[ADR-030](../adrs/adr-030-a-task-is-a-contract-not-an-export-shape.md): the task fixes
`audio_codes -> audio`, and whether that is one traced graph or three phases around a C++ loop is
the family's own business. `audio-codec` now declares the root base class for the same reason
`automatic-speech-recognition` does.

Verified against `transformers` on the waveform, at 32 kHz: max |Δ| **5.07e-07**, cosine 1.000000, the
exact sample count (`n_frames * 640`), sabotage arm 0.55, and the ASR oracle reading the clip back.
4 s of audio decodes in 1.7 s on the two-core dev box, the LSTM loop included.

*The original scoping, kept for the record:*

* **coremltools refuses its convolution padding** once the frame axis is dynamic — `Dynamic padding
  for n-dimensional tensors is not supported`, because `EncodecConv1d` pads by a length-derived
  amount. It is the same limitation that keeps Supertonic's text axis static
  ([Retro-005](../retros/retro-005-supertonic-fixed-text-length.md)). Tractable: every decode-path
  convolution is stride 1, where the extra padding works out to exactly 0, so patching it to a
  constant should be sound — but a wrong pad is a silent output shift rather than an error, so it has
  to be proved per stage.
* **Its decoder contains a 2-layer LSTM over the time axis.** DAC's is purely convolutional. A
  flattened trace unrolls the LSTM at the traced length and bakes it, so this is a
  `ScriptedLoop`/`run_recurrent` export rather than the four-line `Flattened` one. The machinery
  exists — StyleTTS2's BiLSTM already goes through it — and what is missing is wiring this family to
  it.

The half that is already done: `CodecFamily.decode` knows EnCodec's chunked
`(audio_codes, audio_scales)` signature and `[chunks, batch, n_q, frames]` layout, and `geometry`
knows its config spellings, which differ from DAC's in every field but `codebook_size`. Both are
pinned by tests so they cannot rot while the blockers stay open, and the recognizer **detects** an
EnCodec directory and raises naming both reasons — detection is what makes the failure sayable at all.

**This is why the composition target changed.** MusicGen was picked for its small LM and would have
dragged in this codec; Dia decodes through DAC, which is done, so it costs the LM half only.

#### The second leaf was SNAC, and the layout claim held

SNAC 24 kHz shipped 2026-09-11 and is the leaf Epic-03 had named for the purpose: `vq_strides =
[4, 2, 1]` puts its three codebooks at three different frame rates, which is what tests whether "codes
in, frame-major" survives a multi-rate codec. **It survives**, with the row read as the coarsest
codebook's frame — `sum(coarse // stride)` ids wide, 7 here, level-major — which is `n_codebooks`
exactly when every stride is 1, so DAC is the same formula rather than a second branch.
[ADR-029](../adrs/adr-029-a-multi-rate-codec-keeps-one-row-per-coarsest-frame.md) records that and the
two consequences a caller sees: `codec.n_codebooks` is code streams per frame (7 for 3 codebooks), and
`codec.frame_rate` is the rate of the rows (11.72 Hz, not the codec's own 46.875).

**No new engine primitive, again** — the third family in a row. The decode path lowers to convolutions
(depthwise and transposed), `SIN`/`SQR` and the `REPEAT` that carries `from_codes`' `repeat_interleave`
back up to the finest rate. What it cost outside the family was one export dependency (`snac` is its
own MIT package, imported lazily), two class-level patches — `Snake1d`, whose `@torch.jit.script` body
reshapes through `x.shape[i]` and does not convert, and `NoiseBlock` — and **the family's first
stochastic leaf**.

That last one is the engine-adjacent part, and it needed no engine change either: a topology is a pure
graph and cannot draw, but the Lua bridge has had `loom.seed_rng`/`loom.gaussian_array` since VITS, so
the noise became four graph INPUTS the synthesized driver draws at `multiple * n_codes`. `DriverInputs`
gains a `NOISE` binding kind beside `POSITION` and `MASK` — named by the export rather than by input
name, because the length ratio is not recoverable from a name — and any future family with a
stochastic leaf gets it free. The driver also accepts the arrays from the caller, which is what keeps
the oracle exact on a stochastic model.

**The noise was dropped first, on measurements, and put back after a listening test** — the export
shipped the conditional mean until a listener called it *"less sharp, slightly more artificial"*.
ADR-029 carries both halves and [Retro-043](../retros/retro-043-the-band-was-20db-down-and-audible.md)
the lesson: a band 21 dB down is not an inaudible band.

It also paid for itself outside family 11 entirely. The first export matched at cosine 0.999998 and
was wrong: coremltools lowers `reciprocal` to an op whose epsilon defaults to 1e-4, and Snake's
`1/alpha` had folded to `1/(alpha + 1e-4)`. That is fixed in `torch_patches.py` for every model this
pipeline will ever trace — [Retro-042](../retros/retro-042-a-converters-op-default-changed-the-function.md),
which also records the f32-vs-f64 arm that told a defect from float noise.

Verified against the package's own decode on real speech, both sides given the same noise: max |Δ|
**1.20e-06**, cosine 1.000000, the exact sample count (`n_rows * 4 * 512`), and the ASR oracle reading
22/22 words. Sabotage arm — the same graph against a reversed-code reference — 1.07. Three further
checks the stochastic half needs: a different draw moves the waveform (8.4% relative RMS, so the noise
is load-bearing), two runs at the default seed are bit-identical, and a named seed differs from the
default.

#### The fifth leaf was MOSS-Audio-Tokenizer-v2: no convolutions, stereo, and a window no chunk can cover (2026-09-25)

MOSS-Audio-Tokenizer-v2 (`OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`, Apache-2.0) is the codec MOSS-TTS
emits codes for, and it is the first member of this family with **no convolution at all**. Its 32
residual-LFQ codebooks at 12.5 Hz go through six causal transformer stacks: 32 layers at 12.5 Hz, then
five 12-layer stacks, each at twice the previous rate, up to 400 Hz. Patch reshapes join the stacks,
and each stack attends inside a window: 125 frames at 12.5 Hz, and 400 positions from the 50 Hz stack
up. The output is **48 kHz stereo**, modelled as one interleaved `L R L R` stream.

**It takes the family's third call shape, and ADR-034's is not an option.** The reference's streaming
decode is the same function as one whole-sequence pass (1.1e-06 apart). A chunk that re-decodes 8 s
of left context is still **48%** away, because 92 layers of stacked windows reach far past any context
a chunk could carry. So it is one call. What makes one call affordable is that the attention is
**blocked**: each block of `m · 2^stage` positions gathers only the key blocks its window can reach.
The window is one constant mask, memory is linear in the clip, and the driver pads the frame count to
whole blocks (`PaddedCodecCall`). [ADR-049](../adrs/adr-049-a-codec-whose-windows-outrun-any-chunk-decodes-in-one-blocked-call.md)
has the options and the measurements.

**Two things a host now reads off a codec file**
([ADR-050](../adrs/adr-050-a-codec-declares-its-absent-id-and-its-channels.md)):

* `codec.absent_code`: the quantizer is folded into one table with an all-zero row per codebook, so
  an LM emitting fewer codebooks than the codec has (MOSS-TTS: 12 of 32) decodes through the same
  file. loom-py fills narrow rows with that id.
* `channels`: `ModelContract`, `Audio` and `loom_cli` all learned that audio can be interleaved stereo.

**No engine primitive**, which makes six family-11 leaves in a row. The cost was in the exporter:
the in-projection split into Q/K/V and pair slices rather than indices, both
because an integer select lowers to a view that keeps its unit axis; the gather index computed in
float and cast, because an integer weight is written as F32; and one silent failure,
[Retro-060](../retros/retro-060-a-sequence-at-axis-zero-was-read-as-a-batch.md), where the first
stack's length sat at axis 0 and was read as a batch size of 1.

**Verified** against the reference's own decode on 30 s of real speech: max |Δ| **2.6e-06**, relative
RMS **1.2e-06** at all 32 codebooks, and **1.3e-06** for the 12-codebook prefix MOSS-TTS emits. The
sabotage arms are 1.43 and 0.36. The engine decodes 30 s in 125 s on the 2-core dev box, where PyTorch
takes 116 s. The F32 GGUF is 4.3 GB (the decode half only; the encoder is not exported), and its peak
export RSS is 12.3 GB.

### Family 4, and the attribute nobody was reading

Family 4 — a convolutional feature encoder over the RAW waveform, a transformer, and one linear CTC
head — is wav2vec 2.0, HuBERT, data2vec-audio and everything fine-tuned from them. The roadmap's
estimate was "family-1-shaped once the encoder template generalizes past NeMo, and it needs no new
head at all" (`EXPORT-ROADMAP.md` ordering note 6). **The head half was exactly right and the
generalization half did not happen**, which is worth stating because it is the second time a family's
cost was misplaced by the same kind of reasoning.

The head is free. `CtcGreedyBuilder` is reused verbatim, `loom.argmax_rows` already existed, and the
synthesized driver is family 1's five statements with a different blank id. The *encoder template* is
not shared at all: family 1's `build_trace` is a NeMo-shaped `(input_signal, input_signal_length)`
pair around a mel front end, and this family has neither a mel front end nor a length argument. So
`ctc_asr_export.py` is a sibling template rather than a leaf of `nemo_asr_export.py`, and what the two
genuinely share is the epilogue — which is the honest reading of "family-1-shaped".

Four things are this family's own.

* **The waveform normalization is part of the model and is NOT in the checkpoint's `forward`.** Every
  member ships `do_normalize: true` in its `preprocessor_config.json`, and `Wav2Vec2FeatureExtractor`
  applies `(x - x.mean()) / sqrt(x.var() + 1e-7)` before the model sees a sample. Family 1's standing
  rule is that the front end is INSIDE the graph — it is what lets a host hand the engine a waveform
  and nothing else — so the wrapper does it, with the same population variance and the same epsilon.
  Omitting it neither raises nor changes a shape: it feeds a correctly-shaped graph audio at the wrong
  scale, and a checkpoint trained on normalized input transcribes plausible nonsense from it.
* **The blank is the tokenizer's `pad_token` and its id cannot be derived from the class count.**
  NeMo's convention is "last class"; HF's is row 0. They disagree at both ends, and `pad_token` is not
  always spelled `<pad>` — see [ADR-033](../adrs/adr-033-a-decode-only-table-is-still-a-vocabulary-family.md).
* **The attention mask is omitted, and that is what keeps the length dynamic.** This is
  [ADR-019](../adrs/adr-019-family-12-needs-no-attention-mask.md) one modality over: a family whose
  door hands the model exactly the samples the caller recorded has no padding to describe, and
  `_get_feature_vector_attention_mask` builds its frame count from a Python-level `.shape[1]` that a
  trace bakes. `attn_implementation="eager"` for family 12's reason as well.
* **One engine reader, `CtcVocab`** — the CTC character table, decode-only, `tokenizer.ggml.model ==
  "ctc"`. ADR-033 is why it is a tag of its own rather than a `"t5"` file with the delimiter rewritten,
  and why a vocabulary reader is not the kind of engine work the acceptance criterion is about.

**And the cost that was in none of the scoping: the exporter had been mislabelling grouped
convolutions as depthwise since the first export.** `groups > 1` is not "depthwise" — depthwise is
one input channel per output channel — and the two coincide at both ends of the range, so eight
families' worth of dense and genuinely-depthwise convolutions never separated them. A
`Wav2Vec2PositionalConvEmbedding` is `groups=16` over 768 channels, the first model in the zoo that
sits in the middle, and it aborted the engine inside `ggml_im2col` naming neither the op nor the
model. `CONV_1D` honours `groups` now (G slices re-entering the same op, one `ggml_concat`), `CONV_1D_DW`
rejects a kernel that is not depthwise, and the exporter reads the kernel's own shape. The second half
of that fix is the sharper lesson —
[Retro-046](../retros/retro-046-groups-greater-than-one-was-read-as-depthwise.md).

Verified against `transformers` on the LOGITS rather than the transcript, over 11 s of real speech
(549 frames), on **three structurally different checkpoints**:

| checkpoint | class | max \|Δ\| | cosine | argmax |
|---|---|---|---|---|
| `data2vec-audio-base-960h` | `Data2VecAudioForCTC` | 1.87e-03 | 0.999999821 | 549/549 |
| `hubert-large-ls960-ft` | `HubertForCTC` | 1.73e-03 | 0.999999881 | 549/549 |
| `omniASR-CTC-300M-v2` | `Wav2Vec2ForCTC` | 5.45e-04 | 1.000000000 | 549/549 |

Sabotage arm — one checkpoint's engine output against another's reference, same shape — 32.7. The
deltas are larger than family 12's 1e-05 and the f64 arm is what says why rather than assuming: torch's
own f32 is **7.0e-04** from the same model at f64 and loom is **1.2e-03**, the same order, over a graph
that is seven strided convolutions and 12-24 transformer layers deep across 176,000 samples.

The three differ in the three places a branch could have been needed and was not: HuBERT's
`feature_projection` returns a bare tensor where the other two return a pair, data2vec's positional
convolution is five stacked kernel-19 layers where the others have one kernel-128 layer with an
odd-padding trim, and omniASR carries a 10,288-piece multilingual vocabulary with a literal space as
its word delimiter against the other two's 32 characters and `|`.

**`omniASR-CTC-300M-v2` is verified and NOT shippable, and the reason is the checkpoint.** It is
scale-sensitive: its own documented `AutoProcessor` path (which normalizes) transcribes `م` for
English speech, while the same audio un-normalized transcribes correctly. loom reproduces `transformers`
exactly on it — including on the broken arm, which is what the 5.45e-04 above measures — so the export
is right and the checkpoint's declared front end disagrees with its weights. Kept as the family's third
structural witness; not published.

### Family 5, where the estimate was wrong the same way twice and the cost was somewhere else

Family 5 — a kaldi-fbank front end, a low-frame-rate stack, an SANM encoder (self-attention with a
depthwise FSMN memory block beside it) and one linear CTC head — is SenseVoice, Paraformer and the
FunASR checkpoints around them. **Its first leaf, `SenseVoiceSmall`, shipped 2026-09-15**:
`sanm_asr_export.py`, one recognizer claiming a FunASR directory whose `config.yaml` declares
`model: SenseVoiceSmall`.

The roadmap scoped this family with the same sentence it scoped family 4 with, and the correction
family 4 wrote down applies again unchanged: **the CTC epilogue is free and the encoder template is not
shared**. `CtcGreedyBuilder`, `loom.argmax_rows` and the five-statement driver are family 1's, reused;
`blank_id = 0` costs nothing because `ctc_blank_id` has been a parameter since family 4. Three siblings
now share one epilogue and no trace.

**What was NOT in any estimate is that the front end had to be rebuilt.** FunASR's `WavFrontend` calls
`torchaudio.compliance.kaldi.fbank` and then `apply_lfr`, and neither traces: the first frames with
`as_strided` over strides computed from `.shape[0]`, the second pads the frame sequence at the end by an
amount that depends on the frame count modulo the LFR stride. Both are rebuilt in ops whose shapes are
derivable, and the rebuild is exact rather than approximate because **kaldi's per-frame work is all
linear** — DC removal, pre-emphasis, windowing and zero-padding compose into one constant matrix, so
the framing becomes a single strided convolution whose kernel that matrix is. The real DFT is two
matmuls (`|X|² = (Cx)² + (Sx)²`), which is how the complex intermediate that blocks `torch.stft` one
family over never has to exist. The LFR stacking is `lfr_m` depthwise convolutions and a concatenation.
Verified against `torchaudio` at 218 lengths covering every residue of the frame count, worst relative
error 6e-6, zero shape mismatches — and at f64 the two agree to 3.7e-07, which is what says the f32 gap
is accumulation.

**The reference front end is stochastic by default, and that had to be found before anything could be
graded.** `WavFrontend`'s `dither` defaults to kaldi's `1.0`, so FunASR's own pipeline adds Gaussian
noise to the waveform before every fbank and does not transcribe a file the same way twice at the bit
level. The exported model is the `dither=0` model; the oracle forces it to 0 on the reference side.
This is [Retro-032](../retros/retro-032-one-seed-is-not-an-asr-oracle.md)'s rule arriving one family
later and one stage earlier — the randomness is in the FEATURES, not the sampler.

**Two of the four prompt rows are knobs, so the prompt is a graph input.** `SenseVoiceSmall.inference`
prepends four rows of a 16-entry embedding table to the features: a language id, two fixed
event/emotion queries, and a text-normalization id. Text normalization is not cosmetic — `withitn`
returns *"And so my fellow Americans ask not what your country can do for you, ask what you can do for
your country."* where `woitn` returns the same words lowercase and unpunctuated — so baking it would
ship a model that can never punctuate. `prompt_ids` is therefore the graph's second input, after the
waveform so the root-axis expression still reads the waveform's own length, and the driver DEFAULTS it,
which is the family's one new driver component: a `DEFAULTED` binding emitting
`inputs.prompt_ids or {0, 1, 2, 15}`. A caller who wants `transcribe(audio)` never learns the input is
there.

**The languages are published, but not under Whisper's keys, and resisting that was a decision.**
`language` is a recurring ASR role, so `loom.asr.language_names`/`loom.asr.language_ids` are the obvious
place — except those are read into `AsrDecodeTable`, whose ids are decoder prompt TOKENS pushed into a
cross-attention prompt, and this family's ids index an embedding table prepended to the features. Same
concept for a caller, different object for the engine. The mechanism-free half goes in
`loom.text.languages` (which `ModelContract` already reads and the engine already uses to refuse a
language a file cannot serve); the name→row tables go under a `sanm.` prefix. Today the misuse would
have been inert — that path is gated on a declared clip length and this file declares none — which is
exactly the kind of accident that stops being inert later.

**The vocabulary is free and was not expected to be.** The CTC head's 25,055 rows are exactly the
25,055 pieces of the checkpoint's own SentencePiece BPE protobuf in id order, with no `tokenizer.json`
beside it — so [ADR-027](../adrs/adr-027-the-protobuf-owns-pieces-the-fast-tokenizer-owns-ids.md)'s seam
sends it down the same `sentencepiece_proto` path family 1's NeMo checkpoints take, byte for byte.

**What it cost the EXPORTER is four entries in the shape walk, and that is the finding worth carrying.**
Every one of them was the same failure — the walk met a producer it did not know, fell back to the root
axis, and the topology declared one row per audio SAMPLE where it should have had one per encoder frame
— and two of the four were the exporter's OWN dialect ops, introduced by its own lowering passes and
reachable by every model since those passes were written.
[Retro-048](../retros/retro-048-the-exporters-own-passes-hid-from-its-own-shape-walk.md) is the account;
[Retro-044](../retros/retro-044-mil-retires-the-algebra-and-the-walk-substitutes-the-root.md) is the
same lesson three days earlier, and the part it got wrong is that the risk grows with the zoo.

Verified against FunASR on the LOGITS at three lengths — 187 frames of `samples/jfk.wav` (max |Δ|
3.0e-04, cosine 1.000000000, 187/187 argmax) and both 96-frame halves of it (8.6e-05 and 2.3e-05,
96/96 each) — with a sabotage arm at max |Δ| 30.7, cosine 0.954 and **68 of 96 argmaxes still
agreeing**, which is this zoo's standing reason to grade the tensor rather than the tokens. The f64 arm
inverts the naive reading of the headline number: FunASR's own f32 path is **3.4e-04** from its f64
self, while loom is **5.7e-05** from it — the export is six times closer to the truth than the
reference it is being compared against, and the 3.0e-04 is almost entirely the reference's own error.

#### The second leaf was Paraformer, and the length came from the VALUES (2026-09-16)

`paraformer-zh` shares the SANM encoder and inherits the front end and the position encoding
unchanged, which is the part of "family 5" that is genuinely a family. What it adds is the first model
in this zoo whose **output length depends on the values rather than on any shape**: a continuous
integrate-and-fire predictor emits a token each time a running sum of per-frame `alpha`s crosses an
integer.

**The split is the design.** The host decides the boundary — it is the only party that can, for the
reason below — and the graph does arithmetic with no threshold in it at all. Concretely the host hands
over the whole `(n_tokens, n_frames)` **linear resampling matrix**, because every token is a weighted
sum of encoder frames whose weights depend on `alphas` alone, and the graph is then one matmul. That
form was forced as well as preferred: FunASR differences two cumulative sums, which would need a
cumulative sum along the graph's slow axis (`ggml_cumsum` only sums over `ne[0]`) and a row gather from
the permuted result (`ggml_get_rows` needs a contiguous source — the constraint the first leaf hit in
`ggml_repeat`). It is also *more accurate* than the reference, since differencing two cumulative sums
is catastrophic cancellation by construction: against an f64 evaluation of the same algebra FunASR's
own f32 result is 7.18e-07 away and loom's is **4.43e-08**.

**Why the host and not the graph**, and it is not performance.
[Retro-049](../retros/retro-049-being-more-precise-than-the-reference.md) is the account. FunASR
accumulates at float64, **casts to float32**, then floors — and computes the remainder as
`(indicator + prefix_sum) - floor(prefix_sum)` in float32, left to right. Both halves decide frames: the
crossings sit within 1.9e-06 of an integer, so a pure-float64 host is *more accurate and wrong*, and at
`prefix_sum ≈ 32` the float32 spacing is 3.8e-06, so `1 + 31.999998` rounds to exactly 33 and a
remainder collapses from ~1 to 0. A graph has no float64 and its own f32 cumsum lands elsewhere. The
driver reproduces the recipe in Lua doubles with an explicit `to_f32`, and **the threshold is crossed in
exactly one place** — the first design had the graph re-derive the remainders and it disagreed with the
host's indices on precisely the frames that matter.

It needed **no new engine binding**: `OutputRef`, `loom.get_output` and `loom.output_shape` already
existed, the last of them for a transducer's decode loop asking the same question. It reuses family
12's `TokenLabelsEpilogue` — a non-autoregressive decoder emits one token per row and must *not*
collapse duplicates, which Chinese produces legitimately — and adds one driver component,
`cif_boundary`.

Verified against FunASR on the encoder TENSOR (max |Δ| 4.48e-05 / 4.81e-06 on 13 s of Chinese and 11 s
of English, cosine ≈ 1, sabotage arm 3.81e-01 at cosine 0.168) and on the transcript, which is
**character-for-character identical on both clips**.

**Its detokenization is a vocabulary scheme of its own, and that was the second reading rather than the
first.** `tokens.json` is 8,404 flat decode-only pieces — the same shape family 4's table has — but
concatenating them is not text:

    ['and','so','my','f@@','el@@','low']  ->  "and so my fellow"   @@ continues into the NEXT piece
    ['hello','你','好']                    ->  "hello你好"           the space is REMOVED before CJK
    ['b','b','c','news']                  ->  "BBC news"           letter runs collapse AND UPPERCASE
    ['<s>','and','</s>']                  ->  "and"                control pieces drop

This was first written up as a per-TASK postprocess for the `transcribe` door, on the grounds that the
CJK rule needs lookahead and the abbreviation rule is a transform. That was wrong, and
[ADR-036](../adrs/adr-036-composition-is-the-scheme-not-the-table.md) records why: `decode` has never
been a lookup for any family here — SentencePiece's rewrites U+2581, WordPiece's strips `##` — and
`model.detokenize(ids)` has to answer something, where `"andsomyf@@el@@low"` is not an answer. So it is
`loom::FunasrVocab` under `tokenizer.ggml.model == "funasr"`, which cost the engine one class and one
KV.

It could not have been folded into an existing tag: `@@` is a SUFFIX meaning "I continue" where
U+2581 and `##` are PREFIXES meaning "a word starts here", they are duals, and the same piece string
occurs in both roles. And the per-piece SCRIPT is computed by the EXPORTER, because the reference's
tests are per-character against Python's Unicode `isalpha()` and this vocabulary holds one character
(U+2B5AF) that is alphabetic and outside the CJK block a C++ range check would use — ADR-027's
principle one family over.

**Verified differentially, which is what found the defects**: 20,000 random id sequences from the real
vocabulary, engine against `sentence_postprocess`, **0 mismatches**. Three things it caught that no
example would have — `f@@` is neither CJK nor Latin and is *still* a continuation (the marker test is
orthogonal to the script, and a first version nested it inside the Latin branch); `9@@` IS CJK by the
reference's own test, since digits and `@` count, so it is *not* a continuation; and a `<blank>` the
exporter was dropping where the reference prints it, which no realistic input could expose because a
non-autoregressive decoder cannot emit one.

### Family 6, and the primitive the engine already had



Family 6 — text in, text out, through an encoder read once and a KV-cached decoder cross-attending to
it — is structurally family 2's and family 10's shape, so the `encoder`/`cross_kv`/`decoder` split
came for free. Dia is the closer precedent of the two: its encoder length is genuinely dynamic, so its
decoder carries a second symbol, and T5's does for the same reason.

**What made it look expensive was one paragraph of scoping, and it was wrong.** T5 has no positional
embedding at all: every attention score is offset by a learned value chosen by the *bucketed* distance
between the query and the key. The backlog entry read that mechanism accurately, concluded correctly
that the engine has no primitive for it, and named three ways out — a new primitive, a Lua
computation, or a per-length constant fold.

None was needed. By the time the bias reaches attention, `transformers` has already summed it with the
causal mask into ONE `[1, n_head, q, k]` additive tensor, in exactly the place `fuse_loom_attention`
anchors on — and `ggml_soft_max_ext` has always accepted a mask with a head axis, since it asks only
that `a->ne[2] % mask->ne[2] == 0`. Nothing here had used that degree of freedom because every mask
this tree ever built was one head deep. **T5's relative bias is a mask this engine could already
take**, and the only open question was who computes it: the driver did, from a 192-float table per
stack that the export writes in as constants
([ADR-028](../adrs/adr-028-the-relative-attention-bias-is-a-mask.md)). **Since 2026-10-11 the ENCODER's
is computed in the graph**: the export buckets every distance in `[-max_distance, max_distance]` with
HF's own function into a 257x6 weight, and the graph clamps `key - query` and gathers. That is ~5% of a
long summarisation, with identical output
([ADR-074](../adrs/adr-074-t5s-encoder-bias-is-a-gather-over-a-distance-table.md)). The decoder's
one-row-per-step bias is still the driver's.

So this family, like 11 and 12, needed **no new engine primitive** — but unlike them it was *scoped*
as needing one, which is the lesson
([Retro-040](../retros/retro-040-the-blocker-was-scoped-from-the-mechanism.md)): a capability gap is a
claim about an interface, and it was costed entirely from the producing side.

Two things did cost real work, and neither was the bias:

* **The fusion matched zero blocks.** `merge_consecutive_transposes` merges T5's head-split and score
  transposes into a permutation MIL can no longer fold into `transpose_y`, because — unlike Qwen3 and
  Whisper — T5 has no RoPE between them. An unfused block still runs and still answers, just without a
  cache, so nothing failed; a `topology_rewrite` that counts is what said so
  ([Retro-041](../retros/retro-041-two-transposes-merged-and-the-fusion-went-quiet.md)).
* **`inner_dim` is not `d_model`.** T5 sizes its heads (`num_heads * d_kv` = 384) independently of its
  residual stream (512), and this is the first model here where the two differ. The engine's own
  retained-output-vs-input shape check caught it at the first decode step.

Verified as a tensor rather than as a token sequence: greedy generation is id-for-id identical to
`transformers` on four prompts of 11–43 source tokens, and the encoder matches at 3.1e-7 max absolute
error on a tensor whose max magnitude is 0.481. The second is the check that covers the bias; the
first would pass with a slightly wrong one.

### Family 10, and the axis that did not have to be padded

**It ships as two files, not one** — the LM and the codec, chained by the host, with a frame-major
array of integers between them. One codec serves ~20 autoregressive LMs and the codes are worth
having on their own, so merging would ship the same 217 MB inside every model and make the useful
intermediate unreachable.
[ADR-022](../adrs/adr-022-dia-and-its-codec-stay-two-files.md) has the decision; what it costs is a
test of the JOIN, which neither file's own suite covers —
`tests/gate/test_e2e_dia_dac_composition.cpp` drives both real GGUFs and compares codes and waveform
against `transformers` running the identical pipeline, at two clip lengths.

Family 10 — an AR LM that emits **codec tokens** rather than text — is the other half of family 11,
and the pair is the whole point: text → Dia → nine delayed code streams → realign → DAC → waveform.
Dia is the leaf because its own `audio_tokenizer_config.json` names `descript/dac_44khz`, the codec
already exported and verified, so it costs the LM half only.

Structurally it is family 2's shape — encoder once, then a KV-cached decoder cross-attending to its
output — and `whisper_export`'s three-phase split (`encoder`, `cross_kv`, `decoder`) transfers
unchanged. **Three things do not, and each is the reason for code that has no Whisper counterpart.**

* **Two dynamic axes, not one.** Whisper's encoder always emits 1500 frames; Dia's emits one per input
  BYTE, so the cross-attention K/V carry a second independent symbol. Received wisdom said a topology
  could resolve only one — [Retro-013](../retros/retro-013-retrofitting-eight-bespoke-converters.md)
  says so about Supertonic — and that turned out to be a statement about *one model's trace*, not
  about the machinery: `declared_axes` and the engine's axis map both already supported it. So Dia's
  text axis is fully dynamic, with no padding, no buckets and no mask input.
  [ADR-021](../adrs/adr-021-dias-decoder-resolves-two-dynamic-axes.md) has the argument and the
  alternatives.
* **Nine output heads, and still no engine primitive.** Every decode loop in this tree reduces one row
  to one token; this one emits nine per step. The wrapper slices `hidden[:, -1:, :]` before the head,
  so the graph's output is `[vocab, 9]` on a prefill and on a decode step alike — which is exactly the
  `[n_classes, n_rows]` tensor `loom.argmax_rows` was built for in P4.0.17 and family 12 reused. The
  driver takes it a step further and restricts the draw per channel, because
  `DiaEOSChannelFilterLogitsProcessor` bans the control ids per channel rather than globally — the same
  restricted reduction `whisper_driver` detects a language with. **Three families running, and none has
  needed engine C++ for its graph**, which is the acceptance criterion the roadmap states — though its
  *sampler* did, and §"What its sampler cost" below is that bill.
* **The delay pattern lives in the driver**, by [ADR-020](../adrs/adr-020-audio-codes-is-its-own-modality.md)'s
  reasoning and [ADR-013](../adrs/adr-013-one-door-per-task.md) §2's: it is declared in `config.json`,
  so it is read rather than derived, and undoing it is index arithmetic over a nine-element array. The
  engine never learns what a delay pattern is. Two halves of it are in Lua — a scaffold on the way in
  (channel k is forced to BOS until step `delay[k]` has passed) and a gather on the way out (audio
  frame t's channel k was emitted at row `t + delay[k]`).

The tracing lesson is [Retro-030](../retros/retro-030-a-guard-that-could-not-fire.md), and it is worth
reading before the next family: under `torch.jit.trace` *every* shape read is a 0-d Tensor, the static
ones included, so a guard testing `isinstance(dim, int)` detects tracing rather than staticness.
`rotate_half` is fixed with `torch.chunk`, which asks for a count instead of an index and therefore
needs no arithmetic over the axis at all.

#### What its sampler cost

The graph needed no engine C++. **The sampler did**, and that is the honest form of the acceptance
criterion: the checkpoint declares `do_sample: true` at `temperature 1.8 / top_k 50 / top_p 0.9` with
`guidance_scale 3.0`, so a greedy, guidance-free export is a file whose default output is not the
model anyone published. Two things were added, both per-*task* rather than per-model by
[ADR-003](../adrs/adr-003-per-model-complexity-in-the-exporter.md):

* **`loom.sample_row` gained `lo`/`hi` and `guidance`** — a restricted draw, and classifier-free
  guidance over two modules' retained logits — as entries in its options table rather than as new
  bindings. [ADR-024](../adrs/adr-024-guidance-belongs-in-the-sampler.md) says why that differs from
  the `argmax_row`/`argmax_row_range` pair, and why the greedy-equals-argmax invariant came out of it
  stronger.
* **A topology can declare `kv_cache_scope: "private"`** and `ExportPhase.extra_streams` emits it.
  Guidance runs the decoder twice per step over two histories, and this engine's cache is
  single-sequence, so the second run is a second module rather than a second batch row.
  [ADR-023](../adrs/adr-023-a-second-stream-is-declared-not-derived.md).

**Dia's guidance is not the standard formula**, in two ways, and neither is visible from the name of
the technique — [Retro-031](../retros/retro-031-dias-guidance-is-not-the-standard-formula.md) is the
finding and the rule it produced. The engine implements the general form; the model's centring is one
`+ 1` in its own driver.

**What the gate can and cannot compare.** Exact integer equality needs a deterministic algorithm, so
the oracles are greedy — but *guidance* is deterministic too, so there are two of them: greedy with
guidance off (32 frames) and greedy with guidance on at the checkpoint's own 3.0. The second is what
grades the two streams, the shortlist and the channel filter. Sampling itself has no exact oracle in
either direction and is not claimed to reproduce `transformers`' draw.

**And it has been listened to.** Under the checkpoint's own sampling and guidance, a 3.02 s utterance
transcribes back at 9/9 words through `whisper-small` — but only at some seeds: at four tried, one was
perfect, one was laughter and two were near-silence, and `transformers` behaves the same way. That is
the model, not the export, and establishing it took two deterministic bisections rather than a guess —
[Retro-032](../retros/retro-032-one-seed-is-not-an-asr-oracle.md), which is
[Retro-006](../retros/retro-006-kokoro-shipped-noise.md)'s converse and the rule for grading any
sampling family. The model card has to name a seed.

**It publishes at F32, like every other model in the catalogue, and that was decided twice.** At 6.4 GB
it is by far the largest artifact here, and `--quantize Q8_0` packs 253 of its 344 tensors — 99% of the
float weight bytes — down to 1.8 GB, verified working: the ASR oracle passes on the quantized file at
the card's own sentence and seed. It shipped that way briefly and was reverted, because **consistency
across the collection is worth more than one model's download size**. These artifacts are reference
exports as much as downloads; the sweep snapshots them byte-for-byte, and one lossy member among
seventeen faithful ones is a difference the sweep is not comparing and nothing in the file announces.
The card names the `--quantize` invocation instead, which puts the trade-off where it belongs — with
whoever is short of disk.

**The quantizer bug that surfaced underneath it stands regardless.** The eligible weights are derived
from the topologies rather than from tensor names — and the standalone
`tools/quantize/quantize_gguf_q8_0.py` read only `model.graph_topology`, singular, so it silently
quantized *nothing* on every multi-phase family (Whisper's three topologies, Dia's five) while printing
a success line. It unions them now, and the two paths agree byte-for-byte on Dia, which is the
cross-check that they implement one rule.

See [the backlog](../backlog/active-index.md#models) for what is left.

#### The second leaf was Qwen3-TTS, and an op had to be REMOVED rather than converted (2026-09-13)

`Qwen3-TTS-12Hz-0.6B-Base` is family 10's second leaf and ships as **two files** for ADR-022's reason,
exactly as Dia does — a 914 M talker plus a 114 M codec at 12.5 Hz, where the codec is family 11's
fourth shape (the first with ATTENTION over the frame axis, hence the first CHUNKED decode:
[ADR-034](../adrs/adr-034-a-chunked-decode-is-the-drivers-loop-not-a-longer-call.md), which
`encodec_export` had predicted in as many words — "a chunked one is a different driver, not a longer
call"). `loom-export` on the checkpoint root emits both, through the new `LoomExportConfig.companions()`
hook; the CLI opts in and `main_export()` does not, because `build_model_cards.py` calls the API once
per Hub repo.

**One audio frame is sixteen transformer forwards, not one.** A 28-layer Qwen3-shaped talker emits
codebook 0 and a 5-layer **code predictor** emits the other 15 from the talker's hidden state, its KV
cache reset per frame. The input embedding is a SUM of 16 codebook embeddings plus a text hidden,
never a token lookup. The `mrope` in its config is **decorative** — `get_rope_index` always expands one
row to three identical ones, so `apply_interleaved_rope` collapses to plain RoPE at θ=1e6, and the
scariest-looking thing in the config costs nothing.

Three things cost real work, and the order they were found in is the lesson.

* **`repeat_kv` does not survive conversion, and the fix was to delete the op.** coremltools folds its
  expand (a broadcast) before `passes.fuse_gqa_repeat_kv` can match it, and rewriting it as
  `repeat_interleave` only moves the failure into the merge reshape, which comes back as
  `[128, n_tokens, n_tokens, 8]` — [Retro-044](../retros/retro-044-mil-retires-the-algebra-and-the-walk-substitutes-the-root.md)'s
  substitution one family later. So `materialise_gqa` duplicates `k_proj`/`v_proj` interleaved until
  K/V heads equal query heads: **+69.2 M parameters, 277 MB at F32**, checked against the written
  file's own growth, and a doubled cache. The KV-geometry error this first presented as (28 blocks
  reporting 16 K/V heads against the predictor's 5 reporting 8) was a symptom; the census the error
  now prints is what made it legible as one.
* **A greedy decode without a repetition penalty never terminates.** `transformers` applies the penalty
  as a **processor** rather than a warper, so it moves a greedy argmax too: without it the decode ran
  200 frames against the reference's 42. `loom.sample_row` gained `repetition_penalty` + `penalized`,
  and with them the decomposition reproduces the reference **bit-identically at 672 codes**.
* **[Retro-047](../retros/retro-047-an-inferred-dimension-outlives-the-reshape.md) is the genuinely new
  failure**: an inferred `-1` reaches the topology as a literal and the next op derives `floor(1/n)`
  from it. Export, write and load all pass; only running fails.

The codec half verifies at max abs **4.167e-06** at 42 frames and **1.699e-05** at 700 against the
reference's own `chunked_decode`, exact sample count at both, with the ASR oracle reading the decode
back verbatim. It cost one driver component (`ChunkedCodecCall`), no engine change and no new binding.

#### ICL landed 2026-09-17, and the bill it was scoped with had already been paid

`spk_id` is empty in this checkpoint, so voice cloning is the only mode and its two arms are nested
rather than alternative. `x_vector_only_mode` shipped first; **ICL — the reference clip replayed, its
transcript on the text stream and its own codec frames on the codec stream — shipped 2026-09-17**, and
what it cost is not what the roadmap said it would.

**The sampler's half of the estimate was already paid, by the work that opened the item.** ICL was
filed as needing a non-contiguous allowed set, because `suppress_tokens` bans `[2048, 3072)` except
`codec_eos = 2150` and `lo`/`hi` cannot express a hole. But `_TalkerWrapper` had already **trimmed the
head** to 2048 real codes plus one EOS row — for `min_new_tokens`, on the x-vector path — so the hole
does not exist in the drawable space at all, and the driver has carried temperature, top-k, top-p and
the repetition penalty since the talker landed. **No engine change of any kind**: the file runs on the
rc10 wheels.

**The prompt's branch is the host's.** The reference picks the shorter of the text and codec streams
and slices the other by its length; a graph can carry neither the branch nor the slice. Both lengths
are known to the driver before the call — one is a token count, the other a frame count — so it hands
the graph two already-sized id arrays, and `bos_mask` selects `codec_bos` over a zero row rather than
concatenating one row under a second symbol. Verified against `generate_icl_prompt` on **both arms** of
its branch: max |Δ| **1.19e-07** on a tensor of magnitude 7.5.

**The encoder is the real cost, and it lives here rather than in the codec's file** —
[ADR-038](../adrs/adr-038-the-codecs-encoder-ships-inside-the-talker.md): the encode direction has no
task, so a separate GGUF would need a new door in the high-level API for a model whose only caller is
three phases away. It is four phases and 190 MB (4.8%): the SEANet stack, an eight-layer transformer,
the downsampling convolution, and one `rvq_step` topology called sixteen times. Three things made it
tractable and each is reusable:

* **The RVQ needs no `argmin`.** `argmin_j ||x - e_j||²` is `argmax_j (2 x·e_j - ||e_j||²)`, which is a
  matmul and a constant row — and `argmax` over rows is a driver binding, so the loop is the driver's:
  scores out, ids in, one call per stage. All sixteen codebooks are written once and a stage gathers
  its own with a range, the device that makes the code predictor one topology instead of fifteen.
* **The convolution padding is constant on frame boundaries.** Mimi pads by a length-derived amount
  that coremltools refuses; trimmed to a multiple of 1920 samples, that amount is **zero at all
  fifteen convolutions** — proved from the real modules, with a partial frame as the arm where it is
  non-zero at three of them. The driver trims, and the cost is at most 79 ms off a reference clip.
* **The mask is causal and the config says otherwise**
  ([Retro-050](../retros/retro-050-the-config-declared-a-window-the-reference-never-applied.md)).

Verified end to end against the reference's own greedy ICL generation, from **raw audio** — the driver
drawing the reference codes itself — on two sentences and two clip lengths: **624 of 624 ids identical
over 39 frames each**, and the same run given pre-computed codes agrees with it exactly. The x-vector
path is unchanged and byte-identical to the published GGUF (640/640).

#### The third leaf was MOSS-TTS-Local-Transformer-v1.5, and its backbone was re-hosted, not patched (2026-09-25)

MOSS-TTS-Local-Transformer-v1.5 (`OpenMOSS-Team`, Apache-2.0, 4.55B parameters, 31 languages) emits
12 of MOSS-Audio-Tokenizer-v2's 32 codebooks, and that codec is the family-11 leaf above. The pair is
two files by ADR-022, and the width gap is what `codec.absent_code` is for
([ADR-050](../adrs/adr-050-a-codec-declares-its-absent-id-and-its-channels.md)). It has Qwen3-TTS's
two-stack shape, with the sizes moved: a 36-layer Qwen3 runs once per frame, and a ONE-layer GPT-2
runs once per codebook. The GPT-2 decides continue or stop and codebook 0 from its first row, then
draws codebooks 1–11 one at a time.

**The backbone is transformers' own `Qwen3Model`, with the checkpoint's weights loaded in place.**
MOSS ships the stack as remote code whose attention the fusion pass does not recognise, and its
arithmetic is plain Qwen3. So the export re-hosts it and **asserts** the two agree on the real weights
before tracing. They are bit-identical, and the cached GQA attention comes for free
([ADR-051](../adrs/adr-051-a-remote-code-stack-of-a-known-architecture-is-rehosted-and-asserted.md)).
Four phases: `embed` (one row = one text id + 12 audio ids, folded like the codec's quantizer, with a
zero row at the pad code), `global` (cached), and `local_first` / `local_steps`. The local stack is
uncached, for Qwen3-TTS's reason (one KvCache, one per-layer width). Its head is merged, 12 × 1024
audio rows plus the 2-way continue/stop pair, so every draw is a window. The 151,936-row text head is
not exported, because no draw reads it; that saves 1.56 GB.

**The prompt template ships pre-encoded, one variant per language**
([ADR-052](../adrs/adr-052-a-templates-language-line-ships-pre-encoded-per-declared-language.md)),
because the processor encodes its pieces separately. `text2codes.infer(text, language="fr")`.

**Two ggml aborts on the way, both loud.** A `[1, n, 1]` gather index is rank 3 and `ggml_get_rows`
refuses it, so it is flattened first. A transposed view as a matmul's second operand trips
`nb10 == type_size`, so it is a reshape instead. Both were caught on a 10.6M-parameter random
checkpoint built from the release's own code. That loop (tiny model → export → engine vs reference in
seconds) is also how the codec's three silent failures were found, and it is the cheapest verification
this family has.

**Verified on the real weights, exported on the workstation** (peak RSS 34.2 GB, 36 s on 24 cores;
16.8 GB F32 GGUF):

* greedy codes against the reference's `generate(do_sample=False)`: **38/38** frames (both stop at
  38) and **40/40**;
* sampled at the README's settings (1.7 / top-k 25 / top-p 0.8) with **pinned draws** (ADR-047):
  **34/34** (both stop at 34) and **60/60**, so the sampler, the windows and the draw order all match;
* free runs through the codec GGUF: Whisper reads **9/9** words in English and in French at two seeds
  each (`scripts/moss_tts_oracle.py`).

**The pair's composition gate** is `tests/gate/test_e2e_moss_tts_composition.cpp`, Dia+DAC's shape
plus the width gap. It checks greedy codes at 12 and 24 frames and a pinned-sampled run at 24 frames,
all exact against `scripts/moss_tts_reference.py`. Each greedy clip is padded to the codec's 32
codebooks with its absent id, as a host does, and the waveform is checked against the reference
codec's `num_quantizers=12` decode. The two lengths' float counts must differ by `hop × channels × 12`.

At F32 the workstation generates about 3 frames/s (12.5 frames/s is real time). On the 2-core dev box
it is slower still; a Q8_0 build would be the one to use there.

**Voice cloning arrived as voice files, with no encoder in any GGUF** (2026-09-25,
[ADR-053](../adrs/adr-053-a-codec-lms-voice-is-its-references-codes-stamped-with-the-codec.md)). A
reference clip reaches the model as its codes, so `loom_exporter.moss_tts_voices` runs the reference
processor's own encode once per voice and writes `reference_codes` + `reference_frames`. One file can
hold several references, one per speaker. The driver lays them out where the template said `None`.
The codec's encoder is 4.2 GB, and inside the TTS file it would have cost every download 25%.
The fingerprint is the codec's quantizer, not the TTS weights, because that is what gives a code its
meaning. The gate gained three clone arms (one reference greedy, two references greedy, one
pinned-sampled). They read their codes through voice files written by the tool and check those files
against the reference's encode of the same clips first.

#### The fourth leaf was Audio8-TTS-Realistic-0.6B, and its sampler was not `transformers'` (2026-10-30)

Audio8-TTS-Realistic-0.6B (`Edge0`, Apache-2.0 with a NOTICE, 0.6B, 23 languages, voice cloning) is a
Fish-S2-style DualAR: a 24-layer slow stack (896 wide, GQA 14/2, qkv bias) emits one SEMANTIC token per
frame, and a 4-layer fast stack draws the frame's other nine codebooks. Codebook 0 is the semantic id
minus `semantic_begin_id`. The checkpoint ships its codec as one file, `codec.pth`, byte-identical to
Audio8-TTS-Preview's (the same leaf, which is not exported), so the pair is `audio8_tts_export` (family 10) and `audio_codec_export`'s
`AUDIO8` member (family 11), the codec being the talker's `companions()`. Three phases: `embed` (one row
= a token id + ten codes, an absent code's zero row standing in for the reference's
`where(semantic, ...)`), `slow` (cached, head trimmed to the 4096 semantic rows + EOS) and `fast`
(uncached, one shared 4096-row table and head, so no offsets).

**The RoPE rotates interleaved PAIRS from a BF16 table**, in the talker and in the codec's windowed
transformer. The table is read off the module as gathered `cos`/`sin` constants (the bf16 rounding is
~2^-9 of every rotation, which a greedy decode does not survive), and the pairs become rotate-half by
permuting each q/k head's rows evens-then-odds at export time. No class patch, and exact.

**The sampler is the reference's "legacy" one**: top-k and top-p measured on the untempered row, top-p
over the whole row with the crossing id dropped, the temperature applied to the survivors, and a
repetition-aware redraw. The first two became `sample_row`'s `truncation` and `top_p_crossing`
([ADR-095](../adrs/adr-095-a-samplers-truncation-may-be-measured-before-its-temperature.md)); the
redraw is driver Lua. Cloning takes a voice file holding the clip's codes AND its transcript's ids,
tokenized there with the processor's `<|speaker:0|>` prefix (`audio8_tts_voices`, ADR-045).

**Two exporter defects on the way.** `_op_split` ignored `split_sizes` and emitted three equal 384-row
views of the 896/128/128 qkv split; fixed, with a test. And the codec's per-column gather index reached
ggml as `[1, T]`, so every convolution after it ran over a length-1 axis with the frames as a batch:
the right numbers in the wrong layout, until the first transposed convolution refused a rank-3 input.
Flattened first, MOSS's rule.

**Verified** (dev box): greedy codes against `generate(do_sample=False)` **810/810** (81 frames, same
stop) and, cloned, **4000/4000** (400 frames); codec against `decode_audio` **4.6e-6** max abs; sampled
takes read back by Parakeet-TDT, F32 and Q8_0. Q8_0's greedy codes differ from frame 0 (a 4096-way
argmax flips). F32 2.4 GB, Q8_0 650 MB, codec 523 MB.

**The Q8_0 first shipped at 1.18 GB and was replaced on 2026-11-03** by passing `quantize_gathered`, which
took the three token and code tables from 720 MB of F32 to 191 MB. The flag reaches every `GET_ROWS` table,
and the rope's cos/sin are 64 wide and so block-aligned: Q8_0 would move them by up to 3.9e-3, as much as the
bf16 rounding the export reads them off the module to keep, to save 770 KB. They are `keep_float`. Exact on
the other two counts: only those three tensors differ from the old file, and F32 is byte-identical. Sampled
and read back by Parakeet-TDT (12 sentences at seeds 1 and 2, 24 more at seed 1, 424 words), new Q8_0 is 5.19%
WER, old Q8_0 3.30%, F32 3.54%. On the 24 unseen sentences the two Q8_0 files tie at 9 errors and F32 has 5; the
whole gap between them comes from the first 12, so this is not evidence of damage, and it does not rule out a
small cost either.

On the M1 Pro with rc20, seven launches per arm, the new file takes 28.3 ms per frame on Metal and 22.8 on the
CPU, against the old file's 28.2 and 23.1. Same speed, and P4.48 still stands, but load is about 0.2 s faster and
peak RSS about 0.5 GB lower on both. The same draws read back by the unified ASR on the CPU give 11 errors in 424
words for Metal new, 15 for Metal old and 14 for CPU new. A different reader, so these compare only with each
other, and new beats old here where it lost above. The figures in Epic-04 §5.10 are still the old file's. CUDA
and Vulkan have not run the new file: the workstation's GPU is on a training job.

### Family 9's third leaf, and the primitive that had to be added

Family 9 is the **flow-matching acoustic stage** — Matcha-TTS and SupertonicTTS since the MIL thread,
both integrating a learned vector field with plain uniform Euler. F5-TTS is its third leaf (P5,
2026-09-18) and the first one whose *sampler* is not that: it runs the estimator **twice per step**
under classifier-free guidance, on a **non-uniform** schedule.

**It is also the first P5 family in seven that needed an engine change**, which is worth saying plainly
because the acceptance criterion had held six times running. The change is small and it is the right
shape: `loom.run_ode` learned `guidance = {inputs = ..., scale = ...}` — one module, one graph, one
cache, evaluated a second time with a different fixed-input table and combined where `k[stage]` is
filled, so every integrator in the table keeps working unchanged. Guidance at scale 0 is bit-identical
to the unguided call, which is what protects the two models that already shipped through this binding.
[ADR-040](../adrs/adr-040-guidance-belongs-to-the-evaluation-not-the-integrator.md) has the decision
and why guidance differs in `inputs` here where `loom.generate` differs in `module`.

On the export side it is **two declarations on the existing template rather than a bespoke sampler**:
`FlowMatchingSpec.guidance` and `FlowMatchingSpec.schedule` (`"caller"` — F5-TTS integrates
`t + coef*(cos(pi/2 t) - 1 + t)` over a linspace, not `k/n_steps`). The loop is unchanged, which is the
test of whether a template still fits.

**F5-TTS has no duration model and no phonemiser: it in-fills.** The reference clip's mel occupies the
first frames of one spectrogram, the rest is noise, the text is the reference transcript followed by
what to say, and the decoder integrates the whole grid at once. So there is exactly one dynamic axis
across the two text-and-estimator phases — the total frame count — and the driver slices the prompt's
frames off the answer before the vocoder sees them. Four phases: the mel front end (a `power=1`
spectrogram, the first un-squared complex magnitude in the zoo, which is how `reduce_l2_norm` was found
to have no ggml mapping — Whisper writes `abs()**2` and the square cancels the root; later MIL passes
decompose it again on this particular graph, so the mapping is verified directly rather than through
the model), the text embedding, the estimator, and Vocos.

Three things cost more than the scoping predicted, and none of them was the sampler:

* **The conditioning length is the mel's own frame count, not `ref_audio_len`.** `sample()` takes it
  from `cond.shape[1]` (`n_samples//hop + 1`) and only the output slice uses `n_samples//hop`. One
  frame — and 32 Euler steps turn it into max |Δ| 1.77 on the mel, cosine 0.9998, which reads exactly
  like accumulated float noise and is not.
* **A defensive re-slice in library code.** `apply_rotary_pos_emb`'s `freqs[:, -seq_len:, :]` is the
  identity once the table has been cut to length, and a negative begin over a dynamic axis exported as
  twice the rows at a negative offset, 44 times.
  [Retro-051](../retros/retro-051-a-negative-begin-doubled-the-slice.md).
* **The JOIN between two graphs, which every per-phase check passed over.** The estimator retains
  frame-major mel and `Vocos.decode`'s convention is channel-major, so the driver handed the vocoder a
  transposed spectrogram — which is still a plausible spectrogram, so nothing raised and the audio came
  out as a sound effect. Five clean tensor comparisons said nothing about it; the ASR oracle found it in
  one listen, and the sabotage arm measures it at cosine **−0.008**.
  [Retro-052](../retros/retro-052-every-phase-was-right-and-the-join-was-wrong.md).

**Verified end to end.** Per phase against torch on the real inputs: `mel` 4.39e-02 / cosine
0.999999881, `text_embed` 1.13e-05 (conditional) and 8.11e-06 (unconditional), `estimator` 1.19e-05 at
**cosine 1.000000000**, `vocoder` 1.53e-05. The torch decomposition of the whole sampler reproduces the
reference's integrated mel at **1.42e-05 / cosine 0.99999994** over the generated frames. And the
exported GGUF, driven by `loom_cli` from a reference clip, synthesises audio at peak 0.9768 (reference
0.8557) that the Whisper ASR oracle transcribes as the target sentence exactly — the check that found
the layout defect, and the one that closes it. The gate compares the WAVEFORM against the reference's
own at **max |Δ| 4.14e-03, rmse 1.94e-04** over 92,416 samples.

**That gate is only a comparison because the NOISE is pinned, and finding that out cost a red run.**
Flow matching starts from a Gaussian draw; torch's RNG and the engine's are different algorithms, so
handing both sides the same *seed* hands them different *noise*, and a different draw is a different
valid sample — 1.25 max |Δ| on audio that was intelligible and correctly voiced. So
`FlowMatchingSpec.caller_noise` makes the initial state a driver input that the engine falls back to
drawing, `scripts/f5_tts_reference.py` writes the draw it used, and the gate hands it over. This is
`DriverInputs`'s own NOISE argument one layer up, and the reason it is worth restating is that the
alternative — loosening the bound until 1.25 fits — would have produced a gate that measures nothing.
Sabotaged the other way, against a reference generated with guidance off, it reads 1.278: 300× the
bound, so the gate can fail.

**Its weights are `cc-by-nc-4.0` and that is decided rather than pending.** The F5-TTS *code* is MIT;
the released checkpoint is non-commercial because Emilia is, which the repository states and the Hub
card confirms. Same shape as EnCodec's licence, and the artifact declares its own — nothing about it
changes this project's own MIT terms.

**Its text front end is the family's real boundary, and it was measured rather than assumed.**
`convert_char_to_pinyin` is `rjieba` segmentation plus `pypinyin` before a single id is looked up. What
ships is the character table (`tokenizer.ggml.model == "f5"`, `loom::F5Vocab`), and against the real
function over generated English prose: **2000/2000 identical for ordinary space-separated prose**,
1100/2000 with multi-character punctuation runs and 1758/2000 with hyphen-joined digit groups — the two
divergent classes differing by exactly one inserted space, always in the same direction. CJK is refused
by name rather than mapped character by character. Same boundary the phoneme-input families draw around
g2p.

### Family 9's fourth leaf: the first AR-plus-flow composition in one file

Chatterbox (`ResembleAI/chatterbox`, English, MIT) is the shape EXPORT-ROADMAP's correction 4 names:
**an AR token LM and a flow-matching decoder as two stages of one pipeline.** T3 is a Llama-520M that
turns text into 25 Hz S3 speech tokens under classifier-free guidance. S3Gen embeds those tokens behind
the voice's own prompt tokens, runs a conformer, and in-fills a mel after the prompt's frames with a
guided 10-step ODE on a cosine schedule. HiFT (an NSF sine source plus iSTFTNet) vocodes the result.
Six phases, one GGUF, one driver.

**It needed no new template, and that was the test.** T3 is family 10's shape: a KV-cached decoder
whose unconditional twin is an `extra_streams` alias with a private cache
([ADR-023](../adrs/adr-023-a-second-stream-is-declared-not-derived.md)), driven by a hand-written loop
like Dia's and Qwen3-TTS's. S3Gen is F5-TTS's `FlowMatchingSpec` (guidance, caller schedule, caller
noise) with a Matcha-style estimator. What was new is only that both halves share one driver.

**What it cost, which was again not where the scoping looked:**

* **Two sampler changes.** `loom.sample_row` gained `min_p`. The repetition penalty turned out to be
  applied once per *occurrence*, where `transformers` applies it once per id. Even at Qwen3-TTS's
  1.05 this was the talker's open greedy divergence (96/624 ids on one sentence, 624/624 once fixed),
  and at Chatterbox's 1.2 it would have been worse
  ([Retro-053](../retros/retro-053-the-repetition-penalty-compounded-per-occurrence.md)).
* **A text front end whose rules are data** ([ADR-041](../adrs/adr-041-a-text-front-ends-rules-ship-as-data.md)):
  a character-level BPE rather than a byte-level one, plus the reference's `punc_norm`, as
  `tokenizer.ggml.model == "chatterbox"`. **3000/3000** ids identical to the reference across six input
  classes.
* **The vocoder's two random draws are inputs.** The NSF source draws a phase per harmonic and a
  Gaussian per harmonic per output sample. Both are pinned the way F5's ODE noise is. Kokoro had
  already found the `% 1` trap (`remainder(x, 1)` lowers to `sub(x, x)`), and `f0 > 10` became an exact
  clamp because the exporter maps no `greater`.
* **A fixture that was silently transposed**: a Fortran-ordered `.npy` read in C order
  ([Retro-054](../retros/retro-054-a-transposed-view-saved-fortran-ordered.md)).

**Verified end to end.** Every wrapper against the module it took over, in torch: the prefill is
bit-identical, the LM's first-step logits are 7.6e-06, the mel after the wrapper-driven ODE is 5.7e-06,
and the vocoder is 1.2e-06. The GGUF on the engine, from text, with guided greedy decoding and the
reference's draws, gives a waveform at **max |Δ| 2.5e-05, rmse 1.5e-06** over 40,320 samples. The
reference's own float32-vs-float64 spread is 2.2e-05, so that is the rounding floor. The Whisper oracle
transcribes it exactly, and so does the default sampled mode at two seeds. The sabotage arm (the flow's
guidance off) gives 0.897. The gate is `tests/gate/test_e2e_chatterbox_lua_driver.cpp`. It runs in
~50 s at 3.7 GB, and T3 and the vocoder together take 1.7 s of audio in ~49 s on the 2-core box.

**Shipped without Resemble's Perth watermark, deliberately** (2026-09-23). Perth is a separate neural
model applied after synthesis, and this build targets local inference and dev kits, where a smaller,
faster model is the point. The model card says so as its first limitation. One voice is built in
(`conds.pt`, as `driver_weights`); cloning needs the voice encoder, the S3 tokenizer and CAMPPlus.

### Family 9's fifth leaf: a loop that carries continuous latents

Pocket-TTS (`kyutai/pocket-tts`, English `english_2026-09`, CC-BY-4.0, ~110M parameters) is the loop
shape the hub had costed as the one nothing shipped: **an AR model whose step emits a continuous 32-d
latent rather than a token.** A 6-layer transformer runs over the previous latent. Its last row feeds
an EOS head and a one-step flow head (Lagrangian Self Distillation: `x0 + v(c, s=0, t=1, x0)` from one
Gaussian draw scaled by `sqrt(temperature)`), and the result is both the frame and the next input. Mimi
decodes the latents: a depthwise ×16 upsample, a 2-layer windowed transformer, and a SEANet. Five
phases (`text_embed`, `lm`, `step_embed`, `flow_head`, `mimi_decoder`), one GGUF, 405 MB at F32.

**The loop needed no primitive.** It is family 10's KV-cached decoder driven by a hand-written Lua
loop, with `loom.sample_row` replaced by one `flow_head` call and 32 floats read back. The two
products the reference does in f32 (`z * std`, `x + v / n`) are inside that graph, because the
driver's LuaJIT has only doubles.

**What it cost, and again it was not the loop:**

* **The voice is a KV cache**, precomputed by the reference and not recoverable as inputs. It needed
  the one new binding, `loom.seed_kv`
  ([ADR-043](../adrs/adr-043-a-voice-that-is-attention-state-is-seeded-not-run.md)). The built-in voice
  (`alba`, 126 rows) ships as a 6.2 MB driver weight, and a caller may seed any saved state.
* **The text front end chunks.** The reference splits text into sentence chunks of at most 50 tokens
  and generates each from a fresh voice. The vocabulary does that and opens each chunk with a header
  id that also carries the reference's EOS-tail guess for it
  ([ADR-044](../adrs/adr-044-a-front-end-that-chunks-returns-its-chunks-in-the-ids.md)). It also made
  `loom::Vocab` implement SentencePiece's byte fallback, which the writer had been dropping silently.
  **8000/8000** texts are identical to the reference's whole text path, headers included.
* **Three re-spellings for the trace**, each checked against the module it replaces: interleaved-pair
  RoPE in four dimensions (the reference uses a 5-D view), `in_proj` split into Q/K/V, and Mimi's
  window mask built from a `positions` input as two outer products, because ggml's SUB broadcasts only
  its second operand. The streaming Mimi is ONE call: its convolutions are causal and its attention
  windowed, and the reference script checks one-shot against streamed at 3.4e-06.
* **The gate had to change shape** ([Retro-055](../retros/retro-055-a-feedback-loop-cannot-be-gated-free-running.md)).
  A latent loop amplifies rounding, so free-running comparison measures the trajectory, not the
  implementation.

**Verified.** Teacher-forced against the reference with its pinned draws: **max |Δ| 1.5e-04, rmse
1.8e-06** over 155,520 samples (6.5 s); the sabotage arm (temperature 0.7 for the checkpoint's 0.3)
gives 0.82. Free-running from the same draws, it reaches the same EOS frame at rmse 9.9e-05. The
Whisper oracle transcribes both the reference and loom identically, and a three-chunk paragraph
correctly. The engine synthesises 17.4 s of audio in 10.9 s on the 2-core dev box. The gate is
`tests/gate/test_e2e_pocket_tts_lua_driver.cpp`.

**The other 25 voices are voice files** ([ADR-045](../adrs/adr-045-a-voice-is-a-file-of-driver-inputs-stamped-with-its-weights.md)):
`voices/<name>.gguf`, converted by `loom_exporter.pocket_tts_voices`, stamped with a fingerprint of
the weights and refused by `loom::load_voice` on any other model; `text2speech.infer(voice="marius")`
and `loom_cli --voice`. Through a file, `marius` is 8.0e-06 from the reference teacher-forced. Each
carries its recording's licence, and two are non-commercial. **Not in this export:** cloning a voice
from audio (the Mimi encoder, which the released voice-cloning weights carry and the other release
zeroes).

**The small English models (2026-10-23, BUILT, not published).** `english_{18m,7m,2m}_refl_2026-10`, Kyutai's
distilled and reward fine-tuned releases, export through the same five phases at **77 / 29 / 8.5 MB**
F32. That is the first Pocket-TTS that fits a Pi Zero at F32. What v4 of the reference changed (a one-step flow
head with no time condition, grouped-query attention, a low-rank text table, `z_proj`, a smaller Mimi
decoder, an EOS threshold of -1, and the text rules `replace_characters` and the decimal period) is
handled as [ADR-084](../adrs/adr-084-pocket-ttss-small-models-ship-their-own-head-and-v4s-text-rules-as-data.md)
records. Teacher-forced, all three are within 6.3e-05 of the reference (same EOS frame
free-running). Each has 27 voice files, and the tokenizer differential matches v4 on 3000-9000 texts
per model. Whisper hears loom and the reference alike (18m 93-95/96 words, 7m 86-92, 2m 89-90; the
two sides draw different noise).

### Family 9's sixth leaf: a latent loop whose step is a guided solve

VoxCPM2 (`openbmb/VoxCPM2`, Apache-2.0, 2.3B parameters, 30 languages, 48 kHz) is Pocket-TTS's loop
shape at twenty times the size, with a real sampler inside each step. Two cached LMs run per step: a
28-layer MiniCPM-4 base LM whose row passes an FSQ bottleneck (`round(tanh(x) * 9) / 9`), and an
8-layer residual LM with no positional encoding at all. Their last rows condition a 12-layer local DiT,
which integrates one PATCH (4 x 64-d AudioVAE latents) from a Gaussian draw over 10 Euler steps with
CFG-Zero* guidance. A 12-layer local encoder re-embeds the patch as the next step's input, a stop head
ends the loop, and AudioVAE V2 decodes 25 Hz latents to 48 kHz. Five phases (`feat_encode`,
`base_lm`, `residual_lm`, `dit_step`, `vae_decode`), 9.3 GB at F32.

**The step's sampler stays in the step's graph** ([ADR-046](../adrs/adr-046-a-guidance-rule-the-integrator-cannot-express-stays-in-the-step-graph.md)).
CFG-Zero* scales the unconditional velocity by its projection onto the conditional one, which
`run_ode`'s `v_c + s (v_c - v_u)` cannot express. The state is 256 floats, so a Lua loop over one
`dit_step` graph (both guidance rows as one batch, the combination and `x - dt * v` inside) costs no
boundary traffic. The reference's f32 Euler schedule ships as a driver weight.

**What it cost:**

* **A `ROUND` primitive** for the FSQ bottleneck (ggml's `roundf`; ties cannot be told from the
  reference's round-half-even by any oracle, see `op_round`).
* **A tokenizer family**, `tokenizer.ggml.model == "voxcpm2"` (`loom::VoxCpmVocab`): a rank-merged
  character BPE with byte fallback, the reference's split of multi-character Chinese pieces into
  characters, and `tokenizer_config.json`'s 15 extra added tokens (two of whose spellings the table
  contradicts; transformers mints ids for them past the embedding). **4992/4992** texts agree with the
  reference over ten classes.
* **The AudioVAE uses the OLD weight norm**, whose hook repairs `weight` on every forward, so a fold
  checked after the reference ran checks nothing ([Retro-056](../retros/retro-056-a-fold-checked-after-the-reference-ran-checks-nothing.md)).
* **The first export with TWO cached phases.** One KV cache serves both, and each phase's attention
  was numbered from slot 0, so the residual LM overwrote the base LM's first eight layers on every
  call. The speech still transcribed exactly. The exporter now offsets a later cached phase's slots
  ([Retro-057](../retros/retro-057-two-cached-stacks-wrote-one-caches-first-layers.md)).

**Verified.** Teacher-forced with the reference's pinned draws: latents **rmse 1.2e-06** (max 1.0e-05)
over 35 patches, waveform rmse 4.3e-07; free-running, the same stop step and waveform rmse 7.1e-06.
Sabotage (guidance 2.2) gives 0.225. **The reference's own f32-vs-f64 spread is not a floor here**,
unlike Pocket-TTS's: the FSQ bottleneck turns a rounding difference that crosses a boundary into a
whole level, and the two arms of the reference are O(1) apart by the end of the clip. Whisper is exact
on English, a voice-design prompt and Chinese. About 20 s per second of audio on the 2-core box
(3.3x the reference). The gate is `tests/gate/test_e2e_voxcpm2_lua_driver.cpp`. **Not in this
export:** voice cloning from a recording (the AudioVAE encoder).

### Family 9's seventh leaf: Chatterbox's shape, every stage a sibling

Fun-CosyVoice3-0.5B-2512 (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`, Apache-2.0, 9 languages, 24 kHz) is
the composition Chatterbox shipped with a different model at each stage: a **Qwen2-0.5B** LM sampling
FSQ speech tokens at 25 Hz, a **22-layer DiT** (F5-TTS's, with a causal position convolution and a
speaker column) integrated from a prompt-in-filled grid over 10 guided Euler steps, and **CausalHiFT**.
Four phases (`lm`, `flow_encoder`, `estimator`, `vocoder`), 3.4 GB at F32, exported in 5 minutes at a
6.9 GB peak. The flow's sampler is Chatterbox's `FlowMatchingSpec` unchanged; the LM embeds its own
text or speech ids from a per-row mask (VoxCPM2's `text_mask`/`audio_mask` pattern), so the prefill
and every step are one graph.

**What it cost:**

* **Three `loom.sample_row` options** ([ADR-047](../adrs/adr-047-a-samplers-mass-its-bans-and-its-draw-are-the-callers-to-state.md)).
  `ras_sampling` measures its nucleus against the whole softmax, bans ids before `min_len` and on a
  repeat, and redraws. `top_p_mass = "row"` and `banned` express it and the redraw is driver Lua;
  `uniform` pins the draw, which is what makes a SAMPLED decode gateable (greedy stops after five
  tokens). Forcing the `transformers` top-p instead diverges at token 4 of 76.
* **The DiT's rope rotates head 0 only.** CosyVoice copied an early F5-TTS `AttnProcessor` that applies
  rope to the projected `(b, n, 1024)` query before the head split, so x_transformers' partial-rotary
  branch rotates channels `[0, 64)` and passes 15 heads through. F5's substitution refused it by name
  (a table narrower than the head) instead of rotating every head, and the new one reproduces the
  quirk (`_apply_rope_first_head`, bit-identical in torch).
* **The default voice is computed at export.** The release has no speaker table and its two voice
  models (S3 tokenizer v3, CAMPPlus) are ONNX-only. The export runs the reference frontend ONCE on the
  checkout's `zero_shot_prompt.wav` and ships prompt text, prompt tokens, prompt mel and embedding as
  driver weights, so neither ONNX model reaches the engine. Pocket-TTS's arrangement
  ([ADR-045](../adrs/adr-045-a-voice-is-a-file-of-driver-inputs-stamped-with-its-weights.md)), and the
  door to cloning: a voice file is the same four arrays. **Shipped as the default voice, decided 2026-09-25**
  by the author: the clip is in the Apache-2.0 CosyVoice repository, whose README also says some
  examples are "sourced from the internet", so the model card names the clip and its repository rather
  than claiming a licence for the recording itself.
* **The F0 predictor runs at f32; the reference runs it at f64** ("precision is crucial"). The sine
  source integrates F0 into its phase, so the vocoder sits ~2x above its own f32/f64 floor. In torch
  the same wrapper with an f64 F0 lands on the floor, which is how the excess was attributed.
* **The reference itself is broken under transformers 4.57.** Its decode step hands a one-column mask
  to a cache of the whole prefix; 4.51.3 (the pin) ignored the missing columns, 4.57 reads them as
  padding, and the LM never stops (whisper hears "Beep!"). The oracle passes `None`, which is what the
  all-ones mask means. The oracle also builds the modules without hyperpyyaml.
* **One engine fix the gate's sabotage arm found:** `run_ode` never compared a caller's `state` with
  `n_elems`, and a wrong-length noise aborted the process ([Retro-058](../retros/retro-058-a-size-stated-twice-was-never-compared.md)).

**Verified** (`tests/gate/test_e2e_cosyvoice3_lua_driver.cpp`, pinned draws, default sentence): the
text door id for id on the sentence and the voice's CJK prompt; the LM **76/76 tokens identical** with
the redraw firing 6 times; the flow on the reference's tokens at mel max 1.6e-03 (the reference's own
f32/f64 spread is 1.5e-03); the vocoder on the reference's mel at max 8.9e-03, rmse 3.2e-04; free
running at rmse 2.7e-03 against a reference spread of 9.0e-03. Unpinned, Whisper is exact on the
default sentence and 22/24 on a 29-token one (the misses are "7th" and "Lume"). 16-20 s of wall time per
second of audio on the 2-core box. **Not in this export:** text normalisation (the reference's
wetext/ttsfrd frontend and paragraph splitting), streaming, and cloning from a recording.

### Family 9's eighth leaf: a frame loop whose acoustic half is one graph

Voxtral-4B-TTS-2603 (`mistralai/Voxtral-4B-TTS-2603`, CC BY-NC 4.0, 9 languages, 24 kHz) is the family's
last leaf and its largest: a **Ministral-3B** LM (26 layers, 3072 wide, GQA 32/8) steps once per 80 ms
frame. Each frame is **37 codes**. The semantic one is an argmax over 8192 codes plus [END_AUDIO]. The
36 acoustic ones come from a flow-matching head (3 bidirectional layers over a 3-row sequence: the draw,
the time, the LM row) integrated from one unit draw over 7 Euler steps with CFG 1.2, then clamped and
rounded to 21 levels. The frame's codes, summed through their embeddings, are the LM's next row. A
causal codec (ALiBi, sliding windows of 2/4/8/16 positions at four rates) decodes the frames to 24 kHz.
Five phases (`embed_prompt`, `embed_frame`, `lm`, `acoustic`, `codec`), 16 GB at F32. It was
**exported on the workstation**: 49 s at a 32.2 GB peak, which is over the 2-core box's floor.

**What it cost:**

* **A tokenizer shape** ([ADR-054](../adrs/adr-054-a-tiktoken-vocabulary-is-merged-by-rank-in-the-shared-bpe.md)).
  Tekken's regex splits letter runs at a case change, and tiktoken merges by the rank of the merged
  bytes with no merge list. It is `BpeShape::kTekken` in the shared `BpeVocab`, not a Voxtral class.
  12000/12000 texts agree with `mistral_common`.
* **The reference is vllm-omni, which needs vllm and a GPU.** Its flow head and codec are plain torch,
  so the export and `scripts/voxtral_tts_reference.py` import those two FILES with `vllm` stubbed out.
  The LM (vllm's `MistralForCausalLM`, which vllm-omni does not carry) is written out in the
  checkpoint's native interleaved-pair RoPE. The export permutes Q/K to rotate-half, as vllm does, and
  asserts the result equal to the native spelling.
* **The wrapper check moved to f64** ([Retro-062](../retros/retro-062-an-f32-wrapper-check-could-not-tell-a-spelling-from-a-defect.md)).
  The codec carries an input ulp ~60x to its output, so at f32 a rescale spelled `c * 0.1` looked like
  noise. At f64 it was the only difference (every block agreed to 1e-14 after it).
* **The acoustic half is one graph, not a `run_ode`.** Seven steps are fixed and the state is 36
  floats, so the steps are unrolled, VoxCPM2's reasoning ([ADR-046](../adrs/adr-046-a-guidance-rule-the-integrator-cannot-express-stays-in-the-step-graph.md))
  without its per-step loop. The semantic argmax is the driver's (`argmax_row_range` over
  `[END_AUDIO, 8194)`), because the integration does not read it.
* **The codec is decoded in chunks with left context.** One call over T frames builds an `[8T, 8T]`
  bias per head. The decoder's receptive field is ~20 frames (a chunk given 16 frames of context is
  1.9e-6 off, 20 or more sit at f32 noise), so the driver decodes 256 frames at a time with 32 of
  context. That equals the one-call decode, which the reference's serving path only approximates
  (its batch path cuts 375-frame chunks with no context).
* **Voices are prompt rows.** A preset (`voice_embedding/*.pt`) is `[n, 3072]` embeddings written over
  the prompt's n [AUDIO] slots. The default (`casual_male`) is a driver weight and the other 19 are
  voice files ([ADR-045](../adrs/adr-045-a-voice-is-a-file-of-driver-inputs-stamped-with-its-weights.md))
  stamped with the LM's fingerprint. There is no cloning: the open checkpoint has no codec encoder.

**Verified** (`tests/gate/test_e2e_voxtral_tts_lua_driver.cpp`, pinned draws, a 142-frame sentence):
the text door id for id; **codes identical for all 142 frames**, free-running and teacher-forced (the
loop quantizes every step, so the reference's own f32 and f64 runs agree on every code too); the
waveform at max 5.6e-07, rmse 2.0e-08, in one call and in 40-frame chunks, against a reference f32/f64
spread of 7.5e-07; CFG 1.3 for 1.2 moves the codes at frame 0. Unpinned, Whisper is exact in English,
French, German and Spanish through `loom_cli --voice` and loom-py's `text2speech`. On the 24-core
workstation, 11.3 s of audio takes 62 s and 17 GB of RAM. Frame counts over six seeds overlap the
reference's (25-47 against 21-56 on a 2-second sentence): like the reference, it sometimes keeps
talking after the text.

### Family 9b's first leaf: a loop that emits mel frames

SpeechT5 (`microsoft/speecht5_tts` with `microsoft/speecht5_hifigan`, both MIT, ~145M + 13M
parameters) is the loop shape the hub had costed as the one nothing shipped: **an AR decoder whose
step emits mel-spectrogram frames**, two per step (`reduction_factor`), until a stop head fires. A
12-layer text encoder runs once. The 6-layer decoder cross-attends to it, and its input row is the
previous frame through a prenet with the speaker's 512-d x-vector folded in. A 5-layer convolutional
postnet refines the whole spectrogram, and HiFi-GAN turns it into 16 kHz audio. Five phases
(`encoder`, `cross_kv`, `decoder`, `postnet`, `vocoder`), one GGUF, 636 MB at F32, a 28-second export.

**The loop needed no primitive, and the model needed no engine change.** It is Pocket-TTS's shape: a
hand-written Lua loop over a KV-cached step, with 160 floats and two stop logits read back. The stop
test (`sum(sigmoid) >= 0.5`, from `minlen` to `maxlen`) is in the driver, with the reference's
defaults as knobs.

**What it cost:**

* **The prenet's dropout is on at inference.** The reference applies p = 0.5 dropout in eval mode too
  (Tacotron 2 §2.2) and draws fresh masks every step. Its two masks per step are graph INPUTS the
  driver draws ([ADR-042](../adrs/adr-042-a-samplers-noise-is-the-engines-a-graph-inputs-noise-is-the-drivers.md)'s
  rule), which is what let the gate pin them (`masks`).
* **The encoder's relative bias depends on the query** (Shaw-style `q . pe_k[clip(i - j)]`), so unlike
  T5's it cannot be folded into the mask on the host. The driver builds the `[n, n]` index, and the
  graph gathers and multiplies. Getting that gather to run cost two silent export defects in series
  ([Retro-066](../retros/retro-066-a-matrix-index-and-a-batch-guess.md)): a matrix index that lowered
  to a batched `ggml_get_rows`, and an axis-0 shape read the walk answered as a batch size of 1.
* **The tokenizer is a SentencePiece CHAR model**, written as Unigram because with single-character
  pieces the two are the same encoder
  ([ADR-057](../adrs/adr-057-a-char-sentencepiece-model-ships-as-unigram.md)). It has no digits, so
  the file carries the reference's own number speller as data, run by `loom::Vocab` before
  segmenting ([ADR-059](../adrs/adr-059-a-number-speller-ships-as-data-beside-the-vocabulary.md)). Its
  differential found that the engine's Unigram encoder never fused unknown runs
  ([Retro-067](../retros/retro-067-unigram-did-not-fuse-unknown-runs.md)).
* **`loom_cli` had no door for it.** Its TTS branches key on per-family vocabulary tags, so a plain
  SentencePiece file that declares `loom.output.kind = audio` fell through to the token loop. The
  loop ran the whole synthesis and then refused a 68,096-sample "token list". It now synthesises.

The built-in voice is CMU ARCTIC `slt`, the x-vector every published example uses, shipped as a driver
weight. All seven CMU speakers are voice files (`loom_exporter.speecht5_voices`), and a caller's own
x-vector converts with `--from`. A voice file is stamped with the x-vector's EMBEDDING SPACE rather than
a weights hash, because it fits any SpeechT5 trained on that extractor
([ADR-058](../adrs/adr-058-an-xvector-voice-is-stamped-with-its-embedding-space.md)). The export reads
the vocoder from `<checkpoint>/hifigan/` and the voices from `<checkpoint>/xvectors/spkrec-xvect.zip`.
**Published 2026-09-30** as `loom-ai-org/speecht5-tts-loom`, with the card gate's three rows passing,
including the new one that loads every staged voice file and synthesises one.

**Verified** (`tests/gate/test_e2e_speecht5_lua_driver.cpp`, masks pinned, 62 ids, 134 steps): the text
door id for id. Teacher-forced, the waveform is **max |Δ| 1.3e-04, rmse 5.9e-06** over 68,608 samples,
while a correct torch implementation of the same graphs lands 1.7e-04 / 6.8e-06 from the reference, at
f32 and at f64 alike. The stop head fires at the same step, with a summed probability of 0.99999976
there and never above 0.33 before. The sabotage arm (inverted masks) gives rmse 4.9e-02 and a
different length. Free-running, the drift is 4.9e-02 max against the reference's own f32/f64 spread of
5.4e-02. Whisper transcribes loom's output word for word through `loom_cli` and through loom-py's
`text2speech`. It synthesises 4.2 s of audio in 3.8 s on the 2-core dev box.

### Family 13: small audio classifiers and embedders

Four leaves, one per output the contract had no word for (2026-10-01, the user's pick of all four
before rc13): **TitaNet-large** (`nvidia/speakerverification_en_titanet_large`, CC-BY-4.0, a 192-d
speaker embedding), **frame-VAD MarbleNet v2** (`nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0`, NVIDIA
Open Model License, 91.5K parameters, speech probability every 20 ms), **ECAPA-TDNN on VoxLingua107**
(`speechbrain/lang-id-voxlingua107-ecapa`, Apache-2.0, 107 languages per clip) and **pyannote
segmentation-3.0** (MIT, gated on the Hub, a 7-class POWERSET of three local speakers per 16.875 ms
frame). Each is one GGUF, 0.5 MB to 90 MB.

**The bill was the contract and the exporter, not the engine's primitives.** `class` meant "per input
token", so the family needed `loom.output.granularity` (token/frame/clip), a frame rate and a frame
offset, plus two engine doors that cut the driver's flat answer by them
([ADR-062](../adrs/adr-062-a-classifier-says-how-many-answers-it-gives.md)). No new ggml primitive:
`POOL_1D` and `loom.run_bi_recurrent_and_retain` already existed.

* **TitaNet and MarbleNet are Citrinet's encoder under two other heads.** `prepare_conv_asr_encoder_for_trace`
  now checks the ENCODER's output against NeMo instead of the CTC log-probs, so all three heads share
  it (Citrinet 5.5e-7 relative on the probe, TitaNet 7.5e-8, MarbleNet 0). MarbleNet's frames are cut
  to `encoded_len` ([Retro-068](../retros/retro-068-a-slice-end-the-walk-could-not-read-kept-the-whole-axis.md)'s
  extra frame again: 131 for 130). Its archive lacks the training loss's `weight` buffer, so it
  restores non-strict, with the archive's keys compared so only `loss.*` may be missing.
* **The attentive statistics pool**, which TitaNet and ECAPA share, tiles its global mean and std
  over time with a live `.repeat` (the op [Retro-065](../retros/retro-065-nemo-masks-were-baked-all-true.md)
  found lowering as an identity) and fills masked frames with `-inf`. It is rewritten once: a 1x1
  convolution over `[x; mean; std]` is a frame term plus a time-constant one. That means no repeat and a
  third of the work, with the mask kept live. TitaNet's mask is not cosmetic: NeMo counts
  `floor(n/160)` of `floor(n/160) + 1` mel frames, and dropping it moves the embedding by 0.143
  against an absmax of 0.077.
* **ECAPA cost four exporter fixes**, each a silent wrong length or a wrong answer.
  * `batch_norm` was missing from the shape walk. speechbrain's TDNN is conv → ReLU → norm, which
    coremltools cannot fold, so every frame axis after it read as `n_samples`.
  * A `loom_mean` with `keep_dims=False` interleaved the CONCAT after it
    ([Retro-069](../retros/retro-069-a-mean-that-kept-its-axis-interleaved-a-concat.md)).
  * A per-axis `amax` (the top-dB clamp) is spelled as the global max, which is the same number for one
    clip.
  * A length read as data (`length / waveform.shape[1]`) traced to `SHAPE` then `GET_ROWS` then
    arithmetic, which aborts in the engine. ECAPA ships whole-clip only, which is speechbrain's own
    `classify_batch` default.
* **pyannote is EnCodec's shape with a bidirectional stack**: SincNet (sinc filters frozen to a
  constant convolution) → four `run_bi_recurrent_and_retain` sweeps, nothing marshalled between them →
  linear head. It needed a `max_pool` lowering to `POOL_1D` plus its walk case, a `BiRecurrentCall`
  driver component, and the retained-read check taught that the bidirectional binding retains into its
  forward cell.

**Verified** against each reference's own forward, at several lengths that are not the 1 s trace
length:

| leaf | loom vs reference | reference f32 vs f64 | decisions |
|---|---|---|---|
| TitaNet | ≤ 3.9e-07 (cos 0.9999999+) | ≤ 3.6e-07 | same-speaker sim 0.805, different 0.006 |
| MarbleNet | logit margin 8.8e-06 | 7.6e-06 | speech frames identical |
| ECAPA | prob ≤ 1.9e-06 | — | top-2 identical at 5 lengths |
| pyannote | ≤ 5.8e-05 | ≤ 5.9e-05 | argmax 100% of frames |
| Silero VAD | ≤ 1.6e-05 vs the streamed JIT; ≤ 6.1e-06 vs f64 | ≤ 1.0e-05 | speech frames identical, 9 clips |
| WakeHuBERT (F32) | ≤ 3.4e-05 vs f64 (features up to 11.5) | ≤ 7.3e-06 | cosine 1.000000 every frame, 5 clips |

MarbleNet looked 5x off at first. NeMo's `AudioPreprocessor` casts to float32 **even in a `.double()`
model**, so that "f64" reference had an f32 front end. With the front end forced to f64, loom sits at
the floor. The masks and the length plumbing are sabotage-checked: a padded clip with its true length
moves TitaNet's embedding 1.7e-05, while counting the padding moves it 1.1e-02.

`loom_cli --model <file> --wav <clip>` prints the embedding, the top five languages, or labelled time
runs. loom-py's doors are `speech2class` and `speech2embeddings`.

**A fifth leaf, Silero VAD v6 (2026-10-02, the user's pick before rc14).** `silero-vad` 6.2.3's 16 kHz
model, MIT: per 32 ms frame (512 samples plus 64 of the previous frame's), a 256-point STFT done as a
convolution, four 3-tap convolutions over its four columns, an `LSTMCell` carried across frames, a 1x1
convolution and a sigmoid. Upstream streams it one frame per call; the export runs a whole clip as
pyannote's shape with one direction -- a graph over every frame, the cell swept by
`run_recurrent_and_retain`, a head graph -- and needed no exporter or engine change at all.

* **Frame i is one window of a stride-512 convolution** over the clip padded by 64 on the left. The
  per-frame reflect pad reads only samples inside that window, so it folds into the STFT weights; the
  four per-frame convolutions run over columns, not time, and become dense pointwise maps. At f64 the
  rewrite equals a streamed port to 2.7e-15, and the loader checks it against the streamed JIT before
  tracing.
* **The weights are the JIT's.** The wheel's tinygrad safetensors is a different snapshot
  ([Retro-071](../retros/retro-071-a-second-weight-file-in-the-package-was-another-model.md)).
* The output is `[1 - p, p]` under MarbleNet's labels at 31.25 frames/s, so a host reads either VAD
  file the same way. 5.5 minutes of audio classify in 2.1 s on the 2-core dev box.

**A sixth leaf, WakeHuBERT tiny (2026-10-03, the user's pick; PUBLISHED the same day on rc14 as
`wakehubert-tiny-loom`, infer-only until rc15's door).** `TigreGotico/wakehubert-tiny`,
Apache-2.0: a 0.64M-parameter causal student distilled from HuBERT-base for wake-word detection -- a
log-mel front end whose DFT is a fixed convolution, a stride-2 stem, eight dilated depthwise-separable
blocks and a 1x1 projection to 128 features per 20 ms frame. The checkpoint is a safetensors beside
upstream's own plain-torch `student.py`, which the loader imports, so the network is not restated. One
graph, nothing rewritten; coremltools folds the batch norms.

* **It is the first `embeddings` output at `frame` granularity**, which ADR-062 had named and no door
  answers. By the user's call it ships with the keys and no door: the card calls `infer` and cuts the
  rows ([ADR-062](../adrs/adr-062-a-classifier-says-how-many-answers-it-gives.md)'s amendment).
* **Four precisions in ONE Hub repo** (the user's call, the first such repo): F32, F16, Q8_0, Q4_1 as
  `wakehubert-tiny-<type>.gguf`, loaded by name (`from_pretrained(repo, filename)`; loom-py already
  refused to choose). Per-frame cosine to the f64 reference on jfk.wav, mean / worst: F16 1.000000 /
  0.999998, Q8_0 0.99992 / 0.99978 (upstream's int8 ONNX reports a mean of 0.9975), Q4_1 0.987 / 0.972
  (Q4_0 measured 0.981 / 0.94 and was swapped out for Q4_1, the user's call).
* **Speed against upstream's ONNX files** (`scripts/bench_wakehubert.py`; Ryzen 3 3250U; loom-py `infer`
  against PyPI onnxruntime 1.28.0 `run`, each arm in its own interpreter -- loom from the `piper` venv,
  onnxruntime from `ovos`; 3 warm-up calls then the median, per launch; 9 launches per arm pinned
  `taskset -c 0,2` (one CPU per physical core), 1 s settle, arm order shuffled; ratio = PAIRED per round
  against ONNX int8, median [p10-p90], >1 = faster than ONNX int8). **Engine: P4.31's** (loom.cpp #61,
  shipping in rc15), re-measured 2026-10-08; the rc14 wheel's F32 is in the last column for reference:

  | clip, threads | loom F32 | F16 | Q8_0 | Q4_1 | ONNX int8 | ONNX fp32 | witness spread | rc14 F32 |
  |---|---|---|---|---|---|---|---|---|
  | 2.5 s, 1 | 11.6 ms, 0.50x [0.47-0.60] | 18.0, 0.33x | 11.5, 0.50x | 11.8, 0.49x | **5.9** | 7.0, 0.84x | 1.25x | 19.7 |
  | 2.5 s, 2 | 10.7, 0.29x [0.29-0.38] | 16.1, 0.20x | 10.2, 0.29x | 11.2, 0.28x | **3.2** | 3.9, 0.84x | 1.05x | 18.6 |
  | 30 s, 1 | 165, 0.54x [0.27-1.00] | 216, 0.34x | 189, 0.52x | 175, 0.53x | **94** | 120, 0.83x | **2.07x** | 259 |
  | 30 s, 2 | 169, 0.40x [0.25-0.51] | 204, 0.31x | 169, 0.39x | 170, 0.41x | **64** | 55, 1.13x | **1.63x** | 189 |

  **On the 2.5 s window -- the model's streaming use -- loom is now ~2x slower than the int8 ONNX at one
  thread (it was 3-4x on rc14), and that resolves.** At two threads loom barely moves (11.6 -> 10.7 ms)
  while ONNX nearly halves, so the gap there is ~3.4x. The 30 s rows do not resolve: ONNX int8 has a
  bimodal fast mode, the clock witness spreads past the box's ~1.2x floor (Epic-05, "Operating notes:
  benchmarking"), and only the direction -- roughly 2x slower -- is measured there. Quantizing buys loom
  no speed, as [Retro-012](../retros/retro-012-optimizations-that-were-measured-out.md)'s register
  predicts: the convolution dequantizes its kernel to F32 once per call, so the type never reaches the
  inner loop. F16 is ~1.5x slower than F32. On rc14, `LOOM_PROFILE` put that in IM2COL (2.1x, the
  depthwise convolutions' F16 patch matrix) and CONV_2D (1.4x). P4.31 removed the IM2COL half -- a
  depthwise F16 kernel is now cast to F32 once per call -- so what is left is the 1x1 and DFT
  convolutions (not re-profiled). Accuracy runs the other way: per-frame cosine to the f64 reference,
  mean / worst, is ONNX int8 0.9970 / 0.987 against loom Q8_0's 0.99992 / 0.99978 (ONNX fp32 1.000000).
  Where loom's time went on rc14 (`LOOM_PROFILE`, 30 s, 1 thread, F32, 256 ms a call): ~14 ms
  marshalling the lists (the register's "C++/Lua array boundary"); of the engine's 242 ms, the eight
  dilated DEPTHWISE convolutions (IM2COL + batched MUL_MAT) were 35% for ~1% of the multiply-adds, the
  1x1 convolutions 29%, the DFT convolution 15%, and the separate bias/residual ADDs and causal PADs 15%.
  P4.31 took the depthwise share out with a direct kernel, its SIMD interior and the PAD+bias+RELU
  fusion. What is left, and which levers remain, is measured in
  [Epic-05 P4.31](epic-05-edge-performance.md#p431--depthwise-convolutions-a-direct-kernel-a-simd-interior-and-the-causal-block-fused--done-2026-10-03).
* **The same comparison on three more machines** (re-measured 2026-10-08 on P4.31's engine with each
  machine's #60 protocol: the published files; the released `loom-py-rt 1.0.0rc14` package with its
  engine libraries replaced by ones built from loom.cpp `c8fe8bb` with the wheel's own build options;
  PyPI onnxruntime 1.28.0; ms per call, mean of per-launch medians; 285K pinned to CPUs 0-7, Pi 4
  cooled to 60 C before every launch and never throttled). ONNX has no 32-bit ARM build, so the Pi Zero
  row is loom alone -- measured with the board's `bluetooth-km-switch` service STOPPED for the run and
  restarted after (the user's call): with it running, every arm is 7-11% slower.

  | machine, clip, threads | loom F32 | F16 | Q8_0 | Q4_1 | ONNX int8 | ONNX fp32 | rc14 F32 |
  |---|---|---|---|---|---|---|---|
  | Core Ultra 9 285K, 2.5 s, 1 | 3.73 | 4.67 | 3.85 | 3.85 | 1.08 | 1.97 | 5.27 |
  | Core Ultra 9 285K, 2.5 s, 8 | 2.04 | 2.11 | 2.09 | 2.08 | 0.49 | 1.00 | 3.04 |
  | Core Ultra 9 285K, 30 s, 1 | 47.0 | 60.1 | 47.0 | 47.2 | 12.6 | 22.5 | 63.8 |
  | Core Ultra 9 285K, 30 s, 4 | 26.2 | 29.5 | 26.1 | 26.1 | 4.3 | 7.6 | 38.3 |
  | Raspberry Pi 4B, 2.5 s, 1 | 50.9 | 101.5 | 50.3 | 50.4 | 23.2 | 31.0 | 66.2 |
  | Raspberry Pi 4B, 2.5 s, 4 | 24.4 | 35.9 | 24.5 | 24.3 | 10.0 | 11.6 | 34.0 |
  | Raspberry Pi 4B, 30 s, 1 | 717 | 1256 | 738 | 735 | 262 | 385 | 1108 |
  | Raspberry Pi 4B, 30 s, 4 | 350 | 457 | 348 | 349 | 99 | 161 | 502 |
  | Raspberry Pi Zero W, 2.5 s, 1 | 752 | 6859 | 1012 | 1003 | -- | -- | 900 |
  | Raspberry Pi Zero W, 30 s, 1 | 9012 | 83138 | 11959 | 11873 | -- | -- | 10806 |

  P4.31 is worth 1.3-1.55x on the 285K and the Pi 4 and 1.2x on the Pi Zero, and the ONNX columns
  reproduce 2026-10-03's to within ~5%. loom is still 3.5x slower than ONNX int8 on the 285K and 2.2x on
  the Pi 4 (2.5 s, one thread). ONNX int8 beats its own fp32 by ~1.8x where the CPU has VNNI (the
  285K), by 1.2-1.6x on the Pi 4, and only ~20% on the dev box's Zen 1, which has neither. loom's
  quantized files run at F32's speed on x86 and aarch64 and ~1.33x SLOWER on ARMv6; F16 is 1.0-2.0x
  slower than F32 on x86 and aarch64 and ~9x on the Pi Zero (no F16 hardware). loom scales ~1.8x from one
  thread to eight (2.5 s) or four (30 s) on the 285K, ONNX 2.2-2.9x.
* **Every precision keeps the DFT basis F32** (`keep_float`): F16 had packed it, which Q8_0's block
  alignment never could, and came out worse than Q8_0
  ([Retro-072](../retros/retro-072-f16-came-out-worse-than-q8-because-alignment-exempted-the-basis.md)).

### Family 2's second leaf: Moonshine Streaming

`moonshine-ai/moonshine-streaming-tiny` (34M) and `-small` (123M), MIT, English (2026-10-02, the
user's pick before rc14 -- the Streaming line, not v1's tiny/base). A sliding-window encoder over the
raw waveform and a RoPE decoder cross-attending to it: Whisper's and Canary's three phases (`encoder`,
`cross_kv`, a KV-cached `decoder`), exported from the ovos venv (`moonshine_streaming` first ships in
transformers 5). No new primitive; the bill was a reference that branches on an argument, a tokenizer
shape the engine half had, and three lowerings.

* **The reference branches on its mask.** transformers windows the encoder only when handed an
  `attention_mask`, and the processor's mask also zeroes the partial last frame. The export takes the
  card's call -- windows always, the partial frame zeroed in the driver, the card's 6.5-tokens-per-second
  budget ([ADR-064](../adrs/adr-064-a-mask-dependent-reference-is-the-call-its-card-makes.md)). The
  engine pads to whole 80-sample frames through `loom.samples_per_chunk`, family 3's contract.
* **The decoder step does not call transformers' forward**: it adds the encoder position table to
  `encoder_hidden_states` in place, which would be a cross-K/V input here. The table and projection end
  the encoder phase; the interleaved partial RoPE is pre-interleaved frequencies and a +-1 permutation.
  `asinh`, which has no primitive, is composed.
* **The tokenizer** is a SentencePiece BPE converted to `tokenizer.json` with a dummy prefix; detected
  as byte-level BPE it decoded "Andso,myfellowAmericans". It is Gemma 3's `kSpmByteFallback` shape plus
  a declared prefix ([ADR-065](../adrs/adr-065-a-converted-sentencepiece-bpe-declares-its-dummy-prefix.md)),
  an engine change, so the files ship with rc14.
* **Three aborts** -- a window mask and a RoPE angle that broadcast both operands, and a `range_1d`
  indexing a gather as F32 -- the second visible only on a prefill longer than one token
  ([Retro-070](../retros/retro-070-a-one-token-decode-step-hid-a-two-sided-broadcast.md)).
* **At most 81.9 s per call**: the decoder's position table has 4096 encoder rows. The driver refuses
  longer audio before the encoder runs, naming the limit; no long-form windowing is declared.

**Verified** against transformers' `generate` as the card calls it:

| | ids / text vs transformers, 73 LibriSpeech-dummy utterances | encoder vs f64 (transformers f32) | teacher-forced logits vs f64 (transformers f32) |
|---|---|---|---|
| tiny | 73/73 / 73/73 | 1.7e-05 (2.4e-05) | 2.7e-05 (4.2e-05) |
| small | 73/73 / 73/73 | 6.0e-05 (5.1e-05; absmax 13.7) | 1.3e-05 (2.8e-05) |

Both transcribe jfk.wav word-perfect (card-gate baselines 0.00). The encoder attends through a FULL
`T x T` masked score matrix per head, of which 20 diagonals are live: 81.9 s of audio takes 27 s on the
2-core dev box with tiny, and a banded attention would cut most of it (hub, Models).

### Family 2's third leaf: Moonshine (v1) tiny

`moonshine-ai/moonshine-tiny` (27M), MIT, English (2026-10-10, requested with the Pi Zero in mind).
The original line, not the streaming one: a three-convolution stem over the raw waveform
(`tanh(k127 s64)`, a one-group GroupNorm, `gelu(k7 s3)`, `gelu(k3 s2)`, 384 samples per row) and a
full-attention encoder with the decoder's interleaved partial RoPE. The decoder is the streaming line's
in everything the trace sees, so `moonshine_v1_export.py` reuses `moonshine_export`'s RoPE,
cross-attention and cached self-attention. It exports from the piper venv (`moonshine` ships in
transformers 4.48). No engine change.

* **No `samples_per_chunk`.** The stem takes any length of at least 895 samples, so the engine hands
  the whole waveform over with its `length`, the one-pass branch.
* **The decoder caps a clip, not the encoder.** `max_position_embeddings` (194) is the KV cache, and
  the card's 6.5 tokens per second reaches it at 29.8 s. A default budget past that is an error rather
  than a transcript cut short; the reference would decode on.
* **`pad_head_dim_to_multiple_of` is an identity** (zero dims, scale on the unpadded head) and is not
  reproduced.
* **Two traps in the reference's own objects.** v1 ships no `tokenizer_config.json`, and the BPE writer
  reads `eos_token_ids` (a list), not the scalar. The first export declared no end of sequence and
  `</s>` reached the transcript. And `MoonshineAttention` `update`s ONE shared config with its head
  counts, which an attribute map writes through to `encoder_num_attention_heads`. So the head check
  reads a config loaded before the model is built.
* **The reference's eager softmax is forced to f32** even on a `.double()` model, which is 5e-6 of its
  own rounding at f64. The f64 check lifts it.

**Verified:** wrappers vs transformers 3e-14 at f64 (encoder and teacher-forced logits); engine
encoder 1.4e-6 relative to f64; ids identical to transformers' greedy `generate` at the card's budget on
74/74 clips (73 LibriSpeech-dummy + jfk) at F32. WER on those clips, upper-cased with punctuation
dropped: F32, F16 and Q8_0 all 9.83%; Q4_1 15.74%, so it is not shipped. The card ships F32 (110 MB)
and Q8_0 (31 MB).

**On a Pi Zero W** (one ARMv6 core, no SIMD): jfk's 11.0 s took 75.7 s at Q8_0 (peak RSS 103 MB) and
74.7 s at F32 (174 MB). It is correct there, but about 7x slower than real time; hub, Engine
performance.

### sanoTTS: 28 tiny voices, a GPL upstream, and a door that had to learn conventions

`ampixa/sanoTTS` (2026-10-10, requested for the Pi Zero): voices of 0.29M to 2.27M parameters,
**GPL-3.0**, with **no torch checkpoint**. **piperlite** (26 packages, 22.05 kHz, 14 languages) is a
duration net, a token-context acoustic net and a HiFi-GAN-shaped decoder distilled from Piper voices,
shipped as a manifest plus one fp16 blob. **nano** (heart 2.27M, heart-nano 0.29M, 24 kHz) is the same
two front-end nets emitting mel-100 into a noise-fed ConvNeXt/iSTFT decoder distilled from Kokoro,
shipped as a C runtime's blobs addressed by a generated header (heart-nano int8). The modules come
from upstream's training scripts in a pinned clone, never vendored
([ADR-070](../adrs/adr-070-a-gpl-upstream-is-a-reference-not-a-dependency.md)). The nano decoder's
torch module was never published, so `_TinyVocos` is the export's own, written to upstream's numpy
runtime (the user's call, the Silero precedent).

* **Two phases** -- `duration`, and `synth` (acoustic net, token-to-frame gather, decoder) -- with the
  durations, the vocabulary clamp and every position feature in the driver, in emulated float32
  (`torch.linspace` is an FMA, matched value for value for every length below 3000).
* **A gather read a view as rows** ([Retro-080](../retros/retro-080-a-gather-read-a-view-as-rows.md)):
  the first export's audio correlated 0.002. Fixed in the exporter (a CONT before a GET_ROWS on a
  view) and in the engine.
* **Piper has two framings** ([Retro-081](../retros/retro-081-piper-has-two-framings.md)): the students
  were trained with a blank after BOS, which the engine now expresses (`blank_after_bos`).
* **nano's noise is ATen's stream** (`aten_randn`, a Lua port of MT19937 + `normal_fill_16`), so
  `seed` 0 renders upstream's default seed as upstream does. The DC blocker runs as its recursion.
* **The text door folds to the voice's IPA conventions**
  ([ADR-071](../adrs/adr-071-a-phoneme-table-declares-its-conventions.md)): unfolded, the bundled
  lexicon's IPA was unintelligible to these voices (66.8% and 81.3% WER).

**Verified.** amy-1.46M: wrappers vs upstream's modules 1.4e-7 at f64, engine vs upstream's torch path
7.2e-6 (correlation 1.0, same 508 frames), ARMv6 vs x86 4.8e-6. heart-nano: engine vs upstream's
runtime 3.5e-6 end to end at the default seed; heart 1.1e-5. Whisper is word-perfect on all three with
upstream's phonemes. Through the text door with the bundled misaki lexicon, folded, on 30 LibriSpeech
sentences: heart-nano 11.9% WER (upstream's own front end 8.1%), amy 12.3% (8.5%).

**On a Pi Zero W** (one ARMv6 core, P4.31 engine): heart-nano runs at 1.1x real time in 34 MB, the
0.51M piperlite voices at 2.3x (54 MB), heart at 2.5x, amy-1.46M at 8.4x. That is near the board's
arithmetic: the piperlite decoder is about 1.1 GMAC per second of audio.

### Vocetta2: the nano line again, as torch

`VantoraLabs/Vocetta2-276k`, `-500k` and `-1m` (2026-10-21, user request): 0.28M, 0.50M and 1.03M
parameters, **MIT**, 24 kHz English. It is sanoTTS's nano line re-trained: the same three students, the
same 62-symbol misaki table (equal symbol for symbol), and the 276K decoder has heart-nano's
dimensions. **No engine change**: it runs on the released rc18 wheel. What differs is everything around
the modules, so it is its own config (`vocetta2_export.py`) rather than a nano subclass:

* **Torch state_dicts with their module file.** The export imports the checkpoint's own
  `microtts/models.py` and reads the dimensions off the weights' shapes (only the 1M's `config.json`
  states them, and it is cross-checked).
* **A mel tilt** (`tilt.npy`, 500K and 1M) that upstream adds by default, folded into the acoustic
  output conv's bias. The 1M's is all zeros.
* **Zero decoder noise by default** (upstream's measured best); `noise_scale=` opts in, drawn from
  `aten_randn(seed)`. No waveform clip. The DC blocker is upstream's 4096-tap truncation, exactly: the
  recursion minus the dropped tail, which is the same one-pole sum delayed by 4096 samples.
* **Its features round where its code rounds them**, not where sanoTTS's do (the length hint is one
  float32 rounding of a double quotient; a frame's in-token position is a `torch.linspace`).
* **Not reproduced: upstream's 2400-frame cut** (the mel truncated after the acoustic net). Upstream's
  own durations need more than 11.6 frames per symbol at the 207-symbol limit to reach it.

**Verified** (six sentences through upstream's ids): every waveform upstream's length, max |diff|
1.3e-5 (276K), 3.1e-5 (500K), 1.8e-4 (1M). The 1M's worst is upstream's own float32 spread: its f32 run
is 1.5e-4 from its f64 run, and loom is 3.3e-5 from the f64 run. Whisper-small WER on 30 LibriSpeech
sentences, upstream's G2P / the text door with the bundled misaki lexicon: 276K 7.7% / 11.9%, 500K
7.7% / 15.7%, 1M 7.2% / 9.8%.

**Q8_0_PC applies only to the 500K.** Per-channel int8 needs rows a multiple of 32, and the 276K's
widths (31, 62, 186) and the 1M's (72, 130, 337) have none, so their Q8_0_PC export is byte-identical
to F32. The 500K's width-64 acoustic convs quantize (13 tensors, 2.0 to 1.3 MB) at 56/470 word errors
against F32's 55/470, inside the user's bar of F32 + 1 pp.

### Vaniq-Edge and AuroraTTS-100K: two more small English voices

Both 2026-10-25, user request, F32 and `Q8_0_PC`.

**`Abiray/Vaniq-Edge`** (MIT, 8.9M parameters, 24 kHz) is **upstream VITS**: its `models.py` is
jaywalnut310's byte for byte, and Piper's fork differs from it only in formatting, so it loads into the
VITS export's `SynthesizerTrn` and every trace patch applies. What changed is around the generator
(`TTSUpstreamVitsExportConfig`): the architecture is read from the training `config.json`; the
checkpoint is `{"model": state_dict}` with the posterior encoder stripped (loaded strictly otherwise);
the table is keithito's 178 symbols framed by `commons.intersperse` (Matcha's declaration); and the
synthesis defaults are the repo's own (`noise_scale` 0.333, not upstream VITS's 0.667 -- the first
pinned-noise comparison failed on exactly that). Piper's miro exports byte-identical through the
refactor. **No engine change**: it runs on 1.0.0-rc19. Verified with every draw pinned: 3.9e-6..1.0e-5
from upstream at f64, upstream's own f32 spread. Upstream phonemizes with espeak-ng (GPL-3, not
shipped); at this size the door needs the espeak fold, so it declares the style, unlike Piper's VITS
([ADR-071](../adrs/adr-071-a-phoneme-table-declares-its-conventions.md)): Whisper-small WER on 30
LibriSpeech sentences, espeak's ids 9.8%, the door with ipa-dict 174% unfolded and 21.7% folded,
with misaki 57% and 18.3%.

**`AuroraAI-Research/AuroraTTS-100K`** (Apache-2.0, 95,638 parameters, 22.05 kHz, LJSpeech) has no
neural vocoder: an encoder (one conv-GLU block looped four times), a **BiGRU**, duration and pitch
predictors, Gaussian soft upsampling, a dilated depthwise decoder, and heads for log-F0, voicing and
two spectral envelopes that drive a harmonic-plus-noise synthesizer (80 harmonics, STFT-shaped white
noise, a 65-tap FIR). Four graphs and the host arithmetic between them (`auroratts_export.py`):

* **The GRU is the engine's first** -- a second cell shape in the recurrent sweep
  ([ADR-087](../adrs/adr-087-a-recurrent-cell-declares-the-state-it-carries.md)), built from the module
  because a traced `nn.GRU` is an unrolled loop in MIL. So this model needs the next release.
* **The harmonic phase leaves the graph.** Upstream integrates `f0 * 2*pi/sr` with a float64 cumsum;
  the driver carries the phase across frames in Lua doubles and hands the graph each frame's start
  mod 2*pi, and inside a frame the running sum of the lerped f0 is a closed-form quadratic.
* **Every per-sample interpolation is a stride-256 transposed convolution** (512 taps, cropped 256 at
  each end): the phase quadratic and the frame starts as C=1 kernels; the 80 amplitudes as
  nearest-neighbour upsampling plus a ramp, since a kernel per channel was a quarter of the file.
  The envelope `gather` is a hat-function sum. Three outer products are K=1 matmuls, because ggml
  broadcasts only the second operand.
* **Noise renders as upstream's**: `aten_randn(seed)` is `torch.randn` after `torch.manual_seed(seed)`.

Verified through the engine, the noise drawn from the same seed: every waveform upstream's length,
1.4e-4..4.8e-4 from upstream at f64, where upstream's own f32 run is 2.1e-4..1.4e-3 (the phase
integrates f0's float32 rounding). The table is ARPAbet with stress digits, g2p_en's; the door folds to
it ([ADR-088](../adrs/adr-088-arpabet-is-a-phoneme-style-the-door-folds-to.md)) with CMUdict shipped as
an IPA lexicon. WER (upstream's model, same 30 sentences): g2p_en 8.1%; the door with CMUdict 13.4% and
with misaki 11.7% (four noise draws each), ipa-dict 15.7%, no lexicon 15.7%. CMUdict's ids are the closest
to g2p_en's (65 token edits in 1153, misaki 108); what costs it is a door defect, contractions split
at the apostrophe before the lookup ("doesn't" read as "doesn" + the letter T), which misaki's
spelling of a bare `t` happens to hide. Through the engine: g2p_en 8.5%, the CMUdict door 12.3%. `Q8_0_PC` takes only the two
predictors' 32-wide layers (2% of the weights, 6 KB): every other weight is depthwise or 56 wide.

### Family 14: MusicGen, two families composed

`facebook/musicgen-small` (300M decoder + T5-base text encoder, CC-BY-NC-4.0, built 2026-10-09 at the
user's pick ahead of rc16). A text description in, four delayed EnCodec code streams out; the codec is
the already-published `encodec-32khz-loom`, whose config is MusicGen's `audio_encoder` key for key.
**No engine change and no new primitive**: the text side is family 6's T5 encoder (the block loop over
a driver-built relative bias, `t5_position_bias` shared from `t5_driver/`), and the audio side is
Dia's arrangement -- `encoder` / `cross_kv` / `decoder` with classifier-free guidance as private second
streams. The bill was four things in the reference, three of them silent:

* **The positions are computed from `past_key_values_length`**, which a cache-free trace fixes at 0, so
  traced as-is every cached step is embedded at position 0. The decoder now gathers the checkpoint's
  own sinusoid table at a `position_ids` input.
* **The fusion matched nothing, and the export wrote a file anyway.** MusicGen scales the scores rather
  than Q, and its eager mask builder reads a 4-D mask as 0/1 and inverts it. Together they left 48 bare
  SOFTMAX nodes and no cached ATTENTION. Fixed in the family (Q scaled first, bit-identical at head_dim
  64; the builder bypassed), and the recurrence of Retro-041 moved the check into the shared path
  ([Retro-078](../retros/retro-078-the-fusion-went-quiet-again.md)).
* **The unconditional stream is zero cross-attention.** `generate()` zeroes the T5 output and its mask,
  and `forward` multiplies the projected states by that mask, so the unconditional K/V are exactly 0.
  The driver feeds `cross_kv_uncond` one zero frame rather than re-running T5 over blank ids (Dia's
  move, which would be wrong here).
* **`top_k` is absent from the generation config, and `transformers` then uses 50.** The shared
  `read_sampling_defaults` reads the JSON and would have shipped an untruncated sampler; this family
  reads the resolved `GenerationConfig`. The shared reader's bug is filed in the hub.

`max_new_tokens` counts **frames** (50 per second), the convention every codec LM's door uses; the delay
pattern is `build_delay_pattern_mask`'s, with no EOS, so a generation is exactly as long as asked.

**Verified** against `MusicgenForConditionalGeneration.generate(do_sample=False)`, prompt "80s pop
track with bassy drums and synth":

| | result |
|---|---|
| codes, 61 frames, guidance off / 3.0 | 244/244 / 244/244 |
| teacher-forced logits, 64 steps, conditional / unconditional (absmax ~23) | 6.8e-05 / 7.4e-05 (one-step shift: 17.0) |
| projected T5 output (absmax 8.7) | 2.9e-06 |
| waveform through `encodec-32khz-loom`, 1.22 s | 3.4e-05 (absmax 0.16) |

The engine gate `test_e2e_musicgen_mil_export` grades 32 frames both ways, through the file's own T5
vocabulary (20/20). On the 4-core dev box, 2 s of music takes 27 s with guidance and 14 s without
(transformers: 32 s and 20 s, including its codec decode).

**Published 2026-10-10 as `musicgen-small-loom` on `1.0.0-rc16`** (Hub commit `3d9b41b`, CC-BY-NC-4.0).
The music in it sounds lo-fi, like an old radio: MusicGen generates through a 2.2 kbps EnCodec stream
(four 2048-entry codebooks at 50 Hz). The card says so, because the export is exact and cannot be
the cause. The card gate grades it on a row of its own (loom-py #59). A music prompt has no words for
Whisper to read back, so the row asks whether Whisper files the output under music instead: both
MusicGen takes were heard as "(upbeat music)"; speech, white noise and random codes were not.

### Family 1's fourth transducer: Nemotron 3.5 ASR

`nvidia/nemotron-3.5-asr-streaming-0.6b` (OpenMDW-1.1, built 2026-10-10 at the user's pick from the
"requested for the zoo" list). It is a cache-aware FastConformer encoder, an RNN-T head, and a
language-ID prompt; 40 language-locale combinations come from one checkpoint. It is loaded through
`transformers` (5.13+, the ovos venv): the card's NeMo requirement (26.06) is past both export venvs.
It runs `transformers`' **offline** mode, the whole clip through the encoder once, which is what loom's
one-pass `speech2text` door is. Chunked live streaming is not exported.

**No engine change.** The prediction network, joint and decode loop are `transducer_export.py`'s,
shared with Parakeet and GigaAM. The base gained two hooks, `encoder_phase` and `encoder_inputs`, so
a leaf whose encoder is not NeMo-shaped can supply its own. Parakeet RNN-T re-exports byte-identical
through them.

What was Nemotron's own:

* **The reference's default attention path is broken** ([Retro-079](../retros/retro-079-the-references-default-path-was-the-broken-one.md)).
  Under `attn_implementation="eager"` the chunked mask is inverted, and JFK comes back as "Your American
  do you for your country?". The oracles are sdpa's. The export builds the mask itself as a boolean,
  which gives sdpa's semantics whatever is traced.
* **The mel front end is traced.** It is preemphasis, a zero-padded centred STFT and a log Slaney
  filterbank, with no normalisation. The extractor marks its last frame invalid and zeroes it. A right
  pad of `n_fft/2 - hop` instead of `n_fft/2` yields exactly the valid frames, with no shape-derived
  slice. Dropping that frame is exact: it is zero, every conv after it is causal, and its key is masked.
* **The language prompt is an embedding lookup.** `linear_1([h; onehot(p)])` is `W_h h + W_p[:, p] + b`.
  The driver fills the `[1]` prompt input from `inputs.language`, which the engine resolves through the
  contract's language table (121 names, `auto` included), else the checkpoint's `auto` (101). The
  `<xx-YY>` tags the model writes after each sentence are `asr.control_ids`, dropped from `text` as
  `skip_special_tokens` does.
* **The vocabulary is SentencePiece BPE shipped as `tokenizer.json` alone.** It is now written as
  llama.cpp's `llama` vocabulary, like Parakeet's (`read_hf_id_layout(..., allow_bpe=True)`, scores
  `-id`). Detected as byte-level BPE, JFK came back as one word with no spaces.

**Verified** against `Nemotron3_5AsrForRNNT.generate()` (sdpa) on the released rc16 wheel:

| | result |
|---|---|
| tokens, JFK, `auto` / `en-US` | 48/48 / 48/48 |
| tokens, synthetic zh / de / es clips (Qwen3-TTS), `auto` and named | 22/22, 30/30, 28/28 each way |
| tokens, a 60 s clip | 245/245 |
| text, JFK | identical, character for character |
| encoder output under four prompts (absmax ~4.5) | ≤ 7.6e-6 (the prompts move it by 1.3 to 4.1) |
| wrong language (`de-DE` on English speech) | empty, as `transformers` |

The engine gate `test_e2e_nemotron_asr_mil_export` checks all three prompt cases and the text door
(6/6). The card gate passes on the released rc16 wheel (WER 0.00 on JFK). On the 4-core dev box, 11 s
of speech takes 4.8 s and 120 s takes 82 s, with a 4.0 GB peak.

### Family 1's stateless transducer: Zipformer small

`pkufool/zipformer-small` (Apache-2.0, published 2026-11-05 as `zipformer-small-loom` on rc20): icefall's
`egs/librispeech/ASR/zipformer`, the paper's model, as a package without `k2`. `Yanguan619/zipformer` is an
identical fork of it. `qualcomm/Zipformer` is not this model: it is the older
`pruned_transducer_stateless7_streaming` (5 stacks) from another checkpoint. Non-streaming, transducer
head. Loaded from a pinned clone, `LOOM_ZIPFORMER_REPO`, with its training-only imports stubbed. Comparing it
with icefall by AST found no change to the inference maths in the functions read: `k2` removed, renames and
trace guards.

**No engine change, and not the transducer template.** `transducer_export.py` is built around an `nn.LSTM`;
this prediction network is an embedding and a grouped convolution over the last two labels. So three phases
(`encoder`, `decoder`, `joint`) and one loop in `zipformer_driver/`, at most one symbol per frame. The
checkpoint ships no configuration, so `_read_architecture` reads it off the weights.

**The encoder's modules run as they are, and five things around them do not**, all exact and all so that
the length stays symbolic: a kaldi fbank with `snip_edges=False` (a reflection of two constant widths),
`CompactRelPositionalEncoding` computed rather than cached, `SimpleDownsample` as a depthwise strided
convolution over a maximum pad, `SimpleUpsample` plus its trim as a lookup of `floor(t / ds)`, and the
relative shift spelled as NeMo's `rel_shift`, because the reference's `gather_along_axis` has no engine op.

**It found two exporter bugs that nothing had exercised** ([Retro-103](../retros/retro-103-an-argument-the-lowering-did-not-read.md)):
a 2-D convolution's stride, padding and dilation were written in torch's axis order, and `log1p` lost its
`+ 1`. The first touches no published file: none of the 70 models then on the Hub has an asymmetric 2-D
convolution. For the second, reading the reference code available locally found `log1p` only on paths these
exports do not run; that reading does not cover every tree.

**Verified** against the reference's `AsrModel` + `greedy_search` on the released rc20 wheel:

| | F32 | Q8_0 |
|---|---|---|
| size | 140 MB | 58 MB |
| tokens, 73 LibriSpeech-dummy clips | 73/73 | 63/73 |
| WER, same clips (reference 7.22%) | 7.22% | 7.39% |
| tokens, en / zh / jfk samples | 181/181, 29/29, 26/26 | 181/181, 29/29, 26/26 |
| encoder output (absmax about 4.5) | at most 2.8e-5 | 0.16 |
| speed, 4 threads on the dev box | 7.05x real time, 0.97 GB | 7.16x, 0.90 GB |

The encoder stays within 1e-5 of the wrapper at 15 lengths from 1500 samples to 16.7 s. Upstream's 3.78% is
LibriSpeech test-clean, a different set. The engine gate `test_e2e_zipformer_mil_export` checks the encoder
tensor, tokens and text on three clips; run on Q8_0 it fails on the tensor, so it can fail. Cost grows faster
than the clip, since the first stack attends over every 20 ms frame: 120 s takes 25 s and 3.4 GB at either
precision.

**On the GPUs, rc20, same 73 clips.** F32 is token-identical to the reference on every backend. Q8_0's numerics
move a little per backend, and the Apple backends differ on one clip's tokens but not in WER. **Metal is
slower than the CPU on the M1 Pro**, as for Audio8's Q8_0 (P4.48). CUDA has not run this model: the
workstation's GPU is on a training job.

| | F32 tokens | F32 speed | Q8_0 tokens | Q8_0 WER | Q8_0 speed |
|---|---|---|---|---|---|
| x86 CPU, 4 threads | 73/73 | 7.05x | 63/73 | 7.39% | 7.16x |
| Vulkan, Radeon Vega 3 (RADV) | 73/73 | 3.81x | 64/73 | 7.39% | 6.44x |
| M1 Pro CPU, 8 threads | 73/73 | 27.1x | 65/73 | 7.30% | 33.0x |
| Metal, M1 Pro | 73/73 | 13.3x | 65/73 | 7.30% | 16.8x |

### Zipformer small streaming: the chunk loop in the driver

`pkufool/zipformer-small-streaming` (Apache-2.0, built 2026-11-08): the chunk-causal sibling of Zipformer small,
same vocabulary, one `model.pt` behind three released latencies. The export takes 32 / 128 (640 ms chunks,
2.56 s of attention to the left) and runs upstream's `zipformer inference --streaming 1` loop in the driver,
behind the one-pass `speech2text` door ([ADR-097](../adrs/adr-097-a-streaming-checkpoint-runs-its-chunk-loop-behind-the-one-pass-door.md)).
It is also the first file with a live door: audio pushed as it arrives, ids back as they are decoded
([ADR-098](../adrs/adr-098-a-live-stream-keeps-its-state-in-the-engine.md), [Epic-06](epic-06-high-level-api-and-hosts.md#streaming-the-live-door)).
`zipformer_streaming_export.py`; `_is_zipformer` no longer claims a chunk-causal checkpoint.

**Four phases.** `fbank` is the non-streaming leaf's kaldi front end followed by the `log(1e-10)` frames
upstream pads with. The driver runs it per chunk over a window of samples starting one hop before the chunk's
first frame: kaldi's `snip_edges=False` reflects only past the clip's ends, so the window's rows from its
second on are the clip's own frames: the encoder output is unchanged to the last digit (en 8.583e-06
from the reference either way), and the 73 clips' ids are again 73/73.
`encoder_chunk` is `StreamingEncoderWrapper.forward` at fixed shapes: 77 feature rows and 74 states in,
`[1, 16, 512]` and 74 states out. The driver keeps the outputs in the stream's state
(`loom.keep_state('encoder', 'encoder_chunk')`) and reads output `k + 1` back as input `state_k` on the next
call, so the state never leaves the engine. `decoder` and `joint` are the non-streaming leaf's, block-4 joint
included. The driver is `stream_open` / `stream_feed` / `stream_finish`, `infer` is the three in one call, and
`return_encoder` returns the encoder rows instead of the ids.

**The reference's streaming modules run as they are**, apart from three changes. The relative shift is NeMo's
`rel_shift`, which holds for a score width of `2T - 1 + L`, in place of a traced `gather`. `processed_lens` is
F32. The key mask is one comparison against a constant table per stack. Three traps from the first runs:

* **The reference's mask could not be lowered.** Its flip-and-concatenate fed a comparison into CONCAT, which
  takes no boolean operand. Its per-stack `mask[..., ::ds]` was lowered as an unstrided VIEW, silently, a third
  case for [Retro-103](../retros/retro-103-an-argument-the-lowering-did-not-read.md). The rule now refuses a
  strided slice.
* **`x[:, 0]` kept the batch axis.** The encoder output came out `[512, 1, 16]`, the bridge saw one row per
  chunk, and the driver decoded one frame in 16 ("GI MIE DO CAR FYE I"). It now returns the non-streaming
  leaf's `[1, T, C]`.
* **`DecodeStream` starts the context at `[blank, blank]`**, not `greedy_search`'s `[-1, blank]`. The driver
  follows the stream.

**Verified** against upstream's released `jit_model-chunk-32-left-128.pt`, run through its own `DecodeStream`
and `streaming_greedy_search` (`fixture_gen/reference_forward_zipformer_streaming.py`). The eager model built
from `model.pt` equals that file to 6.7e-6, and the export wrapper equals the eager model to 8.9e-6 on every chunk.

| | F32 | Q8_0 |
|---|---|---|
| size | 143 MB | 61 MB |
| tokens, 73 LibriSpeech-dummy clips | 73/73 | 46/73 |
| WER, same clips (reference 12.17%) | 12.17% | 11.91% |
| tokens, en / zh / jfk samples | 180/180, 29/29, 24/24 | |
| encoder rows, every chunk, through the driver | at most 1.1e-4 (jfk; en, zh about 1e-5) | |
| speed, 4 threads on the dev box | 7.75x real time (RTF 0.129) | 7.80x (RTF 0.128) |
| upstream's jit file in torch 2.8, same clips and threads | 3.91x (RTF 0.256); loom F32 timed straight after, 7.66x: 1.96x | |

The non-streaming small scores 7.22% on the same clips; upstream rates this checkpoint 8.15% on LibriSpeech
test-clean against 3.78%. The engine gate `test_e2e_zipformer_streaming_mil_export` checks the encoder rows,
tokens and text on three clips. Fed zero states on every call, it fails at all three levels: encoder 4.98 off,
24 tokens for 180. **Cost is linear in the clip**: 60 s took 7.3 s, 120 s 14.0 s, 400 s 46.5 s (8.2x to 8.6x real
time, RTF 0.12), against 25 s for 120 s with the non-streaming leaf (4.8x, RTF 0.21). With the whole-clip fbank,
peak memory grew 280 / 373 / 785 MB; the per-chunk fbank took 60 s from 244 MB to 217 MB one-pass and 180 MB
streamed in 100 ms pieces, at the same speed (7.67-7.82x real time, RTF 0.128-0.130). What still grows
one-pass is the waveform held as Lua doubles. The GPUs have not run this model.

### Family 1's CTC leaf at 10M: Citrinet-256 (LibriSpeech)

`nvidia/stt_en_citrinet_256_ls` (CC-BY-4.0, 2026-10-10), requested for the Pi Zero after Moonshine tiny
measured ~7x slower than real time there. It is Citrinet-1024's leaf at 10M parameters, trained on
LibriSpeech only, and it exports through the same recognizer with no export change but one.

* **Its tokenizer is WordPiece**, NeMo's oldest (`tokenizer.type: wpe`): a 256-line BERT `vocab.txt`
  rather than a SentencePiece proto. `extract_nemo_tokenizer_dir` now extracts it (only for `wpe`: a
  SentencePiece archive carries a `vocab.txt` listing too), and the file carries the `bert` vocabulary
  family 12 already writes. The engine's `transcribe` gained `WordPieceVocab` in its dispatch, dropping
  the five specials as NeMo's `ids_to_text` does. The CTC head frames every utterance in
  `[CLS] ... [SEP]`, so without that every transcript would carry both.
* **The reference's decode was wrong, not the model** ([Retro-082](../retros/retro-082-the-references-tokenizer-was-another-checkpoints.md)).
  NeMo's tokenizer keeps bert-base-cased's special ids (100-103) over this vocabulary, so its own
  transcripts read `festi [SEP] season`. The oracle is the ids.

**Verified:** log-probs on JFK max |d| 7.9e-5, argmax identical on 138/138 frames; CTC ids identical to
NeMo's forward on 73/73 LibriSpeech-dummy clips at F32 and 70/73 at Q8_0. WER, decoded by `vocab.txt`,
9.39% at both precisions. The card ships F32 (40 MB) and Q8_0 (13 MB); F16 is 4.5x slower than F32 on
the Pi Zero and is not shipped.

**On a Pi Zero W** (rc16 wheel, ids via `infer`): jfk's 11.0 s took 64.0 s at F32 (peak RSS 96 MB) and
37.5 s at Q8_0 (71 MB); a 29.4 s clip took 172.8 s and 97.7 s. Q8_0 is RTF ~3.4, twice as fast as
Moonshine tiny's ~7, and still slower than real time. The profile says why: 76% of it is the 1x1
convolutions, ~6 GFLOP for jfk at ~0.22 GFLOP/s, the board's GEMM ceiling.

### Text input

**Supertonic, F5-TTS, Chatterbox, Pocket-TTS, VoxCPM2, CosyVoice3, Voxtral-4B-TTS and SpeechT5 take text.** Each encodes graphemes itself and each GGUF carries its own
table (Chatterbox's is a character-level BPE, Pocket-TTS's a SentencePiece Unigram, VoxCPM2's a rank-merged BPE with byte fallback, CosyVoice3's Qwen2's byte-level BPE plus ~290 added tokens, Voxtral's Mistral's Tekken, SpeechT5's SentencePiece characters). The other four TTS models consume *phoneme* ids produced outside the engine — a real
limitation of those checkpoints, addressed by
[Epic-07](epic-07-text-frontends-and-tokenizers.md) and
[ADR-012](../adrs/adr-012-permissive-phonemizer.md).

## 3. Roadmap

Ordered by coverage-per-effort. Live items are tracked in
[the backlog](../backlog/active-index.md#models); the ordering and its reasoning are here.

**Next families:** music, whose first leaf, MusicGen Small, was published 2026-10-10 (§2); the remaining TTS families are deferred. **Seven are done** — small audio classifiers
and embedders (13, on four leaves, 2026-10-01: §2), 
token classifiers (12), codec decoders (11, all four shapes), the AR codec-token LM (10), text
encoder-decoders (6), CNN + transformer + CTC (4) and, as of 2026-09-16, SANM / FunASR (5, on **both**
leaves: SenseVoice-Small and Paraformer-zh) — and family 9 is **complete at eight leaves** (the user dropped kugelaudio, tada, dots-tts and
irodori-tts on 2026-09-26): Voxtral-4B-TTS, the eighth, landed 2026-09-26, exported on the
workstation, after CosyVoice3 on 2026-09-24 and Chatterbox, Pocket-TTS and VoxCPM2 before it (F5-TTS, on 2026-09-18, is where the "no engine primitive" run ended:
[ADR-040](../adrs/adr-040-guidance-belongs-to-the-evaluation-not-the-integrator.md)).
Family 9b's first leaf, SpeechT5, landed 2026-09-30: the mel-frame AR loop, with no engine change.
§2 says what each cost, which is the number the rest of this list should be estimated against.
Family 10 landing means the `text2codes` → `codes2speech` composition has both halves in the tree;
family 6 landing means the zoo has an encoder-decoder text model and a SentencePiece Unigram LM for
the first time.

**Family 4 was the correction to a standing estimate, and family 5 confirmed it.** "Family-1-shaped
once the encoder template generalizes past NeMo" was half right for both: the CTC *head* is free, and
the *encoder template* is not shared at all. Three sibling templates now share one epilogue and no
trace, which is the honest statement of what "family-1-shaped" buys. Family 5 also moved the cost
somewhere neither estimate looked — it needed no engine primitive and no new head, and what it did need
was a rebuilt kaldi front end and **four entries in the exporter's own shape walk**, two of them for
ops the exporter's own passes emit. §2 has the detail.

Family 12 is now proved on **three** checkpoints and both tokenizer halves — two WordPiece encoders
and one SentencePiece Unigram one — which is what closes the "a family-12 checkpoint that is not
WordPiece" item.

**Named but unstarted:** the Qwen3-ASR-0.6B variants beyond the exported leaf (the 1.7B and the
native-layout repo). Qwen3-TTS was the other name on this line and is no longer unstarted — it shipped
2026-09-13 in `x_vector_only_mode`, and what remains of it is ICL mode, which the hub carries as an
open item because its bill is a second family-11-scale export plus a sampler that can express a
non-contiguous allowed set.
F5-TTS is no longer deferred: it shipped 2026-09-18 as family 9's third leaf. The prediction it was
deferred under — "likely sharing primitives with Matcha" — held for the ODE and not for the sampler
around it; see §2.

**Canary and Citrinet, the first two of the requested list, were built 2026-10-01** (the user put
family 9b's fastpitch and bananamind-tts to future work and picked these). The NVIDIA estimate held for
the heads and missed the cost: Citrinet IS the NeMo CTC template, but its Jasper masks slice a buffer
the encoder regrows every forward and its `pad_to` pads behind a Python `if`, so it needed a trace
preparation checked against NeMo at f64. Canary is family 1's encoder in front of T5's
encoder/cross_kv/decoder split and needed no new primitive; its costs were an engine change (a declared
language table reaching a dynamic-length driver), a new API role
([ADR-061](../adrs/adr-061-the-language-written-is-its-own-role.md)), and a shape-walk gap that had
already shipped an extra CTC frame in conformer-ctc-small
([Retro-068](../retros/retro-068-a-slice-end-the-walk-could-not-read-kept-the-whole-axis.md)). Past its
40 s training ceiling it is decoded as NeMo decodes it -- overlapping windows, stitched token for token
([ADR-063](../adrs/adr-063-a-long-clip-is-decoded-the-way-its-reference-decodes-it.md)).

**Silero VAD and Moonshine Streaming (tiny, small), the next two of the requested list, were built
2026-10-02** for rc14 (§2). Silero's open question -- a traceable module, or only TorchScript/ONNX --
was answered by its wheel: a 40-line definition, with the weights read out of the JIT. Moonshine's
"encoder-decoder, existing template" estimate held for the phases and missed the reference, which
branches on an argument (ADR-064), and the tokenizer.

**Soprano TTS, Kyutai STT 1B and LFM2.5-Audio, the next three of the requested list, were built
2026-10-02** (§2). Each estimate held for its phases and missed elsewhere. Soprano was "an LM and a
vocoder" and was: its bill was a text front end of ~45 Python regexes, shipped as the reference's own
pattern strings for a new matcher ([ADR-067](../adrs/adr-067-a-regex-rule-table-ships-its-reference-patterns.md)).
Kyutai STT was "moshi-shaped, check the transformers layout first", and checking it found the port
diverges from Kyutai's own inference in two places; the user chose moshi
([ADR-068](../adrs/adr-068-kyutai-stt-follows-moshi-not-the-transformers-port.md)), which needed a ring
KV cache for its 750-position window over unbounded audio
([ADR-066](../adrs/adr-066-a-uniform-sliding-window-is-a-ring-kv-cache.md)). LFM2.5-Audio was "family 3
for ASR" and was, with NeMo's own encoder modules (its 692 conformer tensors load into NeMo's class) and
one off-by-one frame the reference adds; its speaking door (the user's "ASR first, then TTS") cost a
re-spelled depthformer and detokenizer and voices as files of system-prompt ids.

**Requested, unscoped (2026-09-25), still open:** Cohere ASR, Nemotron ASR and Voxtral Mini realtime.
**Kitten TTS is dropped** (the user, 2026-10-02): every release is ONNX-only, and the
zoo takes a model only through a PyTorch checkpoint. Most of the ASR names look like existing templates — two NVIDIA
checkpoints for the NeMo encoder template — which is the kind of estimate families 4 and 5 corrected,
so each is scoped against its checkpoint before it is costed. The backlog has one line each with what
to check first.

**The constraint that decides what is exportable at all** is not the template — it is peak memory
during conversion. `MultiPhase.export` made peak memory a *sum* where it should be a *max*, and P5.0
is closed as of 2026-09-17 with all three changes in
([ADR-039](../adrs/adr-039-a-phase-boundary-is-a-process-boundary.md)): dropping the traced module,
the wrapper and the converted MIL program **together** took Granite-Speech from 30.4 GB to 22.9 GB
peak RSS; each phase now packs its own weights as it converts, so what is carried between phases is
the on-disk payload rather than an F32 array; and `--isolate-phases` converts each phase in a child
process that spills its packed weights for the parent to memory-map.

**Of those, the one that moves the number is isolation.** Measured on Granite-Speech at Q8_0, packing
per phase left the peak where it was (20.99 → 21.11 GB) because the phase that sets the peak is the
40-layer decoder, which converts *last*, with almost nothing carried into it. Isolation took the
largest single process from **20.99 to 14.56 GB** and the whole process tree to **15.85 GB**. The ADR has the table, including the two results
that went the wrong way: isolation makes a small model's peak *worse* (kokoro 2.67 → 4.34 GB, the
framework floor paid twice), which is why it is off by default.

Voxtral-Mini-3B is still not exportable here and that is now a statement about the machine: its LM
phase needs ~14.4 GB of F32 weights beside ~14.4 GB of MIL constants whatever the export does around
it, so the floor is ~29 GB against 28. The measurements below are what a bigger machine picks it up
from.

## 4. Related Decisions and Artifacts

| | |
|---|---|
| Decisions | [ADR-151](../adrs/adr-151-a-masked-language-model-answers-two-interfaces.md), [ADR-004](../adrs/adr-004-mil-as-the-single-export-path.md), [ADR-005](../adrs/adr-005-export-config-and-task-registry.md), [ADR-013](../adrs/adr-013-one-door-per-task.md), [ADR-019](../adrs/adr-019-family-12-needs-no-attention-mask.md), [ADR-027](../adrs/adr-027-the-protobuf-owns-pieces-the-fast-tokenizer-owns-ids.md), [ADR-028](../adrs/adr-028-the-relative-attention-bias-is-a-mask.md), [ADR-033](../adrs/adr-033-a-decode-only-table-is-still-a-vocabulary-family.md), [ADR-035](../adrs/adr-035-a-shared-role-is-not-a-shared-table.md), [ADR-039](../adrs/adr-039-a-phase-boundary-is-a-process-boundary.md), [ADR-040](../adrs/adr-040-guidance-belongs-to-the-evaluation-not-the-integrator.md), [ADR-041](../adrs/adr-041-a-text-front-ends-rules-ship-as-data.md), [ADR-043](../adrs/adr-043-a-voice-that-is-attention-state-is-seeded-not-run.md), [ADR-044](../adrs/adr-044-a-front-end-that-chunks-returns-its-chunks-in-the-ids.md), [ADR-045](../adrs/adr-045-a-voice-is-a-file-of-driver-inputs-stamped-with-its-weights.md), [ADR-046](../adrs/adr-046-a-guidance-rule-the-integrator-cannot-express-stays-in-the-step-graph.md), [ADR-047](../adrs/adr-047-a-samplers-mass-its-bans-and-its-draw-are-the-callers-to-state.md), [ADR-053](../adrs/adr-053-a-codec-lms-voice-is-its-references-codes-stamped-with-the-codec.md), [ADR-054](../adrs/adr-054-a-tiktoken-vocabulary-is-merged-by-rank-in-the-shared-bpe.md), [ADR-062](../adrs/adr-062-a-classifier-says-how-many-answers-it-gives.md), [ADR-070](../adrs/adr-070-a-gpl-upstream-is-a-reference-not-a-dependency.md), [ADR-071](../adrs/adr-071-a-phoneme-table-declares-its-conventions.md), [ADR-094](../adrs/adr-094-a-speech-lm-recognizer-is-cut-at-quiet-points-and-its-cache-holds-one-piece.md), [ADR-097](../adrs/adr-097-a-streaming-checkpoint-runs-its-chunk-loop-behind-the-one-pass-door.md) |
| Retros | [Retro-006](../retros/retro-006-kokoro-shipped-noise.md), [Retro-005](../retros/retro-005-supertonic-fixed-text-length.md), [Retro-013](../retros/retro-013-retrofitting-eight-bespoke-converters.md), [Retro-039](../retros/retro-039-position-zero-was-not-row-zero.md), [Retro-040](../retros/retro-040-the-blocker-was-scoped-from-the-mechanism.md), [Retro-041](../retros/retro-041-two-transposes-merged-and-the-fusion-went-quiet.md), [Retro-046](../retros/retro-046-groups-greater-than-one-was-read-as-depthwise.md), [Retro-048](../retros/retro-048-the-exporters-own-passes-hid-from-its-own-shape-walk.md), [Retro-049](../retros/retro-049-being-more-precise-than-the-reference.md), [Retro-051](../retros/retro-051-a-negative-begin-doubled-the-slice.md), [Retro-052](../retros/retro-052-every-phase-was-right-and-the-join-was-wrong.md), [Retro-053](../retros/retro-053-the-repetition-penalty-compounded-per-occurrence.md), [Retro-054](../retros/retro-054-a-transposed-view-saved-fortran-ordered.md), [Retro-055](../retros/retro-055-a-feedback-loop-cannot-be-gated-free-running.md), [Retro-056](../retros/retro-056-a-fold-checked-after-the-reference-ran-checks-nothing.md), [Retro-057](../retros/retro-057-two-cached-stacks-wrote-one-caches-first-layers.md), [Retro-058](../retros/retro-058-a-size-stated-twice-was-never-compared.md), [Retro-062](../retros/retro-062-an-f32-wrapper-check-could-not-tell-a-spelling-from-a-defect.md), [Retro-063](../retros/retro-063-an-expand-as-was-lowered-as-an-identity.md), [Retro-064](../retros/retro-064-the-dft-basis-was-built-in-fp32.md), [Retro-065](../retros/retro-065-nemo-masks-were-baked-all-true.md), [Retro-068](../retros/retro-068-a-slice-end-the-walk-could-not-read-kept-the-whole-axis.md), [Retro-069](../retros/retro-069-a-mean-that-kept-its-axis-interleaved-a-concat.md), [Retro-078](../retros/retro-078-the-fusion-went-quiet-again.md), [Retro-079](../retros/retro-079-the-references-default-path-was-the-broken-one.md), [Retro-080](../retros/retro-080-a-gather-read-a-view-as-rows.md), [Retro-081](../retros/retro-081-piper-has-two-framings.md), [Retro-106](../retros/retro-106-a-wider-fusion-reached-a-walk-that-did-not-know-its-op.md) |
| Archive | [Flagship coverage, Aug 2026](../archive/ledger-2026-08-model-coverage.md) |
| Active tasks | [Backlog → Models](../backlog/active-index.md#models) |
