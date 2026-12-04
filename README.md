<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-inline-dark.svg">
    <img src="assets/logo-inline.svg" alt="" width="52" align="middle">
  </picture>
  &nbsp;loom.cpp
</h1>

<p align="center">
  <b>Speech, audio and language models on everything from a GPU to a Raspberry Pi Zero.</b><br>
  One self-describing GGUF per model · an engine that hardcodes no model · built on <a href="https://github.com/ggml-org/ggml">ggml</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/loom-py-rt/"><img alt="PyPI" src="https://img.shields.io/pypi/v/loom-py-rt?include_prereleases&label=pip%20install%20loom-py-rt&color=0969da"></a>
  <a href="https://huggingface.co/loom-ai-org"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20models-77-ffcc4d"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1a7f37"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/runs%20on-x86--64%20%C2%B7%20ARM64%20%C2%B7%20ARMv6%20%C2%B7%20Apple%20Silicon%20%C2%B7%20Windows-6e7781">
</p>

---

loom.cpp is a small inference engine for **speech recognition, text to speech, voice activity, speaker
and language identification, audio codecs, music and small language models**. Every model is a single
GGUF file that carries its weights, its compute graphs and the script that drives them, so the engine
runs **77 models** across speech, audio and text without compiling any model's network or decode loop
into the engine. Export a new checkpoint and it runs everywhere loom does.

## Highlights

* 🚀 **Faster than onnxruntime on a Raspberry Pi 4.** loom's int8 beats onnxruntime's int8 on all
  seven models measured, by **1.2x to 9.3x**. At F32 it is ahead on five, level on whisper and behind
  on Citrinet ([charts below](#performance)).
* 🍓 **Real time on a Raspberry Pi Zero.** Wake-word features, voice activity, tiny TTS voices and
  Citrinet ASR all run faster than real time on the Zero W's single 1 GHz ARM11 core with 512 MB of RAM,
  and its GPU's 12 QPUs make them **1.1x to 3.4x faster still**: a Piper-size voice too, with them.
* 📦 **One file per model.** Weights, graph topologies, driver script, tokenizer and voices travel
  together. Nothing to configure, and no Python needed at run time.
* 🧩 **77 models, one engine.** Whisper, Parakeet, Canary, Moonshine, Zipformer, Kokoro, Piper VITS,
  Pocket TTS, CosyVoice3, Qwen3-TTS, OmniVoice, Voxtral TTS, MusicGen, Qwen3, Gemma 3, PLaMo 3 and more
  ([catalogue](#supported-models)).
* ⚡ **CPU everywhere, GPU where you have one.** x86-64, ARM64, 32-bit ARMv6 and Apple Silicon on the
  CPU, on Linux, macOS and Windows; Vulkan, CUDA and Metal as optional backends.
* 🔢 **Per-channel int8 (`Q8_0_PC`)** with hand-tuned kernels for the Pi 4's Cortex-A72 and the Pi
  Zero's ARM11, beside ggml's own F32, F16 and Q4/Q8 formats.

## Quickstart

### Python

```sh
pip install "loom-py-rt[hub]"
```

```python
import loom

# Text to speech: Kyutai's Pocket TTS, 130 MB at int8, with 26 voices
tts = loom.Model.from_pretrained("loom-ai-org/pocket-tts-loom", "pocket-tts-q8_0_pc.gguf")
tts.text2speech.infer("Hello from a Raspberry Pi!").save("hello.wav")

# Speech recognition: Whisper, with timestamps (16 kHz mono audio)
import soundfile
audio, _ = soundfile.read("speech.wav")
asr = loom.Model.from_pretrained("loom-ai-org/whisper-small-loom")
print(asr.speech2text.infer(audio, language="en").text)
# ' And so my fellow Americans, ask not what your country can do for you, ...'

# A small chat model
lm = loom.Model.from_pretrained("loom-ai-org/gemma-3-270m-it-loom")
print(lm.text2text.chat("What is the capital of France?", temperature=0.0))
# 'The capital of France is Paris.'
```

Every model answers through the door named for what it does (`speech2text`, `text2speech`,
`text2text`, `speech2class`, `speech2embeddings`, `text2class`, `text2codes`, `codes2speech`). The
[loom-py README](https://github.com/loom-ai-org/loom-py) has an example for each.

### Command line (C++)

```sh
git clone https://github.com/loom-ai-org/loom.cpp && cd loom.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"$(nproc)"

loom_cli=build/tools/loom_cli/loom_cli
$loom_cli --model whisper-small.gguf --wav samples/jfk.wav                       # transcribe
$loom_cli --model pocket-tts-q8_0_pc.gguf --prompt "Hello from loom." --out hi.wav # speak
$loom_cli --model gemma-3-270m-it.gguf --chat --prompt "Tell me a joke."          # chat
```

CMake fetches every dependency (ggml, LuaJIT, nlohmann_json, Monocypher). Building for a GPU, for 32-bit ARM,
and running the tests are covered in [`docs/BUILDING.md`](docs/BUILDING.md).

### Signed model files

A model file carries code (its driver script), so the engine checks who published it before reading it
([ADR-148](docs/adrs/adr-148-a-model-file-is-checked-against-its-signature-before-it-is-parsed.md)).
`model.gguf` is signed by a detached `model.gguf.sig` (Ed25519 over the file's SHA-256), checked against the
keys you trust: the loom-ai-org key built into the engine, the files `LOOM_TRUSTED_KEYS` names, and
`~/.config/loom/trusted_keys`. The driver itself runs in a sandbox with no file, process or FFI access, whoever
signed it ([ADR-147](docs/adrs/adr-147-a-models-scripts-run-in-a-sandbox.md)).

* `LOOM_VERIFY=require` (the default): only files signed by a trusted key load.
* `LOOM_VERIFY=warn`: a file that does not match its signature is refused. An unsigned file, or one signed by a
  key you do not trust, loads with a warning. Use it for your own unsigned exports.
* `LOOM_VERIFY=off`: no check.

A host can also set the policy for one load, for one file you trust: loom-py's
`Model.from_file(path, verify=False)`, or the `trust::Options` argument of `GgufModel::load` in C++.

A machine hashes each file once: a verified file is recorded in `~/.cache/loom/verified` and not hashed again
until it changes (`LOOM_VERIFY_CACHE=off` disables that). On a small board fed from a machine you control, you can
also check there with `scripts/loom_sign.py verify KEYS model.gguf`, copy the file over, and run the board with
`LOOM_VERIFY=off`.

#### Publishing your own models

1. **Make a key pair, once.** `loom-sign keygen acme` (from `pip install "loom-exporter[sign]"`), or
   `scripts/loom_sign.py keygen acme` here. It writes:
   * `acme.key`, the secret half (mode 0600). Anyone who has it can sign as you. Never commit it, upload it or
     copy it to a build machine you do not control, and back it up offline: a lost key cannot be recovered, and
     a new one means every user has to accept it again.
   * `acme.pub`, the public half, one line: `ed25519 <base64 key> acme`. This is what you publish.
2. **Sign every file you publish, after its last change.** `loom-export CKPT -o model.gguf --sign-key acme.key`
   signs as it exports (each companion file too; `$LOOM_SIGN_KEY` works as well). For files made another way,
   voice files included: `loom-sign sign acme.key model.gguf voices/*.gguf`. A re-export or any edit needs a new
   signature: the engine refuses a file that is not the one its `.sig` signed.
3. **Check before uploading**: `scripts/loom_sign.py verify acme.pub model.gguf`, or load it with loom-py's
   `loom.Model.from_file("model.gguf", trusted_keys="acme.pub")`.
4. **Publish the file, its `.sig` and your `.pub` together.** On the Hugging Face Hub, put `model.gguf`,
   `model.gguf.sig` and `acme.pub` at the repo's top level (voices and their `.sig` files under `voices/`):
   `hf upload acme/my-tts ./out .`. loom-py's `from_pretrained` downloads each `.sig` with its file.
5. **Use one key for all your repos.** loom-py accepts one key per Hub owner (below): a repo of yours signed
   with a different key is refused by everyone who already uses another of your repos.
6. **Publish your key's id somewhere you control as well** (your website, your GitHub, the model card), so a
   user can check that the key their machine accepted is yours: `loom-sign keyid acme.pub`.

#### Trusting other publishers

A key line is `ed25519 <base64 key> [name] [scope=<pattern>]...`. With a scope, the key vouches only for files
whose origin matches it: `hf://<owner>/<repo>/<file>` for a Hub download, the file's absolute path otherwise.
`*` matches any run of characters, `/` included. So `scope=hf://acme/*` is every repo of the Hub user acme, and
`scope=/srv/models/acme/*` a directory. Without a scope a key vouches for any file, so give a third party's key
one: then one publisher's key cannot vouch for another's files
([ADR-149](docs/adrs/adr-149-a-third-partys-key-is-trusted-for-its-own-origins.md)).

```sh
python -m loom trust add acme.pub --scope 'hf://acme/*'   # loom-py; or loom.trust_key("acme.pub", scope=...)
python -m loom trust list                                  # every trusted key, with its scopes and source
python -m loom trust remove 56475aa75463474c               # by key id; the user's file only
```

Without loom-py, append the line to `~/.config/loom/trusted_keys` (`%APPDATA%\loom\trusted_keys` on Windows),
or name a file of key lines in `LOOM_TRUSTED_KEYS`. The engine reads them at every load. For one load only,
loom-py takes `trusted_keys=` and C++ takes `trust::Options::keys`.

#### A key accepted on first use

When loom-py's `from_pretrained` downloads from a repo outside loom-ai-org under `require`, and you have not
passed `trusted_keys=`, it looks for the repo's top-level `*.pub` before downloading the model:

* **The first time** it sees a repo of that owner, it trusts the key for `hf://<owner>/*` and warns
  ("trusting key ... on first use"). The line goes in your `trusted_keys` with a `# pinned on first use from
  ...` comment.
* **One key per Hub owner.** From then on, every repo of that owner must be signed by the same key: another of
  its repos publishing a different key is refused before anything is downloaded, and so is a repo publishing
  more than one key. Another owner is another domain, with its own key.

What to watch out for:

* **The first use is trusted on the repo's word.** A key that came from the repo shows the files are the ones
  the repo's owner signed, not who the owner is: whoever controls the repo can sign anything with a key of
  their own. Read the warning, and compare the key id with one the publisher shows somewhere else. If it does
  not match, or you would rather not trust it, `python -m loom trust remove <id>`.
* **A refused key change is the protection working.** The repo, or another repo of the same owner, now shows a
  key that is not the one you pinned: it may have been taken over. If the publisher really did replace its
  key, confirm that with them outside the repo, then `python -m loom trust remove <old id> --scope
  'hf://<owner>/*'` and load again, which pins the new key on its first use.
* **A key you add by hand for `hf://<owner>/*` counts as the pin**, and a repo with no `.pub` of its own still
  loads if it is signed by the owner's pinned key.
* **loom-ai-org's repos are never asked for a key**: the built-in key is their only one.

## Performance

Both engines were run on the same board, at the same precision, with the same thread count, inputs and
output length. **A bar past the dashed line means loom is faster**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/pi4-vs-onnxruntime-dark.svg">
  <img alt="Raspberry Pi 4: loom against onnxruntime. F32: VITS 1.36x, Pocket TTS 2.06x, Qwen3 1.06x, Moonshine 1.13x, whisper 1.00x, Citrinet 0.65x, tiny-voca 1.30x, Paradee 1.05x. Int8: VITS 5.04x, Pocket TTS 3.27x, Qwen3 3.45x, Moonshine 1.75x, whisper 1.17x, Citrinet 9.31x, tiny-voca 1.81x, Paradee 1.22x." src="assets/charts/pi4-vs-onnxruntime-light.svg" width="760">
</picture>

| Raspberry Pi 4, 4 threads | loom F32 | onnxruntime FP32 | loom int8 | onnxruntime int8 |
|---|---|---|---|---|
| VITS Piper en-GB · TTS, 3.3 s of speech | **0.80 s** | 1.08 s | **0.82 s** | 4.14 s |
| Pocket TTS · TTS, 4.8 s of speech¹ | **9.11 s** | 18.77 s | **4.25 s** | 13.88 s |
| Qwen3-0.6B · 24 tokens | **16.6 s** | 17.6 s | **4.15 s** | 14.28 s |
| Moonshine tiny · ASR, 11 s clip | **1.34 s** | 1.50 s | **0.85 s** | 1.49 s |
| whisper-small · ASR, 11 s clip | 20.7 s | 20.6 s | **12.5 s** | 14.7 s |
| Citrinet-256 · ASR, 11 s clip | 0.45 s | **0.29 s**² | **0.46 s** | 4.30 s² |
| tiny-voca · TTS, 5.4 s of speech | **0.40 s** | 0.52 s | **0.35 s**³ | 0.64 s³ |
| Paradee 1.3 · TTS, 5.9 s of speech | **0.71 s** | 0.74 s | **0.67 s** | 0.82 s |

The tiny models run below real time even on a Pi Zero, and the Zero's GPU speeds every one of them
up: on a board booted without `vc4-kms-v3d`, `device="auto"` runs the convolutions and matrix products on
its 12 QPUs ([ggml-vc4](backends/ggml-vc4/)) and the rest on the CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/pi-zero-rtf-dark.svg">
  <img alt="Raspberry Pi Zero W real-time factors, CPU then CPU plus VC4: WakeHuBERT 0.17, 0.12; Silero VAD 0.18, 0.16; sanoTTS heartnano 0.18, 0.17; sanoTTS heart 0.52, 0.27; Citrinet-256 0.65, 0.31; sanoTTS thorsten 0.72, 0.35; sanoTTS amy 2.30, 0.69; Moonshine tiny 1.80, 1.17; Conformer-CTC small 1.90, 1.39; Pocket TTS 2m 1.84, 1.39; VITS piper 5.70, 1.69; tiny-voca 2.44, 1.95; Paradee 2.54, 1.96; Pocket TTS 7m 3.94, 2.92; Pocket TTS 18m 4.85, 3.82." src="assets/charts/pi-zero-rtf-light.svg" width="760">
</picture>

| Raspberry Pi Zero W | audio | CPU | CPU + VC4 | speedup |
|---|---|---|---|---|
| WakeHuBERT tiny · wake word | 11.0 s | 1.83 s | **1.36 s** | 1.34x |
| Silero VAD | 11.0 s | 1.99 s | **1.74 s** | 1.15x |
| sanoTTS heartnano · TTS | 3.06 s | 0.56 s | **0.53 s** | 1.06x |
| sanoTTS heart · TTS | 3.18 s | 1.65 s | **0.87 s** | 1.89x |
| Citrinet-256 · ASR | 11.0 s | 7.14 s | **3.38 s** | 2.11x |
| sanoTTS thorsten (de) · TTS | 4.40 s | 3.17 s | **1.53 s** | 2.07x |
| sanoTTS amy · TTS | 5.90 s | 13.54 s | **4.08 s** | 3.32x |
| Moonshine tiny · ASR | 11.0 s | 19.77 s | **12.90 s** | 1.53x |
| Conformer-CTC small · ASR | 3.0 s | 5.70 s | **4.16 s** | 1.37x |
| Pocket TTS 2m · TTS | 4.80 s | 8.85 s | **6.66 s** | 1.33x |
| VITS Piper en-GB · TTS | 3.39 s | 19.38 s | **5.73 s** | 3.37x |
| tiny-voca · TTS | 5.39 s | 13.20 s | **10.48 s** | 1.25x |
| Paradee 1.3 · TTS | 5.85 s | 14.88 s | **11.48 s** | 1.30x |
| Pocket TTS 7m · TTS | 4.80 s | 18.91 s | **14.04 s** | 1.35x |
| Pocket TTS 18m · TTS | 4.80 s | 23.27 s | **18.33 s** | 1.27x |

Distilled Pocket TTS on a Pi 4 synthesises 4.8 s of speech in **0.59 s (2M)**, **1.07 s (7M)** and
**1.44 s (18M)** at int8. Every number above, with its protocol, the onnxruntime build, the GGUF
checksums and the x86 measurements, is in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

<sub>Pi Zero: each device's faster precision (F32 or Q8_0_PC), the median of three launches with the order
reversed every round; the same outputs on every launch. onnxruntime 1.28.0 (PyPI wheel). Pi 4 times are paired medians of five launches, with the board cooled to 60 °C
before each one. Both engines did the same work: the same samples, transcripts and tokens.
¹ Against the community ONNX export [`KevinAHM/pocket-tts-onnx`](https://huggingface.co/KevinAHM/pocket-tts-onnx),
since there is no official one. ² onnxruntime is timed from precomputed mel features; loom's time includes
its front end. ³ Each engine's int8 duration head moves a few frames, so the two make 1% different lengths
of audio: 1.81x per second of speech. The onnxruntime side is upstream's own ONNX file.</sub>

## Supported models

All on [huggingface.co/loom-ai-org](https://huggingface.co/loom-ai-org), ready for
`loom.Model.from_pretrained(...)`. Sizes are the GGUF on disk, with the int8 file first where both are
published. Each model keeps its upstream licence: † marks one that limits commercial use, and each model card
has the details.

### 🎙️ Speech recognition

| Model | Size | Languages | |
|---|---|---|---|
| [Whisper small](https://huggingface.co/loom-ai-org/whisper-small-loom) | 969 MB | 99 | transcribe and translate, timestamps |
| [Canary 1B v2](https://huggingface.co/loom-ai-org/canary-1b-v2-loom) | 3.9 GB | 25 | transcribe and translate, long-form |
| [Parakeet-TDT 0.6B v3](https://huggingface.co/loom-ai-org/parakeet-tdt-0.6b-loom) | 2.5 GB | 25 | |
| [Parakeet-RNNT 0.6B](https://huggingface.co/loom-ai-org/parakeet-rnnt-0.6b-loom) | 2.5 GB | en | |
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/loom-ai-org/nemotron-3.5-asr-streaming-0.6b-loom) | 2.6 GB | 35 | streaming, language prompt |
| [Nemotron-Labs Unified ASR 0.6B](https://huggingface.co/loom-ai-org/nemotron-labs-unified-asr-0.6b-loom) | 719 MB / 2.5 GB | 25 | language prompt, punctuation |
| [Qwen3-ASR 0.6B](https://huggingface.co/loom-ai-org/qwen3-asr-0.6b-loom) | 3.1 GB | 30 | |
| [oruk-loop-153M](https://huggingface.co/loom-ai-org/oruk-loop-153m-loom) † | 243 / 802 MB | en | Qwen3-ASR distilled into looped blocks |
| [Granite Speech 4.0 1B](https://huggingface.co/loom-ai-org/granite-speech-4.0-1b-loom) | 8.8 GB | 6 | transcribe and translate |
| [Kyutai STT 1B](https://huggingface.co/loom-ai-org/kyutai-stt-1b-en-fr-loom) | 4.2 GB | en, fr | streaming |
| [LFM2.5-Audio 1.5B](https://huggingface.co/loom-ai-org/lfm2.5-audio-1.5b-asr-loom) | 5.2 GB | en | |
| [SenseVoice Small](https://huggingface.co/loom-ai-org/sensevoice-small-loom) | 939 MB | zh, en, ja, ko, yue | |
| [Paraformer-large](https://huggingface.co/loom-ai-org/paraformer-zh-loom) | 866 MB | zh, en | non-autoregressive |
| [GigaAM v3 RNNT](https://huggingface.co/loom-ai-org/gigaam-v3-rnnt-loom) | 893 MB | ru, en | |
| [Zipformer small](https://huggingface.co/loom-ai-org/zipformer-small-loom) · [streaming](https://huggingface.co/loom-ai-org/zipformer-small-streaming-loom) | 58 / 140 MB · 61 / 143 MB | zh, en | streaming in 640 ms chunks |
| [Moonshine tiny](https://huggingface.co/loom-ai-org/moonshine-tiny-loom) | 31 / 110 MB | en | fast on a Pi |
| [Moonshine Streaming tiny](https://huggingface.co/loom-ai-org/moonshine-streaming-tiny-loom) · [small](https://huggingface.co/loom-ai-org/moonshine-streaming-small-loom) | 136 / 495 MB | en | streaming |
| [Conformer-CTC small](https://huggingface.co/loom-ai-org/conformer-ctc-small-loom) | 60 MB | en | |
| [Citrinet-256](https://huggingface.co/loom-ai-org/citrinet-256-ls-loom) · [Citrinet-1024](https://huggingface.co/loom-ai-org/citrinet-1024-loom) | 13 MB · 565 MB | en | real time on a Pi Zero (256) |
| [HuBERT Large](https://huggingface.co/loom-ai-org/hubert-large-ls960-ft-loom) · [data2vec-audio Base](https://huggingface.co/loom-ai-org/data2vec-audio-base-960h-loom) | 1.3 GB · 373 MB | en | |

### 🗣️ Text to speech

| Model | Size | Languages | |
|---|---|---|---|
| [Pocket TTS](https://huggingface.co/loom-ai-org/pocket-tts-loom) | 130 / 405 MB | en | 26 voices, takes text |
| Pocket TTS distilled [18M](https://huggingface.co/loom-ai-org/pocket-tts-18m-loom) · [7M](https://huggingface.co/loom-ai-org/pocket-tts-7m-loom) · [2M](https://huggingface.co/loom-ai-org/pocket-tts-2m-loom) | 31 · 11 · 4.2 MB | en | distilled, small enough for a Pi Zero |
| [Kokoro 82M](https://huggingface.co/loom-ai-org/kokoro-82m-loom) | 325 MB | en | |
| [kale-tts-1-tiny](https://huggingface.co/loom-ai-org/kale-tts-1-tiny-loom) | 113 / 202 MB | en | 10 voices, takes text |
| [Paradee 8M](https://huggingface.co/loom-ai-org/paradee-8m-loom) | 20 / 35 MB | en, hi, fr, es | 8 voices, Kokoro distilled |
| [Piper VITS en-GB miro](https://huggingface.co/loom-ai-org/vits-piper-en-gb-miro-loom) | 63 MB | en-GB | |
| [Vaniq-Edge](https://huggingface.co/loom-ai-org/vaniq-edge-loom) | 12 / 34 MB | en | an 8.9M-parameter VITS |
| [tiny-voca](https://huggingface.co/loom-ai-org/tiny-voca-loom) | 6.9 / 21 MB | en | 2 voices, no neural vocoder |
| [sanoTTS](https://huggingface.co/loom-ai-org/sanotts-loom) | 1–9 MB | 14 | 28 tiny voices (GPL-3.0) |
| [Vocetta2 1M](https://huggingface.co/loom-ai-org/vocetta2-1m-loom) · [500K](https://huggingface.co/loom-ai-org/vocetta2-500k-loom) · [276K](https://huggingface.co/loom-ai-org/vocetta2-276k-loom) | 2.9 · 1.2 · 0.6 MB | en | a whole TTS in under 3 MB |
| [AuroraTTS-100K](https://huggingface.co/loom-ai-org/auroratts-100k-loom) | 0.5 MB | en | 96K parameters, a DSP synthesizer |
| [Supertonic 2](https://huggingface.co/loom-ai-org/supertonic-2-loom) | 268 MB | 5 | takes text |
| [Soprano 1.1 80M](https://huggingface.co/loom-ai-org/soprano-1.1-80m-loom) | 441 MB | en | 32 kHz |
| [SpeechT5](https://huggingface.co/loom-ai-org/speecht5-tts-loom) | 636 MB | en | voice files |
| [Matcha-TTS](https://huggingface.co/loom-ai-org/matcha-tts-ljspeech-loom) · [StyleTTS2](https://huggingface.co/loom-ai-org/styletts2-ljspeech-loom) | 129 · 411 MB | en | LJSpeech |
| [Chatterbox](https://huggingface.co/loom-ai-org/chatterbox-loom) | 2.7 GB | en | |
| [Fun-CosyVoice3 0.5B](https://huggingface.co/loom-ai-org/fun-cosyvoice3-0.5b-loom) | 3.4 GB | 9 | voice cloning |
| [OmniVoice](https://huggingface.co/loom-ai-org/omnivoice-loom) † | 3.2 GB | 600+ | voice design and cloning |
| [Audio8-TTS Realistic 0.6B](https://huggingface.co/loom-ai-org/audio8-tts-realistic-0.6b-loom) + [its codec](https://huggingface.co/loom-ai-org/audio8-tts-codec-loom) | 650 MB / 2.4 GB + 523 MB | 23 | 44.1 kHz, voice cloning |
| [Qwen3-TTS 0.6B](https://huggingface.co/loom-ai-org/qwen3-tts-12hz-0.6b-loom) + [its codec](https://huggingface.co/loom-ai-org/qwen3-tts-tokenizer-12hz-loom) | 4.1 GB + 456 MB | 10 | voice cloning |
| [F5-TTS v1](https://huggingface.co/loom-ai-org/f5-tts-v1-base-loom) † | 1.4 GB | en, zh | voice cloning |
| [VoxCPM2](https://huggingface.co/loom-ai-org/voxcpm2-loom) | 9.3 GB | 30 | 48 kHz |
| [Voxtral 4B TTS](https://huggingface.co/loom-ai-org/voxtral-4b-tts-2603-loom) † | 16 GB | 9 | voice files |
| [LFM2.5-Audio 1.5B](https://huggingface.co/loom-ai-org/lfm2.5-audio-1.5b-tts-loom) | 5.5 GB | en | 4 voices |
| [Dia 1.6B](https://huggingface.co/loom-ai-org/dia-1.6b-loom) + [DAC 44 kHz](https://huggingface.co/loom-ai-org/dac-44khz-loom) | 6.4 GB + 217 MB | en | dialogue |
| [MOSS-TTS v1.5](https://huggingface.co/loom-ai-org/moss-tts-local-transformer-v1.5-loom) + [its codec](https://huggingface.co/loom-ai-org/moss-audio-tokenizer-v2-loom) | 17 GB + 4.3 GB | 31 | 48 kHz stereo, voice cloning |

### 🎧 Audio understanding

| Model | Size | |
|---|---|---|
| [Silero VAD v6](https://huggingface.co/loom-ai-org/silero-vad-loom) | 4.3 MB | voice activity, every 32 ms |
| [MarbleNet VAD v2](https://huggingface.co/loom-ai-org/marblenet-vad-v2-loom) | 0.5 MB | voice activity, every 20 ms, 6 languages |
| [pyannote segmentation 3.0](https://huggingface.co/loom-ai-org/pyannote-segmentation-3.0-loom) | 6 MB | who speaks when, up to 3 speakers |
| [ECAPA VoxLingua107](https://huggingface.co/loom-ai-org/ecapa-voxlingua107-loom) | 85 MB | spoken language id, 107 languages |
| [TitaNet-Large](https://huggingface.co/loom-ai-org/titanet-large-loom) | 89 MB | speaker embeddings |
| [WakeHuBERT tiny](https://huggingface.co/loom-ai-org/wakehubert-tiny-loom) | 1.2 MB | streaming features for wake words |

### 💬 Language models and text

| Model | Size | |
|---|---|---|
| [Qwen3 0.6B Base](https://huggingface.co/loom-ai-org/qwen3-0.6b-base-loom) | 2.4 GB | completion |
| [Gemma 3 270M IT](https://huggingface.co/loom-ai-org/gemma-3-270m-it-loom) | 1.1 GB | chat |
| [SmolLM2 360M Instruct](https://huggingface.co/loom-ai-org/smollm2-360m-instruct-loom) | 1.4 GB | chat |
| [LFM2 350M](https://huggingface.co/loom-ai-org/lfm2-350m-monolithic-loom) ([modular export](https://huggingface.co/loom-ai-org/lfm2-350m-modular-loom)) | 1.4 GB | completion |
| [FLAN-T5 small](https://huggingface.co/loom-ai-org/flan-t5-small-loom) | 309 MB | instructions, encoder-decoder |
| [PLaMo 3 Translate 0.8B](https://huggingface.co/loom-ai-org/plamo-3-translate-0.8b-loom) † | 3.6 GB | translation, 60 languages |
| [DistilBERT NER](https://huggingface.co/loom-ai-org/distilbert-ner-loom) | 261 MB | named entities |
| [Punctuate-All](https://huggingface.co/loom-ai-org/punctuate-all-loom) | 1.1 GB | punctuation, 12 languages |

### 🎵 Music and audio codecs

| Model | Size | |
|---|---|---|
| [MusicGen small](https://huggingface.co/loom-ai-org/musicgen-small-loom) † + [EnCodec 32 kHz](https://huggingface.co/loom-ai-org/encodec-32khz-loom) † | 2.1 GB + 118 MB | text to music |
| [SNAC 24 kHz](https://huggingface.co/loom-ai-org/snac-24khz-loom) | 53 MB | codec decoder |

Something missing? [loom-exporter](https://github.com/loom-ai-org/loom-exporter) turns a PyTorch
checkpoint into a loom GGUF, and a new family is an export, not engine code.

## Where it runs

| Platform | CPU | GPU | Install |
|---|---|---|---|
| Linux x86-64 | ✅ every x86-64 CPU (the best kernel is picked at load) | Vulkan, CUDA | `pip install loom-py-rt` |
| Linux ARM64: Raspberry Pi 3/4/5, Jetson, Graviton | ✅ NEON, tuned for the Pi 4's Cortex-A72 | Vulkan | `pip install loom-py-rt` |
| Linux ARMv6: Raspberry Pi Zero, Zero W, Pi 1 | ✅ tuned for the ARM1176's VFP | — | [wheel on the release page](https://github.com/loom-ai-org/loom-py/releases/latest) |
| macOS on Apple Silicon | ✅ with Accelerate | Metal | `pip install loom-py-rt` |
| macOS on Intel | ✅ built and imported in CI, best effort | — | `pip install loom-py-rt` |
| Windows x64 | ✅ every x86-64 CPU (the best kernel is picked at load) | Vulkan | [Python 3.12 wheels on the release page](https://github.com/loom-ai-org/loom-py/releases/latest) |
| A web browser, or Node | ✅ WebAssembly with SIMD, one thread | WebGPU (Chrome, Edge), experimental | [`web/`](web/README.md): `web/build.sh`, then `import { init } from "loom.mjs"` |

GPU backends are separate, small packages (`pip install "loom-py-rt[vulkan]"`, `[cuda]`, `[metal]`) and
the engine falls back to the CPU for anything a backend cannot run. On Windows the Vulkan backend is a
release-page wheel too.

## How it works

```mermaid
flowchart LR
    ckpt["PyTorch checkpoint"] -->|loom-exporter| gguf
    subgraph gguf["one .gguf file"]
        direction TB
        w["weights"]
        g["graph topologies (JSON)"]
        d["driver script (Lua)"]
        t["tokenizer · voices · chat template"]
    end
    gguf --> engine["loom.cpp<br/>builds the ggml graphs at run time"]
    engine --> cpu["CPU: x86-64 · ARM64 · ARMv6"]
    engine --> gpu["GPU: Vulkan · CUDA · Metal"]
```

The engine knows nothing about any model. It reads the graphs a file declares, builds them with ggml,
and runs the file's own driver script, which decides how they are called: an encoder once, a decoder
in a loop, a vocoder at the end. Everything specific to a model is decided when it is exported, which
keeps the engine small enough for the boards it targets.

What is not per model, but per task, is in the engine, so every host gets the same behaviour:

| | |
|---|---|
| `loom::text::generate` | the decode loop, with each checkpoint's own stop tokens and sampling defaults |
| `loom::ChatTemplate` | a conversation formatted the way the checkpoint was tuned |
| `loom::audio::transcribe` | long-form ASR: windowing, segments, and seeking to where the model closed the last one |
| `loom::Session` | the model's graphs registered and its caches attached |

A model also says what it is, so a host never has to recognise one:

```cpp
const loom::ModelContract contract = loom::ModelContract::read(model);
contract.task;             // "automatic-speech-recognition"
contract.interface_name(); // "speech2text"
```

## Documentation

| | |
|---|---|
| [`docs/BUILDING.md`](docs/BUILDING.md) | building from source, the ggml patches, 32-bit ARM, GPU backends, running the tests |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | every benchmark table, with its protocol, provenance and caveats |
| [`docs/SPECIFICATION.md`](docs/SPECIFICATION.md) | the self-describing GGUF and why the engine hardcodes nothing |
| [`docs/HIGH-LEVEL-API.md`](docs/HIGH-LEVEL-API.md) | the task doors, and what a file declares so a host can dispatch it |
| [`docs/backlog/active-index.md`](docs/backlog/active-index.md) | open work and what is next, for all three repos |
| [`docs/`](docs/) | the project knowledge base: [epics](docs/epics/) (how each area works), [ADRs](docs/adrs/) (why each choice was made), [retros](docs/retros/) (what broke and what it taught) |

## The three repos

| | |
|---|---|
| [**loom.cpp**](https://github.com/loom-ai-org/loom.cpp) | this one: the engine, its primitives and its Lua bridge |
| [**loom-py**](https://github.com/loom-ai-org/loom-py) | Python bindings, published on PyPI as `loom-py-rt` |
| [**loom-exporter**](https://github.com/loom-ai-org/loom-exporter) | turns a PyTorch checkpoint into a GGUF this engine runs |

## Acknowledgements

The coding, debugging and documentation of loom.cpp were assisted by
[Claude Code](https://claude.com/claude-code) agents.

## Licence

MIT, see [`LICENSE`](LICENSE). Each model on the Hub keeps the licence of the checkpoint it was exported
from.
