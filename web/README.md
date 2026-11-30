# loom in the browser

The engine compiled to WebAssembly, with ggml's WebGPU backend or its CPU backend, and a JavaScript API
over the same doors loom-py has. Any loom GGUF runs, because the file carries its own graphs and its own
driver ([ADR-139](../docs/adrs/adr-139-the-engine-runs-in-a-browser-on-webgpu-or-the-cpu.md)).

```js
import { init } from "loom-web";            // or "./dist/loom.mjs"

const loom = await init();                  // WebGPU where the browser has it, else the CPU
const lm = await loom.loadModel("https://huggingface.co/loom-ai-org/smollm2-360m-instruct-loom/resolve/main/smollm2-360m-instruct.gguf");
for await (const piece of lm.text2text.chatStream([{ role: "user", content: "Hi!" }])) console.log(piece);

const asr = await loom.loadModel(".../moonshine-tiny-q8_0.gguf");
const { text } = await asr.speech2text.transcribe(await decodeAudio(file, asr.sampleRate));

const tts = await loom.loadModel(".../pocket-tts-2m-q8_0_pc.gguf");
const voice = await tts.loadVoice(".../voices/alba.gguf");
const { samples, sampleRate } = await tts.text2speech.infer("Hello.", { voice });
```

## Two builds

| build | backend | runs in | calls |
|---|---|---|---|
| `loom-webgpu` | WebGPU (and the CPU for what it does not support) | Chrome/Edge 137+ (WebGPU and JSPI) | return Promises (JSPI) |
| `loom-cpu` | the CPU, WASM SIMD | any browser, Node 20+ | the same API, awaited alike |

`init()` picks `webgpu` when the page has a WebGPU adapter and JSPI, else `cpu`; `init({flavour})` names
one. Both run one thread: threads need a cross-origin-isolated page (COOP/COEP headers), which a library
cannot assume.

## The doors

* `model.text2text`: `generate`, `stream`, `chat`, `chatStream` (the file's chat template), `ids`.
  Options: `maxNewTokens`, `temperature`, `topK`, `topP`, `seed`. A file exported before token streams
  answers `stream` in one piece.
* `model.speech2text.transcribe(samples, {language, task, targetLanguage, timestamps})`: the engine's
  whole loop, as `Model.transcribe` in loom-py. `decodeAudio(file, model.sampleRate)` decodes and
  resamples with the browser's own decoder.
* `model.text2speech.infer(text, {voice, language, seed, steps, inputs})` and `.stream(...)`. A file with
  a vocabulary front end takes text. A phoneme-input file that carries its rule-based phonemizer
  (`model.hasPhonemizer`, ADR-145) takes text too: the engine runs the file's script in `language`, one of
  `model.contract.languages`, and the door warns about text it could not read (digits, symbols).
  `model.phonemize(text, language)` returns `{ipa, dropped}`, and `model.setLexicon({word: ipa}, {language})`
  adds entries to it. A phoneme-input file without one (Kokoro, VITS, Paradee) needs `phonemes: "..."` or
  `phonemize: async (text, language) => ipa`, because loom-py's phonemisers are Python; a `phonemize` callback
  also overrides a file's own. `voice` is a name from `model.voices`, or `await model.loadVoice(url)` for a
  model that takes voice files.
* `model.call(fn, inputs)`: the raw driver call, as `model.infer` in loom-py.

## Signed model files

The engine checks a model file against its detached signature before reading it, as natively (ADR-148).
`loadModel(url)` and `loadVoice(url)` fetch `<url>.sig` beside the file when it exists. For a model given as
bytes, pass `signature` (bytes, a URL or a path). `init({trustedKeys})` gives the engine keys to trust: a
trusted_keys file's text, or its `ed25519 <base64 key> name` lines. `init({env: {LOOM_VERIFY: "require"}})`
loads only files signed by a trusted key; the default, `warn`, refuses a file that fails its signature and
loads an unsigned one with a warning.

## Building

```sh
source ~/emsdk/emsdk_env.sh    # built and tested with emscripten 7.0.0
web/build.sh                   # both builds into web/dist/; `web/build.sh cpu` for one
```

## Testing against the native engine

```sh
python web/test/make_reference.py /tmp/webref --chat gemma-3-270m-it.gguf \
    --asr moonshine-tiny-q8_0.gguf --tts pocket-tts-2m-f32.gguf:voices/alba.gguf \
    --phoneme-tts paradee-8m-f32.gguf:af_heart
node web/test/gate.mjs /tmp/webref cpu
LOOM_GATE_SABOTAGE=1 node web/test/gate.mjs /tmp/webref cpu   # must fail every case
node web/test/browser_gate.mjs /tmp/webref webgpu             # the same cases in headless Chromium
```

Greedy text must match the native engine's exactly; a waveform must have the native length and be
within the case's SNR of it (60 dB for Paradee, 50 dB for Pocket-TTS's free-running latent loop; give
F32 TTS files, as above). On WebGPU, add `--experimental-wasm-jspi` and `npm install` here for Dawn's
Node bindings (`test/node_webgpu.mjs`), which run on the machine's real GPU. Headless Chromium on Linux
offers only SwiftShader, which has no `shader-f16`, so ggml-webgpu declines it and the WebGPU build runs
on its CPU there; `--headful` on a desktop uses the real GPU.

CI needs no model: `web/test/smoke.mjs` runs `tests/fixtures/make_gru_sweep_gguf.py`'s GRU and LSTM drivers
against the float64 references in the file, in both builds, and `web/test/phonemizer.mjs` takes text through
the toy phonemizer voice that `tests/fixtures/make_rule_based_phonemizer_gguf.py` writes as its fifth file.
`web/test/trust.mjs` loads `tests/fixtures/make_signed_gguf.py`'s signed, unsigned and tampered files under each
policy.

The demo page is `web/demo/index.html`; serve the `web/` directory (`python -m http.server -d web`) and
open `/demo/`.
