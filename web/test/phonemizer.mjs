// The web `phonemes` path (ADR-145): a voice that carries its rule-based phonemizer takes text in the browser,
// through the engine's `Tokenizer::phonemize`, with no model to download.
//
//   python tests/fixtures/make_rule_based_phonemizer_gguf.py t.gguf k.gguf n.gguf b.gguf /tmp/voice.gguf
//   node web/test/phonemizer.mjs /tmp/voice.gguf [cpu|webgpu]     # webgpu: node --experimental-wasm-jspi
//
// The fixture's toy script maps "a" -> "ɑ" and "b" -> "β" in language x, has no data for y, drops anything
// else, and takes a lexicon. Its driver returns the ids it was given, so `text2speech.infer(text)` shows
// which ids the text became.
import { init } from "../dist/loom.mjs";

const [file, flavour = "cpu"] = process.argv.slice(2);
// The fixtures are unsigned exports; web/test/trust.mjs tests the signature check (ADR-148).
const loom = await init({ flavour, env: { LOOM_VERIFY: "off" } });
const model = await loom.loadModel(file);

const warnings = [];
const warn = console.warn;
console.warn = (...args) => warnings.push(args.join(" "));
const ids = (ipa) => [...model.tokenize(ipa)];
// A door that throws is a failed check that says why, not a crash before the summary.
const spoken = async (text, options = {}) => {
  try {
    return [...(await model.text2speech.infer(text, options)).samples];
  } catch (e) {
    return `threw: ${e.message}`;
  }
};
const throws = async (fn) => {
  try {
    await fn();
    return "";
  } catch (e) {
    return e.message;
  }
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

let failed = 0, total = 0;
const check = (name, ok, detail = "") => {
  total++;
  if (!ok) failed++;
  warn(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `: ${detail}` : ""}`);
};

check("the file carries a phonemizer", model.hasPhonemizer === true);
check("its languages are the file's", same(model.contract.languages, ["x", "y"]), JSON.stringify(model.contract.languages));

let r = model.phonemize("ab1");
check("phonemize, the first language by default", r.ipa === "ɑβ" && r.dropped === "1", JSON.stringify(r));
r = model.phonemize("ab", "y");
check("phonemize in a language with no data drops it all", r.ipa === "" && r.dropped === "ab", JSON.stringify(r));
let message = await throws(() => model.phonemize("ab", "z"));
check("phonemize refuses an undeclared language", message.includes("x, y"), message);

warnings.length = 0;
let got = await spoken("ab1");
check("text2speech.infer(text) speaks the file's IPA", same(got, ids("ɑβ")) && got.length > 0, JSON.stringify(got));
check("and warns about what it could not read", warnings.length === 1 && warnings[0].includes('"1"'), warnings.join(" | "));

warnings.length = 0;
got = await spoken("ab");
check("text it reads in full gives no warning", same(got, ids("ɑβ")) && warnings.length === 0,
  `${JSON.stringify(got)} ${warnings.join(" | ")}`);

message = await throws(() => model.text2speech.infer("ab", { language: "z" }));
check("infer refuses an undeclared language", message.includes("x, y"), message);

got = await spoken("ab", { phonemize: async (text, language) => (language === "x" ? "β" : "?") });
check("a phonemize callback overrides the file's", same(got, ids("β")), JSON.stringify(got));

model.setLexicon({ ab: "β" }, { language: "x" });
got = await spoken("ab");
check("setLexicon reaches the file's phonemizer", same(got, ids("β")) && same(model.phonemize("ba").ipa, "βɑ"), JSON.stringify(got));

let chunks = [];
try {
  for await (const piece of model.text2speech.stream("ba. aa.")) chunks.push(...piece.samples);
} catch (e) {
  chunks = `threw: ${e.message}`;
}
check("stream takes text too, a sentence at a time", same(chunks, [...ids("βɑ"), ...ids("ɑɑ")]), JSON.stringify(chunks));

console.warn = warn;
console.log(`loom web phonemizer (${loom.flavour}): ${total - failed}/${total} passed`);
process.exit(failed ? 1 : 0);
