// Model signatures in the web build (ADR-148): `loadModel` brings `<file>.sig` along, `init({trustedKeys})`
// gives the engine its keys, and the engine's own check (the C++ one, compiled to WebAssembly) decides.
//
//   python tests/fixtures/make_signed_gguf.py /tmp/signed
//   node web/test/trust.mjs /tmp/signed [cpu|webgpu]     # webgpu: node --experimental-wasm-jspi
//
// The fixtures are signed by scripts/loom_sign.py (Python's `cryptography`), so this checks the WebAssembly
// build against a second implementation too.
import { readFile } from "node:fs/promises";
import { init } from "../dist/loom.mjs";

const [dir, flavour = "cpu"] = process.argv.slice(2);
const trustedKeys = await readFile(`${dir}/trusted_keys`, "utf8");
const warnings = [];
const warn = console.warn;
console.warn = (...args) => warnings.push(args.join(" "));

let failed = 0, total = 0;
const check = (name, ok, detail = "") => {
  total++;
  if (!ok) failed++;
  warn(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `: ${detail}` : ""}`);
};
const attempt = async (loom, file, options) => {
  try {
    const m = await loom.loadModel(file, options);
    const v = await m.call("infer", {});
    m.dispose();
    return `loaded ${v[0]}`;
  } catch (e) {
    return `refused: ${e.message}`;
  }
};

// require: only key A's files load, whether the signature comes from beside the file or is handed over.
const strict = await init({ flavour, env: { LOOM_VERIFY: "require" }, trustedKeys });
let r = await attempt(strict, `${dir}/signed.gguf`);
check("require: a file signed by a trusted key loads", r.startsWith("loaded"), r);
r = await attempt(strict, `${dir}/two_signers.gguf`);
check("require: the trusted signature is found after an unknown one", r.startsWith("loaded"), r);
for (const [file, why] of [["unsigned.gguf", "has no signature"], ["other_signer.gguf", "not a trusted key"],
                           ["tampered.gguf", "is not the one signed"], ["bad_signature.gguf", "does not verify"],
                           ["not_json.gguf", "not a DSSE envelope"]]) {
  r = await attempt(strict, `${dir}/${file}`);
  check(`require: ${file} is refused`, r.startsWith("refused") && r.includes(why), r.slice(0, 160));
}
const bytes = await readFile(`${dir}/signed.gguf`);
r = await attempt(strict, bytes, { signature: `${dir}/signed.gguf.sig` });
check("require: bytes with their signature handed over load", r.startsWith("loaded"), r);
r = await attempt(strict, bytes);
check("require: bytes with no signature are refused", r.includes("has no signature"), r.slice(0, 120));
r = await attempt(strict, `${dir}/signed.gguf`, { signature: false });
check("require: signature: false sends none", r.includes("has no signature"), r.slice(0, 120));

// The default is require: an unsigned file is refused with no env at all.
const plain = await init({ flavour, trustedKeys });
r = await attempt(plain, `${dir}/unsigned.gguf`);
check("default: an unsigned file is refused", r.includes("has no signature"), r.slice(0, 120));
r = await attempt(plain, `${dir}/signed.gguf`);
check("default: a file signed by a trusted key loads", r.startsWith("loaded"), r);

// warn: an unsigned file loads, a tampered one does not.
const lenient = await init({ flavour, env: { LOOM_VERIFY: "warn" }, trustedKeys });
r = await attempt(lenient, `${dir}/unsigned.gguf`);
check("warn: an unsigned file loads", r.startsWith("loaded"), r);
r = await attempt(lenient, `${dir}/tampered.gguf`);
check("warn: a tampered file is still refused", r.startsWith("refused"), r.slice(0, 120));

// No trusted keys: key A's file is just a file by an unknown signer.
const none = await init({ flavour, env: { LOOM_VERIFY: "require" } });
r = await attempt(none, `${dir}/signed.gguf`);
check("require, no keys: a signed file is refused", r.includes("not a trusted key"), r.slice(0, 120));

console.warn = warn;
console.log(`loom web trust (${strict.flavour}): ${total - failed}/${total} passed`);
process.exit(failed ? 1 : 0);
