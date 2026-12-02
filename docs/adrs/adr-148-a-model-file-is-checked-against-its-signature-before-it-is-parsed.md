---
type: adr
status: accepted
date: 2026-11-30
domain: packaging
tags: [security, signing, ed25519, sha256, dsse, in-toto, distribution]
supersedes: []
---

# ADR-148: A Model File Is Checked Against Its Signature Before It Is Parsed

Serves [Epic-08](../epics/epic-08-packaging-and-release.md). Pairs with
[ADR-147](adr-147-a-models-scripts-run-in-a-sandbox.md): this ADR says who published a file, and ADR-147 limits
what any file can do.

## Context

Models reach users as GGUFs on the Hugging Face Hub, through loom-py's `from_pretrained`, `loom_cli` and the
browser build. Nothing tied a file to its publisher. A file changed on its way to the user, or a look-alike
upload, loaded like the original, and before ADR-147 its driver could run commands.

The engine also parses what it is given with ggml's GGUF parser, whose memory safety is ggml's. A check that
needs the file parsed first would expose that parser to every unverified file.

## Options

* **Hugging Face's own hashes.** The Hub records a SHA-256 for every LFS file. That shows the bytes are the ones
  on the Hub, not who put them there, and it covers neither local files nor other hosts.
* **A signature inside the GGUF**, as a metadata key. It needs the file parsed before it is verified, or a
  canonical form of the GGUF that leaves the signature key out. Every published file would also have to be
  re-exported. Rejected.
* **Sigstore keyless signing in the engine** (an OIDC identity plus a transparency log). Checking it needs X.509
  chains and Rekor inclusion proofs, which is too much for an engine that runs on a Pi Zero and in a browser.
  It can sit on the publishing side, outside the engine.
* **The OpenSSF model-signing format as is.** Its key-based mode is built around ECDSA and certificates.
  This ADR uses the same layers (an in-toto Statement in a DSSE envelope), so moving to it later changes the
  key type, not the shape.
* **A detached Ed25519 signature over an in-toto Statement naming the file's SHA-256, checked before parsing.**
  Chosen.

## Decision

1. **The file and its signature.** `x.gguf` is signed by `x.gguf.sig` beside it:
   * a DSSE envelope, `payloadType` `application/vnd.in-toto+json`;
   * its payload, an in-toto Statement v1 with one subject (the file's SHA-256), predicate type
     `https://github.com/loom-ai-org/loom.cpp/model-signature/v1`, and the file's size as the predicate;
   * an Ed25519 signature over DSSE's PAE, with the key id (the first 16 hex digits of the SHA-256 of the
     public key).

   The format is written out in `include/loom/core/model_trust.h`. Because the signature is detached, the
   published files can be signed as they are, with no re-export.
2. **Checked before the parser.** `GgufModel::load`, `GgufModel::load_metadata` and `load_voice` call
   `trust::check_file` before `gguf_init_from_file`:
   1. read the `.sig` (at most 64 KB);
   2. check the signature against the trusted keys;
   3. only then hash the file and compare its digest and size.

   A process keeps its results, keyed by both files' sizes and modification times and by the trusted keys.
   So the metadata read that sizes a Device and the load that follows hash a file once.
3. **Ed25519 from Monocypher, SHA-256 of our own.**
   * Ed25519 is Monocypher 4.0.2's `crypto_ed25519_check` (RFC 8032; BSD-2-Clause or CC0; two C files fetched
     by hash). The engine only verifies and never holds a secret key.
   * SHA-256 is `loom::Sha256`, with the x86 SHA extensions where the CPU has them.
4. **Trusted keys.**
   * Built in: the loom-ai-org key, key id `0a745d8850e611a4` (generated 2026-12-01). Its holder keeps the
     secret half; `kBuiltInKeys` has the public one.
   * The files `LOOM_TRUSTED_KEYS` names. A file named there that is missing is an error.
   * The user's own `~/.config/loom/trusted_keys` (or `$XDG_CONFIG_HOME`, or `%APPDATA%` on Windows).
   * A key can be limited to the origins it vouches for, and a third-party repo's key is pinned on first use:
     [ADR-149](adr-149-a-third-partys-key-is-trusted-for-its-own-origins.md).
   * A compiled-in revocation list overrides all of them.
5. **Policy, `LOOM_VERIFY`.**
   * `off`: nothing is checked.
   * `warn`: a file that fails its signature is refused; an unsigned file, or one by a key not trusted here,
     loads with a warning.
   * `require`: only a file signed by a trusted key loads. **This is the default.** A host that loads unsigned
     files on purpose (a developer's own export, a test suite) says so with `warn` or `off`. The test suites
     run with `off` (ctest sets it for every test; the web tests pass it to `init`), and `test_model_trust`
     and `web/test/trust.mjs` set each policy themselves.

   Any other value is an error, so a misspelt policy never quietly becomes a weaker one.

   **A host can set the policy for one load**, in place of `LOOM_VERIFY`: `GgufModel::load`,
   `GgufModel::load_metadata` and `load_voice` take a `verify` argument, which is loom-py's `verify=`
   (`Model.from_file(path, verify=False)`). One file the user trusts loads unverified, and every other load
   keeps the default. Unset, the argument leaves the policy to `LOOM_VERIFY`, so no existing caller changes.
   It is an argument, not a setting:
   * `LOOM_VERIFY` is process-wide. A host that set it around one load would also change the policy for a
     load another thread made at the same time.
   * A per-thread setting (loom.cpp#156 first had one) fixes that, but holds only on the thread that set it. A
     load the engine one day made on a worker thread would silently fall back to `LOOM_VERIFY`, so a host's
     `require` could become `off` there. An argument travels with the load.

   A refusal names the switch that refused it: `LOOM_VERIFY=require`, or the loader's policy. A host that
   chose does not read `LOOM_VERIFY` at all, so a misspelt one does not fail its load.

6. **A machine hashes a file once** (Linux, macOS). A file that verifies is recorded in a cache that outlives
   the process: `~/.cache/loom/verified`, `$XDG_CACHE_HOME`, or the file `LOOM_VERIFY_CACHE` names, which can
   also be `off`. An entry holds the file's device, inode, size, mtime and ctime, its SHA-256 and its signer's
   key id. It answers only while all five match and the signer is still trusted.
   * The ctime is what makes it safe. The kernel sets it on every write, and an unprivileged process cannot put
     it back, so a file rewritten in place is hashed again even with its mtime restored.
   * Only files whose mtime and ctime are at least 2 s old are recorded. Timestamps come from a coarse clock
     (one tick is a few ms, and FAT's mtime has 2 s), and a write in the same tick changes neither. This is
     git's "racy index" rule, for the same reason.
   * Only Verified results are kept. Damaged lines are skipped, so a bad cache costs a hash, never trust.
   * Anyone who can write to the user's cache can already run code as that user, so the cache adds no way in.
   * There is no cache on Windows (its `st_ctime` is the creation time) or in the browser (no persistent file
     system).

   This answers the cost on small boards without turning the check off there. The Pi Zero pays its 15 MB/s
   once per file, not on every run.
7. **Checking upstream instead.** A board fed from a machine the user controls can skip the check entirely:
   check on that machine with `scripts/loom_sign.py verify KEYS FILE` (the same check, in Python), copy the
   file over, and run the board with `LOOM_VERIFY=off`. ADR-147's sandbox still applies there, since it costs
   nothing. The default does not depend on the build. The documented Pi workflow downloads on the board itself
   (`from_pretrained` on the ARMv6 wheel), where an `off` default would leave the least protected device
   unchecked without saying so.
8. **Signing is `scripts/loom_sign.py`** (`keygen`, `sign`, `verify`, `keyid`), on Python's `cryptography`.
   Its `verify` is a second implementation of the engine's check. The CI fixtures are signed with it and checked
   by the C++ one.

## Measured

| Check | Result |
| :--- | :--- |
| SHA-256, FIPS 180-4 vectors, both compressions | match |
| SHA extensions against portable, every length 0 to 1,100 bytes, whole and in uneven pieces | identical |
| Ed25519, RFC 8032 vectors 1 and 2, and each with one bit flipped | accept, then reject |
| `test_model_trust`, 9 fixture files signed in Python, verdicts and the three policies | 43/43 |
| Sabotage: Ed25519 check always true / digest not compared / `load_metadata` not checked / one SHA-NI constant changed | 41/43, 37/43, red, red |
| Throughput, 2.39 GB file in page cache, Ryzen 3 3250U | 714-866 MB/s with SHA-NI (2.8-3.4 s), 220 MB/s portable; equal to `sha256sum` |
| Throughput, Pi 4, 400 MB file in page cache, portable (no SHA-256 instructions) | 112 MB/s at -O3 (wheels), 100 at -O2: 0.9 s per 100 MB, about 21 s for a 2.4 GB LLM. The textbook loop did 56; OpenSSL's hand-written scalar code does 144 |
| Throughput, Pi Zero W, 32 MB in RAM, portable | 15 MB/s: about 0.9 s for Citrinet-256's 13 MB, 7 s for 100 MB. OpenSSL's ARMv6 assembly does 19 |
| `loom_cli`, Qwen3 2.39 GB signed (`--n-predict 1`, dev box) | `off` 1.99-2.01 s; `require` first run 5.07 s, then 1.96 and 1.93 s from the cache |
| Cache, in `test_model_trust` | a settled file is hashed once; one byte rewritten with size and mtime restored is hashed again and refused; a key no longer trusted is not taken from the cache; junk lines are skipped; `LOOM_VERIFY_CACHE=off` hashes every time. 61/61 |
| Cache sabotage: ctime not compared / no 2 s rule / an untrusted key taken | 59/61, 4 checks fail, 60/61 |

## Consequences

* **Positive:** a file that changed after it was signed never reaches the parser. Under `require`, neither
  does a file from a publisher the user has not chosen to trust.
* **Positive:** the published zoo is signed without re-exporting it. Each file gains a `.sig` beside it.
* **Negative:** the first verified load of a file on a machine hashes all of it: 3 s for a 2.4 GB LLM on the
  dev box, 0.9 s per 100 MB on a Pi 4 and about 7 s on a Pi Zero. Later loads cost nothing (decision 6), except
  on Windows and in the browser, which keep no cache. ARMv8's SHA-256 instructions (Pi 5, Apple Silicon) would
  make the first load faster there; the Pi 4 has none.
* **Negative:** an export must be signed again after any change, or its `.sig` deleted, or it is refused.
* **The zoo is signed (2026-12-02).** All 263 GGUF files in the 77 loom-ai-org model repos (126 models, 137
  voices) carry a `.sig` by the built-in key. Each was signed from the staged release copy after its SHA-256
  matched the Hub's. The full card gate then passed under `require` on fresh Hub downloads, as it did under
  `warn`. A file published from now on needs its `.sig` uploaded with it, or the default refuses it.
* **Negative:** a developer's own fresh export is refused until it is signed (`scripts/loom_sign.py`, with
  their key in `~/.config/loom/trusted_keys`) or loaded with `LOOM_VERIFY=warn`. The refusal message says
  both.
* **Limits:**
  * A signature says who published a file, not that it is benign. ADR-147's sandbox is what limits a signed
    file too.
  * A voice file is checked on its own; nothing yet binds it to the model it was made for.
  * The `.sig` subject's name is not checked, because caches and the browser rename files. The digest
    identifies the file.
