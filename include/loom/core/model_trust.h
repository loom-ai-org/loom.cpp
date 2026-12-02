#pragma once

// Who published a model file, checked before the file is parsed (ADR-148).
//
// A model `x.gguf` is signed by a detached `x.gguf.sig` beside it: a DSSE envelope whose payload is an in-toto
// Statement naming the file's SHA-256 and size, signed with Ed25519. The engine checks it against the keys it
// trusts, then hashes the file, before `gguf_init_from_file` reads a byte of it:
//
//   * `loom.gguf.sig`, JSON:  {"payloadType": "application/vnd.in-toto+json", "payload": base64(statement),
//                              "signatures": [{"keyid": "<16 hex>", "sig": base64(64-byte Ed25519)}]}
//   * the statement:          {"_type": "https://in-toto.io/Statement/v1",
//                              "subject": [{"name": "x.gguf", "digest": {"sha256": "<64 hex>"}}],
//                              "predicateType": kPredicateType, "predicate": {"size": <bytes>}}
//   * what is signed:         DSSE's PAE: "DSSEv1 <len(type)> <type> <len(payload)> <payload>"
//   * a key's id:             the first 16 hex digits of the SHA-256 of its 32 raw bytes
//
// The subject's name is not checked: a file is renamed by caches and by the browser build's file system, and
// its digest is what identifies it. `scripts/loom_sign.py` writes keys and signatures.
//
// Trusted keys: those built in, the files `LOOM_TRUSTED_KEYS` names (separated like PATH), and the user's own
// `$XDG_CONFIG_HOME/loom/trusted_keys` (`~/.config/...`; `%APPDATA%\loom\trusted_keys` on Windows). A line is
// `ed25519 <base64 key> [name]`; `#` starts a comment.
//
// Policy, `LOOM_VERIFY`:
//   off      nothing is checked.
//   warn     a file that does not match its signature is refused; an unsigned file, or one signed by a key
//            not trusted here, loads with a warning.
//   require  only a file signed by a trusted key loads. The default.
//
// A host can set the policy for one load instead, with `ScopedPolicy`: loom-py's `verify=` argument.

#include <cstdint>
#include <string>
#include <vector>

namespace loom::trust {

inline constexpr const char* kPayloadType = "application/vnd.in-toto+json";
inline constexpr const char* kStatementType = "https://in-toto.io/Statement/v1";
inline constexpr const char* kPredicateType = "https://github.com/loom-ai-org/loom.cpp/model-signature/v1";

enum class Policy { Off, Warn, Require };

// The policy a load on this thread gets: a `ScopedPolicy` in force, else `LOOM_VERIFY`, else the default. Throws
// LoadError for a `LOOM_VERIFY` that is not off, warn or require: a misspelt policy must not quietly become a
// weaker one.
Policy policy();

// "off", "warn" or "require". Throws LoadError for anything else, naming `where` (the variable or the argument
// it came from), for the same reason.
Policy parse_policy(const std::string& value, const std::string& where);

// A host's own policy for the loads this thread makes while it lives, in place of `LOOM_VERIFY`: one file the
// user trusts, loaded unverified without turning the check off for the process. Per thread, because the choice
// belongs to one load, and a load another thread makes meanwhile must not inherit it; `LOOM_VERIFY` is
// process-wide, which is why it cannot serve here. A nested one restores the one it replaced.
class ScopedPolicy {
public:
    explicit ScopedPolicy(Policy p);
    ~ScopedPolicy();
    ScopedPolicy(const ScopedPolicy&) = delete;
    ScopedPolicy& operator=(const ScopedPolicy&) = delete;

private:
    int previous_;  // the override it replaced, or -1 for none
};

struct TrustedKey {
    std::string id;  // 16 hex digits
    std::string name;
    uint8_t key[32];
};

// Built in, then `LOOM_TRUSTED_KEYS`, then the user's config file. Throws LoadError for a file
// `LOOM_TRUSTED_KEYS` names that cannot be read, or a line that is not a key.
std::vector<TrustedKey> trusted_keys();

std::string key_id(const uint8_t key[32]);

struct Verification {
    enum class Status {
        Verified,       // signed by a trusted key, and the file is the one it signed
        Unsigned,       // no `.sig` beside the file
        UnknownSigner,  // a well-formed signature by no key trusted here
        Invalid,        // a malformed signature, a bad one by a trusted key, or a file that is not the one signed
    };
    Status status = Status::Unsigned;
    std::string sha256;  // hex, when the file was hashed (a valid signature by a trusted key)
    std::string key_id;  // the signer's, when known
    std::string signer;  // the trusted key's name
    std::string detail;  // why, for anything but Verified
};

// Checks `path` against `path + ".sig"`, whatever the policy. Results are kept for the process, keyed by the
// two files' sizes and modification times and by the trusted keys, so a Device sized from a file's metadata
// and the load that follows hash it once.
//
// A file that verifies is also recorded in a cache that outlives the process (Linux and macOS), so a machine
// hashes it once, not on every run: `LOOM_VERIFY_CACHE` names the cache file, or is "off"; by default it is
// `$XDG_CACHE_HOME/loom/verified` (`~/.cache/loom/verified`). An entry holds the file's device, inode, size,
// modification time and change time, its SHA-256 and its signer's key id. It is used only while all five are
// unchanged and the signer is still trusted. The change time is set by the kernel on any write and cannot be put
// back without root, so a file rewritten after it was verified is hashed again, even with its mtime restored.
Verification verify_file(const std::string& path);

// For tests and measurements: how many files this process has hashed in full, and dropping the per-process
// results so the next `verify_file` goes to the persistent cache or the file.
uint64_t files_hashed();
void forget_process_cache();

// What every loader calls before it parses a GGUF: applies `policy()` to `verify_file(path)`. Throws
// LoadError for what the policy refuses, warns on stderr for what it lets through unverified, and returns
// without reading anything when the policy is off. `what` names the caller in the message.
void check_file(const std::string& path, const char* what);

} // namespace loom::trust
