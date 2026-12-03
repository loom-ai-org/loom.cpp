#include "loom/core/model_trust.h"

#include "loom/core/sha256.h"
#include "loom/loom_errors.h"

#include "utf8_path.h"

#include <nlohmann/json.hpp>

extern "C" {
#include "monocypher-ed25519.h"
}

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <system_error>
#include <tuple>
#include <unordered_map>

// The verified-file cache needs a file's change time (ctime), which the kernel sets on every write and which no
// unprivileged call can set back. Windows has no such field (its st_ctime is the creation time), and the browser
// build has no persistent file system, so neither keeps one.
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#define LOOM_TRUST_PERSISTENT_CACHE 1
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

namespace loom::trust {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

// The keys every build trusts: the public half of the loom-ai-org key, which signs the published zoo. Its secret
// half stays with whoever publishes the zoo, and the engine never holds one (ADR-148). Key id 0a745d8850e611a4,
// which tests/ci/test_model_trust.cpp pins, so a damaged string here fails CI instead of trusting nothing.
struct BuiltInKey {
    const char* name;
    const char* base64;
};
constexpr BuiltInKey kBuiltInKeys[] = {
    {"loom-ai-org", "mcsz+bCuYyQ7AJ64YX4mZtrrgg4BrGvIxPziWkajs0s="},
};

// Key ids no build trusts, even when a keys file lists them: how a leaked key is withdrawn.
constexpr const char* kRevokedKeyIds[] = {
    nullptr,
};

// A signature file is a few hundred bytes. Anything far larger is not one, and is not handed to the parser.
constexpr uintmax_t kMaxSignatureBytes = 1u << 16;

// require: a file reaches the parser and its driver only when a trusted key signed it (ADR-148). warn was the
// default while the zoo was being signed; a host that loads unsigned files on purpose says so.
constexpr Policy kDefaultPolicy = Policy::Require;

bool base64_decode(const std::string& in, std::string& out) {
    auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    if (in.size() % 4 != 0) return false;
    out.clear();
    out.reserve(in.size() / 4 * 3);
    for (size_t i = 0; i < in.size(); i += 4) {
        int v[4];
        int pad = 0;
        for (int j = 0; j < 4; ++j) {
            const char c = in[i + j];
            if (c == '=' && i + 4 == in.size() && j >= 2) {
                v[j] = 0;
                ++pad;
                continue;
            }
            if (pad > 0) return false;  // data after padding
            v[j] = value(c);
            if (v[j] < 0) return false;
        }
        const uint32_t n = (uint32_t(v[0]) << 18) | (uint32_t(v[1]) << 12) | (uint32_t(v[2]) << 6) | uint32_t(v[3]);
        out.push_back(static_cast<char>(n >> 16));
        if (pad < 2) out.push_back(static_cast<char>((n >> 8) & 0xff));
        if (pad < 1) out.push_back(static_cast<char>(n & 0xff));
    }
    return true;
}

bool revoked(const std::string& id) {
    for (const char* r : kRevokedKeyIds) {
        if (r != nullptr && id == r) return true;
    }
    return false;
}

// Adds `k` unless it is revoked. A key already there keeps one entry, whose scopes are both lines': none, if
// either line had none, since a key trusted everywhere is not made narrower by a second, scoped line.
void add_key(std::vector<TrustedKey>& keys, TrustedKey k) {
    if (revoked(k.id)) return;
    for (TrustedKey& existing : keys) {
        if (existing.id != k.id) continue;
        if (existing.scopes.empty() || k.scopes.empty()) {
            existing.scopes.clear();
        } else {
            for (const std::string& scope : k.scopes) {
                if (std::find(existing.scopes.begin(), existing.scopes.end(), scope) == existing.scopes.end()) {
                    existing.scopes.push_back(scope);
                }
            }
        }
        return;
    }
    keys.push_back(std::move(k));
}

void read_keys_file(std::vector<TrustedKey>& keys, const fs::path& path, bool must_exist) {
    std::ifstream in(path);
    if (!in) {
        if (must_exist) throw LoadError("LOOM_TRUSTED_KEYS names '" + path_utf8(path) + "', which cannot be read");
        return;
    }
    std::string line;
    int number = 0;
    while (std::getline(in, line)) {
        ++number;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        add_key(keys, parse_key_line(line, path_utf8(path) + ":" + std::to_string(number)));
    }
}

fs::path user_keys_path() {
#if defined(__EMSCRIPTEN__)
    return {};
#elif defined(_WIN32)
    const wchar_t* appdata = _wgetenv(L"APPDATA");  // wide: the narrow one loses what the code page lacks
    return appdata && *appdata ? fs::path(appdata) / "loom" / "trusted_keys" : fs::path{};
#else
    const char* xdg = std::getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) return fs::path(xdg) / "loom" / "trusted_keys";
    const char* home = std::getenv("HOME");
    return home && *home ? fs::path(home) / ".config" / "loom" / "trusted_keys" : fs::path{};
#endif
}

std::string pae(const std::string& type, const std::string& body) {
    return "DSSEv1 " + std::to_string(type.size()) + " " + type + " " + std::to_string(body.size()) + " " + body;
}

// A string member, or "" -- `json::value` throws when the member is there with another type.
std::string str_field(const json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_string() ? obj[key].get<std::string>() : std::string{};
}

bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

std::atomic<uint64_t> g_files_hashed{0};

Verification invalid(std::string detail, std::string id = {}) {
    Verification v;
    v.status = Verification::Status::Invalid;
    v.detail = std::move(detail);
    v.key_id = std::move(id);
    return v;
}

Verification verify_uncached(const std::string& path, const std::vector<TrustedKey>& keys) {
    const fs::path sig_path = utf8_path(path + ".sig");
    std::error_code ec;
    if (!fs::exists(sig_path, ec)) {
        Verification v;
        v.status = Verification::Status::Unsigned;
        v.detail = "no signature (" + path_utf8(sig_path) + ")";
        return v;
    }
    const uintmax_t sig_size = fs::file_size(sig_path, ec);
    if (ec || sig_size > kMaxSignatureBytes) return invalid(path_utf8(sig_path) + " is not a signature file");
    std::ifstream in(sig_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    const json envelope = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!envelope.is_object() || !envelope.contains("payloadType") || !envelope["payloadType"].is_string() ||
        !envelope.contains("payload") || !envelope["payload"].is_string() || !envelope.contains("signatures") ||
        !envelope["signatures"].is_array()) {
        return invalid(path_utf8(sig_path) + " is not a DSSE envelope");
    }
    const std::string type = envelope["payloadType"].get<std::string>();
    if (type != kPayloadType) return invalid("payloadType is '" + type + "', not '" + kPayloadType + "'");
    std::string payload;
    if (!base64_decode(envelope["payload"].get<std::string>(), payload)) return invalid("payload is not base64");
    const std::string signed_bytes = pae(type, payload);

    // The first signature by a trusted key decides: valid, or the file is refused. Signatures by keys not
    // trusted here are skipped, which is what lets one file carry its publisher's and the zoo's.
    const TrustedKey* signer = nullptr;
    std::string first_unknown;
    for (const json& s : envelope["signatures"]) {
        if (!s.is_object() || !s.contains("keyid") || !s["keyid"].is_string() || !s.contains("sig") || !s["sig"].is_string()) {
            return invalid("a signature entry is not {keyid, sig}");
        }
        const std::string id = s["keyid"].get<std::string>();
        const TrustedKey* key = nullptr;
        for (const TrustedKey& k : keys) {
            if (k.id == id) key = &k;
        }
        if (key == nullptr) {
            if (first_unknown.empty()) first_unknown = id;
            continue;
        }
        std::string sig;
        if (!base64_decode(s["sig"].get<std::string>(), sig) || sig.size() != 64) {
            return invalid("the signature by key " + id + " is not 64 base64 bytes", id);
        }
        if (crypto_ed25519_check(reinterpret_cast<const uint8_t*>(sig.data()), key->key,
                                 reinterpret_cast<const uint8_t*>(signed_bytes.data()), signed_bytes.size()) != 0) {
            return invalid("the signature by trusted key " + id + " does not verify", id);
        }
        signer = key;
        break;
    }
    if (signer == nullptr) {
        Verification v;
        v.status = Verification::Status::UnknownSigner;
        v.key_id = first_unknown;
        v.detail = first_unknown.empty() ? "the signature file holds no signatures"
                                         : "signed by key " + first_unknown + ", which is not a trusted key here";
        return v;
    }

    // Signed by a trusted key: now what it says is the publisher's, and the file must be what it names.
    const json statement = json::parse(payload, nullptr, false);
    if (!statement.is_object() || str_field(statement, "_type") != kStatementType ||
        str_field(statement, "predicateType") != kPredicateType || !statement.contains("subject") ||
        !statement["subject"].is_array() || statement["subject"].size() != 1 || !statement.contains("predicate") ||
        !statement["predicate"].is_object()) {
        return invalid("the signed statement is not a loom model signature", signer->id);
    }
    const json& subject = statement["subject"][0];
    const json* digest = subject.is_object() && subject.contains("digest") && subject["digest"].is_object() &&
                                 subject["digest"].contains("sha256") && subject["digest"]["sha256"].is_string()
                             ? &subject["digest"]["sha256"]
                             : nullptr;
    const json& size = statement["predicate"].contains("size") ? statement["predicate"]["size"] : json();
    if (digest == nullptr || !is_hex64(digest->get<std::string>()) || !size.is_number_unsigned()) {
        return invalid("the signed statement names no sha256 digest and size", signer->id);
    }
    uint64_t actual_size = 0;
    g_files_hashed.fetch_add(1);
    const Sha256::Digest d = Sha256::of_file(path, &actual_size);
    const std::string actual = to_hex(d.data(), d.size());
    if (actual_size != size.get<uint64_t>() || actual != digest->get<std::string>()) {
        Verification v = invalid("the file is not the one signed: sha256 " + actual + " (" + std::to_string(actual_size) +
                                     " bytes), signed " + digest->get<std::string>() + " (" +
                                     std::to_string(size.get<uint64_t>()) + " bytes)",
                                 signer->id);
        v.sha256 = actual;
        return v;
    }
    Verification v;
    v.status = Verification::Status::Verified;
    v.sha256 = actual;
    v.key_id = signer->id;
    v.signer = signer->name;
    return v;
}

// A file's identity for the cache: what changes when it is rewritten.
std::tuple<intmax_t, intmax_t> stamp(const fs::path& p) {
    std::error_code ec;
    const uintmax_t size = fs::file_size(p, ec);
    if (ec) return {-1, -1};
    const auto t = fs::last_write_time(p, ec);
    return {static_cast<intmax_t>(size), ec ? -1 : static_cast<intmax_t>(t.time_since_epoch().count())};
}

std::mutex g_cache_mutex;
std::map<std::tuple<std::string, std::tuple<intmax_t, intmax_t>, std::tuple<intmax_t, intmax_t>, std::string>,
         Verification>
    g_cache;
std::set<std::string> g_warned;

#ifdef LOOM_TRUST_PERSISTENT_CACHE
// What a file is on disk, for the verified-file cache: an entry stands for these exact bytes only while all five
// are unchanged. Rewriting the file in place changes its mtime and ctime; putting the mtime back (`touch -d`)
// still changes the ctime; replacing the file changes its inode.
struct FileIdentity {
    uint64_t dev = 0, ino = 0, size = 0;
    int64_t mtime_ns = 0, ctime_ns = 0;
    bool operator==(const FileIdentity& o) const {
        return dev == o.dev && ino == o.ino && size == o.size && mtime_ns == o.mtime_ns && ctime_ns == o.ctime_ns;
    }
};

bool identity_of(const std::string& path, FileIdentity& out) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
#ifdef __APPLE__
    const auto& m = st.st_mtimespec;
    const auto& c = st.st_ctimespec;
#else
    const auto& m = st.st_mtim;
    const auto& c = st.st_ctim;
#endif
    out.dev = static_cast<uint64_t>(st.st_dev);
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.size = static_cast<uint64_t>(st.st_size);
    out.mtime_ns = static_cast<int64_t>(m.tv_sec) * 1000000000 + m.tv_nsec;
    out.ctime_ns = static_cast<int64_t>(c.tv_sec) * 1000000000 + c.tv_nsec;
    return true;
}

// `LOOM_VERIFY_CACHE`: the cache file, or "off" for none. Default `$XDG_CACHE_HOME/loom/verified`, else
// `~/.cache/loom/verified`.
fs::path persistent_cache_path() {
    if (const char* env = std::getenv("LOOM_VERIFY_CACHE"); env != nullptr && *env != '\0') {
        return std::string(env) == "off" ? fs::path{} : fs::path(env);
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg != '\0') {
        return fs::path(xdg) / "loom" / "verified";
    }
    const char* home = std::getenv("HOME");
    return home != nullptr && *home != '\0' ? fs::path(home) / ".cache" / "loom" / "verified" : fs::path{};
}

struct CachedVerification {
    std::string sha256, key_id;
};

// One line per verified file: "v1 dev ino size mtime_ns ctime_ns sha256 key_id". A later line for the same file
// wins. A line that does not parse is skipped: the cache only ever saves a hash, so a damaged one costs time,
// never trust.
std::unordered_map<std::string, std::pair<FileIdentity, CachedVerification>> read_persistent(const fs::path& file) {
    std::unordered_map<std::string, std::pair<FileIdentity, CachedVerification>> out;
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string tag;
        FileIdentity id;
        CachedVerification v;
        if (!(words >> tag >> id.dev >> id.ino >> id.size >> id.mtime_ns >> id.ctime_ns >> v.sha256 >> v.key_id) ||
            tag != "v1" || !is_hex64(v.sha256) || v.key_id.size() != 16) {
            continue;
        }
        out[std::to_string(id.dev) + ":" + std::to_string(id.ino)] = {id, v};
    }
    return out;
}

constexpr uintmax_t kCompactAbove = 256u << 10;

void write_persistent(const fs::path& file, const FileIdentity& id, const Verification& v) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    const std::string line = "v1 " + std::to_string(id.dev) + " " + std::to_string(id.ino) + " " +
                             std::to_string(id.size) + " " + std::to_string(id.mtime_ns) + " " +
                             std::to_string(id.ctime_ns) + " " + v.sha256 + " " + v.key_id + "\n";
    // One write of a short line to an O_APPEND file: processes appending at once do not interleave.
    const int fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) return;  // an unwritable cache only costs time
    const ssize_t n = ::write(fd, line.data(), line.size());
    ::close(fd);
    (void)n;
    // Old lines for files that changed accumulate; past a size, keep the newest line per file.
    if (fs::file_size(file, ec) > kCompactAbove && !ec) {
        const auto entries = read_persistent(file);
        const fs::path tmp = file.string() + ".tmp" + std::to_string(::getpid());
        {
            std::ofstream outf(tmp);
            for (const auto& [key, e] : entries) {
                outf << "v1 " << e.first.dev << " " << e.first.ino << " " << e.first.size << " " << e.first.mtime_ns
                     << " " << e.first.ctime_ns << " " << e.second.sha256 << " " << e.second.key_id << "\n";
            }
        }
        fs::rename(tmp, file, ec);
        if (ec) fs::remove(tmp, ec);
    }
}

// Whether a file's timestamps are old enough to stand for its content. The kernel stamps mtime and ctime from a
// coarse clock (a tick of a few ms on Linux; FAT's mtime has 2 s), so a write in the same tick as the last one
// leaves both unchanged. Seen in test_model_trust: a copy, its check and a one-byte rewrite within one tick kept
// the same ctime. git's index has the same "racy" case and the same answer: an entry is trusted only for a file
// last changed well before it was recorded, so that any later write lands in a later tick.
constexpr int64_t kSettledNs = 2'000'000'000;

bool settled(const FileIdentity& id) {
    struct timespec now;
    if (::clock_gettime(CLOCK_REALTIME, &now) != 0) return false;
    const int64_t now_ns = static_cast<int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
    return id.mtime_ns <= now_ns - kSettledNs && id.ctime_ns <= now_ns - kSettledNs;
}

// A cached verification of `path`, if this exact file was verified before and its signer is still trusted.
bool persistent_lookup(const std::string& path, const std::vector<TrustedKey>& keys, Verification& out) {
    const fs::path file = persistent_cache_path();
    FileIdentity now;
    if (file.empty() || !identity_of(path, now)) return false;
    const auto entries = read_persistent(file);
    const auto it = entries.find(std::to_string(now.dev) + ":" + std::to_string(now.ino));
    if (it == entries.end() || !(it->second.first == now)) return false;
    for (const TrustedKey& k : keys) {
        if (k.id == it->second.second.key_id) {
            out = Verification{};
            out.status = Verification::Status::Verified;
            out.sha256 = it->second.second.sha256;
            out.key_id = k.id;
            out.signer = k.name;
            return true;
        }
    }
    return false;  // verified by a key no longer trusted here: check again, and fail
}
#endif

} // namespace

std::string key_id(const uint8_t key[32]) {
    const Sha256::Digest d = Sha256::of(key, 32);
    return to_hex(d.data(), 8);
}

namespace {
const char* policy_word(Policy p) {
    return p == Policy::Off ? "off" : p == Policy::Warn ? "warn" : "require";
}

// Where the policy a refusal or a warning names came from, so its advice points at the right switch.
std::string policy_source(Policy p, bool from_host) {
    return from_host ? std::string("the loader's policy (") + policy_word(p) + ")"
                     : std::string("LOOM_VERIFY=") + policy_word(p);
}
} // namespace

Policy parse_policy(const std::string& value, const std::string& where) {
    if (value == "off") return Policy::Off;
    if (value == "warn") return Policy::Warn;
    if (value == "require") return Policy::Require;
    throw LoadError(where + "=" + value + ": it is off, warn or require (ADR-148)");
}

Policy policy() {
    const char* env = std::getenv("LOOM_VERIFY");
    if (env == nullptr || *env == '\0') return kDefaultPolicy;
    return parse_policy(env, "LOOM_VERIFY");
}

std::vector<TrustedKey> trusted_keys() {
    std::vector<TrustedKey> keys;
    for (const BuiltInKey& k : kBuiltInKeys) {
        if (k.base64 != nullptr) add_key(keys, parse_key_line(std::string("ed25519 ") + k.base64 + " " + k.name, "built in"));
    }
    if (const char* env = std::getenv("LOOM_TRUSTED_KEYS"); env != nullptr && *env != '\0') {
#ifdef _WIN32
        const char sep = ';';
#else
        const char sep = ':';
#endif
        std::string list = env;
        size_t start = 0;
        while (start <= list.size()) {
            const size_t end = std::min(list.find(sep, start), list.size());
            if (end > start) read_keys_file(keys, list.substr(start, end - start), /*must_exist=*/true);
            start = end + 1;
        }
    }
    if (const fs::path user = user_keys_path(); !user.empty()) read_keys_file(keys, user, /*must_exist=*/false);
    return keys;
}

TrustedKey parse_key_line(const std::string& line, const std::string& where) {
    std::istringstream words(line);
    std::string kind, b64, word;
    if (!(words >> kind) || kind != "ed25519" || !(words >> b64)) {
        throw LoadError("trusted keys (" + where + "): expected 'ed25519 <base64 key> [name] [scope=<origin pattern>]'");
    }
    std::string raw;
    if (!base64_decode(b64, raw) || raw.size() != 32) {
        throw LoadError("trusted keys (" + where + "): '" + b64 + "' is not a base64 Ed25519 public key (32 bytes)");
    }
    TrustedKey k;
    std::memcpy(k.key, raw.data(), 32);
    k.id = key_id(k.key);
    k.source = where;
    while (words >> word) {
        if (word.rfind("scope=", 0) == 0) {
            if (word.size() == 6) throw LoadError("trusted keys (" + where + "): 'scope=' names no origin pattern");
            k.scopes.push_back(word.substr(6));
        } else {
            k.name += (k.name.empty() ? "" : " ") + word;
        }
    }
    return k;
}

std::string user_keys_file() { return path_utf8(user_keys_path()); }

bool scope_matches(const std::string& pattern, const std::string& origin) {
    // Glob with `*` only, the classic two-pointer walk: on a mismatch, let the last `*` swallow one more character.
    size_t p = 0, o = 0, star = std::string::npos, mark = 0;
    while (o < origin.size()) {
        if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = o;
        } else if (p < pattern.size() && pattern[p] == origin[o]) {
            ++p;
            ++o;
        } else if (star != std::string::npos) {
            p = star + 1;
            o = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

std::string origin_of(const std::string& path, const Options& options) {
    if (!options.origin.empty()) return options.origin;
    std::error_code ec;
    const fs::path absolute = fs::absolute(utf8_path(path), ec);
    return ec ? path : absolute.lexically_normal().generic_u8string();
}

std::vector<TrustedKey> keys_for(const std::string& path, const Options& options) {
    const std::string origin = origin_of(path, options);
    std::vector<TrustedKey> keys;
    for (TrustedKey& k : trusted_keys()) {
        const bool applies = k.scopes.empty() || std::any_of(k.scopes.begin(), k.scopes.end(), [&](const std::string& s) {
                                 return scope_matches(s, origin);
                             });
        if (applies) add_key(keys, std::move(k));
    }
    for (size_t i = 0; i < options.keys.size(); ++i) {
        // Not filtered by its scope: the host gave it for this load, so a scope its line carries is about others.
        add_key(keys, parse_key_line(options.keys[i], "the loader's key " + std::to_string(i + 1)));
    }
    return keys;
}

Verification verify_file(const std::string& path, const Options& options) {
    const std::vector<TrustedKey> keys = keys_for(path, options);
    std::string key_set;
    for (const TrustedKey& k : keys) key_set += k.id + ",";
    const auto cache_key = std::make_tuple(path, stamp(utf8_path(path)), stamp(utf8_path(path + ".sig")), key_set);
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (auto it = g_cache.find(cache_key); it != g_cache.end()) return it->second;
    }
    Verification v;
#ifdef LOOM_TRUST_PERSISTENT_CACHE
    // A file this machine verified before, unchanged since, by a key still trusted: no hash (ADR-148). Only
    // Verified results are kept; anything else is checked again, which costs at most what it cost before.
    FileIdentity before;
    const bool known = identity_of(path, before);
    if (persistent_lookup(path, keys, v)) {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        g_cache[cache_key] = v;
        return v;
    }
    v = verify_uncached(path, keys);
    FileIdentity after;
    // Kept only when the file did not change while it was hashed, and last changed long enough ago that a later
    // write must change its timestamps.
    if (v.status == Verification::Status::Verified && known && identity_of(path, after) && after == before &&
        settled(before)) {
        if (const fs::path file = persistent_cache_path(); !file.empty()) write_persistent(file, before, v);
    }
#else
    v = verify_uncached(path, keys);
#endif
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    g_cache[cache_key] = v;
    return v;
}

uint64_t files_hashed() { return g_files_hashed.load(); }

void forget_process_cache() {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    g_cache.clear();
}

void check_file(const std::string& path, const char* what, const Options& options) {
    // Not value_or(policy()): that reads LOOM_VERIFY even when the host chose, and throws on a misspelt one.
    const std::optional<Policy>& verify = options.verify;
    const Policy p = verify ? *verify : policy();
    if (p == Policy::Off) return;
    const Verification v = verify_file(path, options);
    using S = Verification::Status;
    switch (v.status) {
        case S::Verified:
            return;
        case S::Invalid:
            throw LoadError(std::string(what) + ": '" + path + "' fails its signature check, so it is refused: " +
                            v.detail + " (ADR-148).");
        case S::Unsigned:
        case S::UnknownSigner: {
            std::string why = v.status == S::Unsigned ? "has no signature (" + path + ".sig)"
                                                      : "is signed by key " + v.key_id + ", which is not a trusted key here";
            // A key the user does trust, but for other origins: say so, or the fix looks like trusting it again.
            if (v.status == S::UnknownSigner) {
                for (const TrustedKey& k : trusted_keys()) {
                    if (k.id != v.key_id || k.scopes.empty()) continue;
                    std::string scopes;
                    for (const std::string& sc : k.scopes) scopes += (scopes.empty() ? "" : ", ") + sc;
                    why = "is signed by key " + v.key_id + " (" + k.name + "), which is trusted only for " + scopes +
                          " (" + k.source + "), and this file's origin is " + origin_of(path, options);
                }
            }
            if (p == Policy::Require) {
                throw LoadError(std::string(what) + ": '" + path + "' " + why + ", and " + policy_source(p, verify.has_value()) +
                                " loads only files signed by a trusted key (ADR-148). Trust its publisher's key (loom-py: "
                                "loom.trust_key, or trusted_keys= for one load; else ~/.config/loom/trusted_keys or "
                                "LOOM_TRUSTED_KEYS), sign your own export with scripts/loom_sign.py, or load a file "
                                "you trust with LOOM_VERIFY=warn or with its loader's own setting (loom-py: "
                                "verify=False).");
            }
            std::lock_guard<std::mutex> lock(g_cache_mutex);
            if (g_warned.insert(path).second) {
                std::fprintf(stderr, "loom: %s %s; loading it unverified (%s, ADR-148)\n", path.c_str(), why.c_str(),
                             policy_source(p, verify.has_value()).c_str());
            }
            return;
        }
    }
}

} // namespace loom::trust
