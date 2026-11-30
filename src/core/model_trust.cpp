#include "loom/core/model_trust.h"

#include "loom/core/sha256.h"
#include "loom/loom_errors.h"

#include <nlohmann/json.hpp>

extern "C" {
#include "monocypher-ed25519.h"
}

#include <algorithm>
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

namespace loom::trust {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

// The keys every build trusts. Empty until the loom-ai-org signing key exists: its public half goes here,
// and the private half stays with whoever publishes the zoo (ADR-148).
struct BuiltInKey {
    const char* name;
    const char* base64;
};
constexpr BuiltInKey kBuiltInKeys[] = {
    {nullptr, nullptr},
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

void add_key(std::vector<TrustedKey>& keys, const std::string& b64, const std::string& name, const std::string& where) {
    std::string raw;
    if (!base64_decode(b64, raw) || raw.size() != 32) {
        throw LoadError("trusted keys (" + where + "): '" + b64 + "' is not a base64 Ed25519 public key (32 bytes)");
    }
    TrustedKey k;
    std::memcpy(k.key, raw.data(), 32);
    k.id = key_id(k.key);
    k.name = name;
    if (revoked(k.id)) return;
    for (const TrustedKey& existing : keys) {
        if (existing.id == k.id) return;
    }
    keys.push_back(std::move(k));
}

void read_keys_file(std::vector<TrustedKey>& keys, const fs::path& path, bool must_exist) {
    std::ifstream in(path);
    if (!in) {
        if (must_exist) throw LoadError("LOOM_TRUSTED_KEYS names '" + path.string() + "', which cannot be read");
        return;
    }
    std::string line;
    int number = 0;
    while (std::getline(in, line)) {
        ++number;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream words(line);
        std::string kind, b64;
        if (!(words >> kind)) continue;
        const std::string where = path.string() + ":" + std::to_string(number);
        if (kind != "ed25519" || !(words >> b64)) {
            throw LoadError("trusted keys (" + where + "): expected 'ed25519 <base64 key> [name]'");
        }
        std::string name;
        std::getline(words >> std::ws, name);
        add_key(keys, b64, name, where);
    }
}

fs::path user_keys_file() {
#if defined(__EMSCRIPTEN__)
    return {};
#elif defined(_WIN32)
    const char* appdata = std::getenv("APPDATA");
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

Verification invalid(std::string detail, std::string id = {}) {
    Verification v;
    v.status = Verification::Status::Invalid;
    v.detail = std::move(detail);
    v.key_id = std::move(id);
    return v;
}

Verification verify_uncached(const std::string& path, const std::vector<TrustedKey>& keys) {
    const fs::path sig_path = path + ".sig";
    std::error_code ec;
    if (!fs::exists(sig_path, ec)) {
        Verification v;
        v.status = Verification::Status::Unsigned;
        v.detail = "no signature (" + sig_path.string() + ")";
        return v;
    }
    const uintmax_t sig_size = fs::file_size(sig_path, ec);
    if (ec || sig_size > kMaxSignatureBytes) return invalid(sig_path.string() + " is not a signature file");
    std::ifstream in(sig_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    const json envelope = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!envelope.is_object() || !envelope.contains("payloadType") || !envelope["payloadType"].is_string() ||
        !envelope.contains("payload") || !envelope["payload"].is_string() || !envelope.contains("signatures") ||
        !envelope["signatures"].is_array()) {
        return invalid(sig_path.string() + " is not a DSSE envelope");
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

} // namespace

std::string key_id(const uint8_t key[32]) {
    const Sha256::Digest d = Sha256::of(key, 32);
    return to_hex(d.data(), 8);
}

Policy policy() {
    const char* env = std::getenv("LOOM_VERIFY");
    if (env == nullptr || *env == '\0') return kDefaultPolicy;
    const std::string v = env;
    if (v == "off") return Policy::Off;
    if (v == "warn") return Policy::Warn;
    if (v == "require") return Policy::Require;
    throw LoadError("LOOM_VERIFY=" + v + ": it is off, warn or require (ADR-148)");
}

std::vector<TrustedKey> trusted_keys() {
    std::vector<TrustedKey> keys;
    for (const BuiltInKey& k : kBuiltInKeys) {
        if (k.base64 != nullptr) add_key(keys, k.base64, k.name, "built in");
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
    if (const fs::path user = user_keys_file(); !user.empty()) read_keys_file(keys, user, /*must_exist=*/false);
    return keys;
}

Verification verify_file(const std::string& path) {
    const std::vector<TrustedKey> keys = trusted_keys();
    std::string key_set;
    for (const TrustedKey& k : keys) key_set += k.id + ",";
    const auto cache_key = std::make_tuple(path, stamp(path), stamp(path + ".sig"), key_set);
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (auto it = g_cache.find(cache_key); it != g_cache.end()) return it->second;
    }
    Verification v = verify_uncached(path, keys);
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    g_cache[cache_key] = v;
    return v;
}

void check_file(const std::string& path, const char* what) {
    const Policy p = policy();
    if (p == Policy::Off) return;
    const Verification v = verify_file(path);
    using S = Verification::Status;
    switch (v.status) {
        case S::Verified:
            return;
        case S::Invalid:
            throw LoadError(std::string(what) + ": '" + path + "' fails its signature check, so it is refused: " +
                            v.detail + " (ADR-148).");
        case S::Unsigned:
        case S::UnknownSigner: {
            const std::string why =
                v.status == S::Unsigned ? "has no signature (" + path + ".sig)"
                                        : "is signed by key " + v.key_id + ", which is not a trusted key here";
            if (p == Policy::Require) {
                throw LoadError(std::string(what) + ": '" + path + "' " + why +
                                ", and LOOM_VERIFY=require loads only files signed by a trusted key (ADR-148). "
                                "Trust its publisher's key (LOOM_TRUSTED_KEYS, or ~/.config/loom/trusted_keys), sign "
                                "your own export with scripts/loom_sign.py, or set LOOM_VERIFY=warn for a file you trust.");
            }
            std::lock_guard<std::mutex> lock(g_cache_mutex);
            if (g_warned.insert(path).second) {
                std::fprintf(stderr, "loom: %s %s; loading it unverified (LOOM_VERIFY=warn, ADR-148)\n", path.c_str(),
                             why.c_str());
            }
            return;
        }
    }
}

} // namespace loom::trust
