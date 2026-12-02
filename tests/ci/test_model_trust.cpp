// A model file is checked against its detached signature before it is parsed (ADR-148).
//
// Three layers, each against an oracle that is not this code:
//   * SHA-256 against FIPS 180-4's vectors, and the x86 SHA-extension path against the portable one at every
//     length from 0 to 1,100 bytes, whole and in uneven pieces;
//   * Ed25519 against RFC 8032's test vectors 1 and 2 (Monocypher's `crypto_ed25519_check`);
//   * the policy against tests/fixtures/make_signed_gguf.py's files, signed by a second implementation
//     (scripts/loom_sign.py, Python's `cryptography`), whose verdicts that script already checked in Python.

#include "test_util.h"

#include "loom/loom.h"
#include "loom/core/model_trust.h"
#include "loom/core/sha256.h"

#include "cpu_backend.h"

extern "C" {
#include "monocypher-ed25519.h"
}

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

std::string hex(const loom::Sha256::Digest& d) { return loom::to_hex(d.data(), d.size()); }

std::vector<uint8_t> from_hex(const std::string& h) {
    std::vector<uint8_t> out(h.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(std::stoi(h.substr(2 * i, 2), nullptr, 16));
    return out;
}

void sha256_vectors() {
    struct {
        std::string message;
        const char* digest;
    } vectors[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
    };
    for (bool accelerated : {true, false}) {
        loom::Sha256::use_accelerated(accelerated);
        for (const auto& v : vectors) LOOM_CHECK(hex(loom::Sha256::of(v.message.data(), v.message.size())) == v.digest);
    }
    loom::Sha256::use_accelerated(true);
    std::fprintf(stderr, "sha256: x86 SHA extensions %s on this CPU\n", loom::Sha256::accelerated() ? "used" : "absent");

    // The two compressions agree at every length across many block boundaries, hashed whole and in pieces.
    std::vector<uint8_t> data(1100);
    uint32_t x = 12345;
    for (uint8_t& b : data) b = static_cast<uint8_t>((x = x * 1103515245u + 12345u) >> 16);
    int mismatches = 0;
    for (size_t n = 0; n <= data.size(); ++n) {
        loom::Sha256::use_accelerated(false);
        const auto portable = loom::Sha256::of(data.data(), n);
        loom::Sha256::use_accelerated(true);
        loom::Sha256 pieces;
        for (size_t at = 0, step = 1; at < n; at += step, step = step % 97 + 13) {
            pieces.update(data.data() + at, std::min(step, n - at));
        }
        if (pieces.finish() != portable || loom::Sha256::of(data.data(), n) != portable) ++mismatches;
    }
    LOOM_CHECK(mismatches == 0);
}

void ed25519_vectors() {
    struct {
        const char* public_key;
        const char* message;
        const char* signature;
    } vectors[] = {
        {"d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
         "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe"
         "24655141438e7a100b"},
        {"3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
         "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302a"
         "eeb00d291612bb0c00"},
    };
    for (const auto& v : vectors) {
        const auto pk = from_hex(v.public_key), msg = from_hex(v.message);
        auto sig = from_hex(v.signature);
        LOOM_CHECK(crypto_ed25519_check(sig.data(), pk.data(), msg.data(), msg.size()) == 0);
        sig[5] ^= 1;
        LOOM_CHECK(crypto_ed25519_check(sig.data(), pk.data(), msg.data(), msg.size()) != 0);
    }
}

using Status = loom::trust::Verification::Status;

bool loads_with(const std::string& path, const loom::trust::Options& options) {
    try {
        loom::GgufModel::load_metadata(path, options);
        return true;
    } catch (const loom::LoadError& e) {
        std::fprintf(stderr, "  refused: %s\n", e.what());
        return false;
    }
}

bool loads(const std::string& path) { return loads_with(path, {}); }

}  // namespace

int main() {
    sha256_vectors();
    ed25519_vectors();

    const std::string dir = std::string(LOOM_TEST_FIXTURE_DIR) + "/signed/";
    // Only the fixture's key, whatever this machine's user trusts.
    set_env("XDG_CONFIG_HOME", dir + "no-such-config");
    set_env("APPDATA", dir + "no-such-config");
    set_env("LOOM_TRUSTED_KEYS", dir + "trusted_keys");
    // The verified-file cache goes here, not into this machine's ~/.cache.
    const std::string cache = dir + "verified_cache";
    std::filesystem::remove(cache);
    set_env("LOOM_VERIFY_CACHE", cache);

    // The built-in loom-ai-org key comes first, whatever else is trusted. Its id is the SHA-256 of the decoded key,
    // so this also says the string in kBuiltInKeys decodes to the key that signs the zoo.
    const auto keys = loom::trust::trusted_keys();
    LOOM_CHECK(keys.size() == 2);
    LOOM_CHECK(keys[0].name == "loom-ai-org" && keys[0].id == "0a745d8850e611a4");
    LOOM_CHECK(keys[1].name == "test-key-A");

    // The verdicts, as Python's implementation reached them for the same files.
    const struct {
        const char* file;
        Status status;
    } verdicts[] = {
        {"signed.gguf", Status::Verified},          {"unsigned.gguf", Status::Unsigned},
        {"tampered.gguf", Status::Invalid},         {"other_signer.gguf", Status::UnknownSigner},
        {"wrong_digest.gguf", Status::Invalid},     {"wrong_size.gguf", Status::Invalid},
        {"bad_signature.gguf", Status::Invalid},    {"not_json.gguf", Status::Invalid},
        {"two_signers.gguf", Status::Verified},
    };
    for (const auto& v : verdicts) {
        const auto got = loom::trust::verify_file(dir + v.file);
        if (got.status != v.status) {
            std::fprintf(stderr, "%s: status %d, want %d (%s)\n", v.file, int(got.status), int(v.status), got.detail.c_str());
        }
        LOOM_CHECK(got.status == v.status);
    }
    const auto signed_v = loom::trust::verify_file(dir + "signed.gguf");
    LOOM_CHECK(signed_v.signer == "test-key-A" && signed_v.key_id == keys[1].id && signed_v.sha256.size() == 64);

    // warn: a file that is not the one signed is refused; unsigned and unknown signers load.
    set_env("LOOM_VERIFY", "warn");
    LOOM_CHECK(loads(dir + "signed.gguf"));
    LOOM_CHECK(loads(dir + "unsigned.gguf"));
    LOOM_CHECK(loads(dir + "other_signer.gguf"));
    for (const char* f : {"tampered.gguf", "wrong_digest.gguf", "bad_signature.gguf", "not_json.gguf"}) {
        LOOM_CHECK(!loads(dir + f));
    }

    // require: only a trusted signer's file, and the whole load path takes it.
    set_env("LOOM_VERIFY", "require");
    LOOM_CHECK(loads(dir + "signed.gguf"));
    LOOM_CHECK(loads(dir + "two_signers.gguf"));
    LOOM_CHECK(!loads(dir + "unsigned.gguf"));
    LOOM_CHECK(!loads(dir + "other_signer.gguf"));
    LOOM_CHECK(!loads(dir + "tampered.gguf"));
    {
        ggml_backend_ptr backend(loom_test::test_backend());
        LOOM_CHECK(loom::GgufModel::load(dir + "signed.gguf", backend.get()) != nullptr);
        LOOM_CHECK_THROWS(loom::GgufModel::load(dir + "unsigned.gguf", backend.get()), loom::LoadError);
    }

    // Unset or empty is require, the default.
    set_env("LOOM_VERIFY", "");
    LOOM_CHECK(loom::trust::policy() == loom::trust::Policy::Require);
    LOOM_CHECK(!loads(dir + "unsigned.gguf"));

    // off: nothing is checked, not even a broken signature.
    set_env("LOOM_VERIFY", "off");
    LOOM_CHECK(loads(dir + "tampered.gguf"));

    // A host's policy for one load (loom-py's verify=) takes LOOM_VERIFY's place for that load, and only that one.
    {
        using loom::trust::Policy;
        set_env("LOOM_VERIFY", "require");
        LOOM_CHECK(loads_with(dir + "tampered.gguf", {Policy::Off}));
        LOOM_CHECK(loads_with(dir + "unsigned.gguf", {Policy::Off}));
        LOOM_CHECK(loads_with(dir + "unsigned.gguf", {Policy::Warn}));
        LOOM_CHECK(!loads_with(dir + "tampered.gguf", {Policy::Warn}));
        LOOM_CHECK(!loads(dir + "unsigned.gguf"));  // the next load without one is LOOM_VERIFY's again
        {
            ggml_backend_ptr backend(loom_test::test_backend());
            LOOM_CHECK(loom::GgufModel::load(dir + "unsigned.gguf", backend.get(), {Policy::Off}) != nullptr);
            LOOM_CHECK_THROWS(loom::GgufModel::load(dir + "unsigned.gguf", backend.get()), loom::LoadError);
        }

        set_env("LOOM_VERIFY", "off");
        LOOM_CHECK(loads_with(dir + "signed.gguf", {Policy::Require}));
        LOOM_CHECK(!loads_with(dir + "other_signer.gguf", {Policy::Require}));
        // The refusal names the switch that refused it, so its advice points at the right one.
        std::string message;
        try {
            loom::GgufModel::load_metadata(dir + "unsigned.gguf", {Policy::Require});
        } catch (const loom::LoadError& e) {
            message = e.what();
        }
        LOOM_CHECK(message.find("the loader's policy (require)") != std::string::npos);
        LOOM_CHECK(message.find("LOOM_VERIFY=require") == std::string::npos);
        LOOM_CHECK(loads(dir + "tampered.gguf"));  // still LOOM_VERIFY=off without one

        // A host that chose does not depend on LOOM_VERIFY at all, even a misspelt one.
        set_env("LOOM_VERIFY", "requier");
        LOOM_CHECK(loads_with(dir + "signed.gguf", {Policy::Require}));
        LOOM_CHECK(!loads_with(dir + "unsigned.gguf", {Policy::Require}));

        LOOM_CHECK(loom::trust::parse_policy("warn", "verify") == Policy::Warn);
        LOOM_CHECK_THROWS(loom::trust::parse_policy("Off", "verify"), loom::LoadError);
    }

    // A misspelt policy, or a keys file that is not there, is an error rather than a weaker check.
    set_env("LOOM_VERIFY", "requier");
    LOOM_CHECK(!loads(dir + "signed.gguf"));
    set_env("LOOM_VERIFY", "require");
    set_env("LOOM_TRUSTED_KEYS", dir + "missing_keys");
    LOOM_CHECK_THROWS(loom::trust::trusted_keys(), loom::LoadError);
    LOOM_CHECK(!loads(dir + "signed.gguf"));

    // With only the built-in key trusted, a file signed by another key is just a file by an unknown signer.
    set_env("LOOM_TRUSTED_KEYS", "");
    LOOM_CHECK(loom::trust::verify_file(dir + "signed.gguf").status == Status::UnknownSigner);

    // Scoped keys: a publisher's key vouches for its own origins only (a Hub namespace, a directory), and a
    // host can add keys for one load.
    {
        namespace fs = std::filesystem;
        using loom::trust::Options;
        using loom::trust::scope_matches;
        std::string line;  // "ed25519 <key> test-key-A"
        {
            std::ifstream in(dir + "trusted_keys");
            while (std::getline(in, line) && line.rfind("ed25519", 0) != 0) {}
        }
        LOOM_CHECK(line.rfind("ed25519 ", 0) == 0);
        const std::string scoped = dir + "scoped_keys";
        {
            std::ofstream out(scoped);
            out << line << " scope=hf://acme/* scope=" << dir << "acme/*\n";
        }
        set_env("LOOM_TRUSTED_KEYS", scoped);
        set_env("LOOM_VERIFY", "require");
        bool listed = false;
        for (const auto& k : loom::trust::trusted_keys()) {
            if (k.name != "test-key-A") continue;
            listed = k.scopes.size() == 2 && k.scopes[0] == "hf://acme/*" && k.source == scoped + ":1";
        }
        LOOM_CHECK(listed);

        LOOM_CHECK(loads_with(dir + "signed.gguf", Options{std::nullopt, {}, "hf://acme/models/m.gguf"}));
        LOOM_CHECK(!loads_with(dir + "signed.gguf", Options{std::nullopt, {}, "hf://acme-evil/m.gguf"}));
        LOOM_CHECK(!loads(dir + "signed.gguf"));  // its own path is not acme's
        fs::create_directories(dir + "acme");
        for (const char* f : {"signed.gguf", "signed.gguf.sig"}) {
            fs::copy_file(dir + f, dir + "acme/" + f, fs::copy_options::overwrite_existing);
        }
        LOOM_CHECK(loads(dir + "acme/signed.gguf"));  // a directory scope, matched against the absolute path
        // The refusal says the key is trusted, but elsewhere, so the fix is not "trust it again".
        std::string message;
        try {
            loom::GgufModel::load_metadata(dir + "signed.gguf", Options{std::nullopt, {}, "hf://other/m.gguf"});
        } catch (const loom::LoadError& e) {
            message = e.what();
        }
        LOOM_CHECK(message.find("trusted only for hf://acme/*") != std::string::npos);
        LOOM_CHECK(message.find("origin is hf://other/m.gguf") != std::string::npos);

        // The same key on an unscoped line too: trusted everywhere.
        {
            std::ofstream out(scoped, std::ios::app);
            out << line << "\n";
        }
        LOOM_CHECK(loads(dir + "signed.gguf"));

        // A host's keys, for one load only; the scope its line carries is about other loads.
        set_env("LOOM_TRUSTED_KEYS", "");
        LOOM_CHECK(!loads(dir + "signed.gguf"));
        LOOM_CHECK(loads_with(dir + "signed.gguf", Options{std::nullopt, {line}, ""}));
        LOOM_CHECK(loads_with(dir + "signed.gguf", Options{std::nullopt, {line + " scope=hf://elsewhere/*"}, ""}));
        LOOM_CHECK(!loads(dir + "signed.gguf"));
        LOOM_CHECK(!loads_with(dir + "unsigned.gguf", Options{std::nullopt, {line}, ""}));
        LOOM_CHECK_THROWS(loom::trust::keys_for(dir + "signed.gguf", Options{std::nullopt, {"ed25519 notakey"}, ""}),
                          loom::LoadError);
        LOOM_CHECK_THROWS(loom::trust::parse_key_line(line + " scope=", "test"), loom::LoadError);
        const auto parsed = loom::trust::parse_key_line(line + " scope=hf://a/* my key", "test");
        LOOM_CHECK(parsed.name == "test-key-A my key" && parsed.scopes.size() == 1 && parsed.source == "test");

        LOOM_CHECK(scope_matches("hf://acme/*", "hf://acme/a/b.gguf"));
        LOOM_CHECK(!scope_matches("hf://acme/*", "hf://acme"));
        LOOM_CHECK(!scope_matches("hf://acme/*", "hf://acmex/a.gguf"));
        LOOM_CHECK(!scope_matches("hf://acme/m.gguf", "hf://acme/m.gguf.x"));
        LOOM_CHECK(scope_matches("hf://acme/m.gguf", "hf://acme/m.gguf"));
        LOOM_CHECK(scope_matches("a*b*c", "aXXbYYbZc"));
        LOOM_CHECK(!scope_matches("a*b", "ab/c"));
        LOOM_CHECK(scope_matches("*", ""));
        LOOM_CHECK(loom::trust::origin_of("x.gguf", Options{std::nullopt, {}, "hf://o/r/x.gguf"}) == "hf://o/r/x.gguf");
        LOOM_CHECK(loom::trust::origin_of("x.gguf").front() == '/' || loom::trust::origin_of("x.gguf")[1] == ':');
    }

#if !defined(_WIN32)
    // The verified-file cache: a machine hashes a file once, and again only when the file changed.
    {
        namespace fs = std::filesystem;
        set_env("LOOM_TRUSTED_KEYS", dir + "trusted_keys");
        const std::string work = dir + "cache_work/";
        fs::remove_all(work);
        fs::create_directories(work);
        const std::string file = work + "model.gguf", other = work + "other.gguf";
        for (const std::string& f : {file, other}) {
            fs::copy_file(dir + "signed.gguf", f);
            fs::copy_file(dir + "signed.gguf.sig", f + ".sig");
        }
        fs::remove(cache);

        // A file changed in the last 2 s is verified but not cached: its timestamps could still be those of a
        // later write in the same clock tick.
        loom::trust::forget_process_cache();
        const uint64_t h0 = loom::trust::files_hashed();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::Verified);
        loom::trust::forget_process_cache();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::Verified);
        LOOM_CHECK(loom::trust::files_hashed() == h0 + 2);
        std::this_thread::sleep_for(std::chrono::milliseconds(2200));

        // Settled: hashed once, then answered from the cache as a new process would be.
        loom::trust::forget_process_cache();
        const uint64_t h1 = loom::trust::files_hashed();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::Verified);
        LOOM_CHECK(loom::trust::files_hashed() == h1 + 1 && fs::exists(cache));
        loom::trust::forget_process_cache();
        const auto cached = loom::trust::verify_file(file);
        LOOM_CHECK(cached.status == Status::Verified && cached.signer == "test-key-A");
        LOOM_CHECK(loom::trust::files_hashed() == h1 + 1);

        // A damaged cache costs a hash at most, never trust: lines that do not parse are skipped.
        {
            std::ofstream junk(cache, std::ios::app);
            junk << "v1 not a line\nv2 1 2 3 4 5 6 7\n\n";
        }
        loom::trust::forget_process_cache();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::Verified);
        LOOM_CHECK(loom::trust::files_hashed() == h1 + 1);

        // A key no longer trusted is not taken from the cache.
        set_env("LOOM_TRUSTED_KEYS", "");
        loom::trust::forget_process_cache();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::UnknownSigner);
        set_env("LOOM_TRUSTED_KEYS", dir + "trusted_keys");

        // One byte rewritten in place, the size the same and the modification time put back: the change time
        // still moves, so the file is hashed again, and refused.
        const auto mtime = fs::last_write_time(file);
        {
            std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-1, std::ios::end);
            const char last = static_cast<char>(f.get());
            f.seekp(-1, std::ios::end);
            f.put(static_cast<char>(last ^ 1));
        }
        fs::last_write_time(file, mtime);
        LOOM_CHECK(fs::last_write_time(file) == mtime && fs::file_size(file) == fs::file_size(dir + "signed.gguf"));
        loom::trust::forget_process_cache();
        const uint64_t h2 = loom::trust::files_hashed();
        LOOM_CHECK(loom::trust::verify_file(file).status == Status::Invalid);
        LOOM_CHECK(loom::trust::files_hashed() == h2 + 1);

        // LOOM_VERIFY_CACHE=off: a settled file that would be cached is hashed every time, and nothing is written.
        set_env("LOOM_VERIFY_CACHE", "off");
        fs::remove(cache);
        loom::trust::forget_process_cache();
        const uint64_t h3 = loom::trust::files_hashed();
        LOOM_CHECK(loom::trust::verify_file(other).status == Status::Verified);
        loom::trust::forget_process_cache();
        LOOM_CHECK(loom::trust::verify_file(other).status == Status::Verified);
        LOOM_CHECK(loom::trust::files_hashed() == h3 + 2 && !fs::exists(cache));
    }
#endif

    LOOM_TEST_REPORT_AND_RETURN();
}
