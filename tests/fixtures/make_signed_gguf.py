#!/usr/bin/env python3
"""Signed and badly signed GGUFs for test_model_trust.cpp and web/test/trust.mjs (ADR-148).

    make_signed_gguf.py OUT_DIR

Signed with scripts/loom_sign.py (Python's `cryptography`), so the engine's C++ check is tested against a second
implementation. The keys come from fixed seeds: they are test keys, trusted only where a test says so.

  trusted_keys          key A, the one the tests trust
  signed.gguf           signed by A
  unsigned.gguf         no .sig
  tampered.gguf         signed.gguf's signature beside a copy with its last byte changed
  other_signer.gguf     signed by B, which no test trusts
  wrong_digest.gguf     signed by A, but the statement names another file's digest
  wrong_size.gguf       signed by A, the right digest, the wrong size
  bad_signature.gguf    A's signature with one byte changed
  not_json.gguf         a .sig that is not JSON
  two_signers.gguf      signed by B, then by A: the trusted one is found after an unknown one

Each GGUF is a tiny loadable model (one weight, an empty topology, a one-function driver).

Requires: pip install gguf cryptography
"""
import base64
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from gguf import GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import loom_sign  # noqa: E402


def key(label: str) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(f"loom test key {label}".encode()).digest())


def gguf(path: Path, tag: str) -> None:
    w = GGUFWriter(str(path), "loom-signed-fixture")
    w.add_string("loom.architecture", "signed_fixture")
    w.add_string("model.graph_topology", '{"version": 1, "nodes": []}')
    w.add_string("model.driver_script", "function infer(inputs) return {%d} end" % len(tag))
    w.add_string("test.tag", tag)
    w.add_tensor("dummy.weight", np.arange(4, dtype=np.float32).reshape(2, 2))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    a, b = key("A"), key("B")
    public_a = loom_sign.raw_public(a.public_key())
    (out / "trusted_keys").write_text(f"# test key A, trusted by the tests only\ned25519 {loom_sign.b64(public_a)} test-key-A\n")

    def make(name: str) -> Path:
        p = out / name
        gguf(p, name)
        Path(str(p) + ".sig").unlink(missing_ok=True)
        return p

    signed = make("signed.gguf")
    loom_sign.write_signature(signed, loom_sign.signature_for(signed, a))
    make("unsigned.gguf")

    tampered = out / "tampered.gguf"
    shutil.copyfile(signed, tampered)
    data = bytearray(tampered.read_bytes())
    data[-1] ^= 1
    tampered.write_bytes(bytes(data))
    shutil.copyfile(str(signed) + ".sig", str(tampered) + ".sig")

    other = make("other_signer.gguf")
    loom_sign.write_signature(other, loom_sign.signature_for(other, b))

    wrong = make("wrong_digest.gguf")
    loom_sign.write_signature(wrong, loom_sign.signature_for(wrong, a, digest=hashlib.sha256(b"another").hexdigest()))

    wrong_size = make("wrong_size.gguf")
    loom_sign.write_signature(wrong_size, loom_sign.signature_for(wrong_size, a, size=wrong_size.stat().st_size + 1))

    bad = make("bad_signature.gguf")
    env = loom_sign.signature_for(bad, a)
    sig = bytearray(base64.b64decode(env["signatures"][0]["sig"]))
    sig[10] ^= 0x40
    env["signatures"][0]["sig"] = loom_sign.b64(bytes(sig))
    loom_sign.write_signature(bad, env)

    not_json = make("not_json.gguf")
    Path(str(not_json) + ".sig").write_text("this is not a signature\n")

    two = make("two_signers.gguf")
    env_b, env_a = loom_sign.signature_for(two, b), loom_sign.signature_for(two, a)
    env_a["signatures"] = env_b["signatures"] + env_a["signatures"]
    loom_sign.write_signature(two, env_a)

    keys = loom_sign.load_public_lines(out / "trusted_keys")
    expected = {"signed.gguf": "verified", "unsigned.gguf": "unsigned", "tampered.gguf": "invalid",
                "other_signer.gguf": "unknown-signer", "wrong_digest.gguf": "invalid", "wrong_size.gguf": "invalid",
                "bad_signature.gguf": "invalid", "not_json.gguf": "invalid", "two_signers.gguf": "verified"}
    for name, want in expected.items():
        got, detail = loom_sign.verify(out / name, keys)
        if got != want:
            sys.exit(f"{name}: Python's check says {got} ({detail}), the fixture means {want}")
    (out / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
