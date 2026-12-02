#!/usr/bin/env python3
"""Sign loom model files, and check them, the way the engine does (ADR-148).

    loom_sign.py keygen NAME                 writes NAME.key (secret, mode 0600) and NAME.pub (a trusted_keys line)
    loom_sign.py sign NAME.key FILE...        writes FILE.sig beside each FILE
    loom_sign.py verify KEYS FILE...          checks each FILE against FILE.sig and the keys in KEYS
                 [--origin ORIGIN]            ...as from ORIGIN (e.g. hf://org/repo/x.gguf), for scoped keys
    loom_sign.py keyid NAME.pub|NAME.key      prints the key's id

A signature is a detached DSSE envelope whose payload is an in-toto Statement naming the file's SHA-256 and size,
signed with Ed25519 (see include/loom/core/model_trust.h). A NAME.pub line goes in a trusted keys file:
LOOM_TRUSTED_KEYS, or ~/.config/loom/trusted_keys. A line may end in `scope=<origin pattern>` words, and a key
with scopes vouches only for files whose origin matches one (`*` is any run of characters): the file's
absolute path, or the ORIGIN given. Sign a file after its last change: a re-export needs a new
signature, and the engine refuses a file that does not match the one beside it.

The verification here is a second implementation of the engine's, in Python: the CI fixtures are signed with it
and checked by the C++ one.

Requires: pip install cryptography
"""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

PAYLOAD_TYPE = "application/vnd.in-toto+json"
STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://github.com/loom-ai-org/loom.cpp/model-signature/v1"
SECRET_TAG = "ed25519-secret"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def raw_public(key: Ed25519PublicKey) -> bytes:
    return key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def key_id(public: bytes) -> str:
    return hashlib.sha256(public).hexdigest()[:16]


def pae(payload_type: str, payload: bytes) -> bytes:
    t = payload_type.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def file_digest(path: Path) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def load_secret(path: Path) -> Ed25519PrivateKey:
    tag, _, value = path.read_text().strip().partition(" ")
    if tag != SECRET_TAG:
        sys.exit(f"{path}: not a loom secret key (expected '{SECRET_TAG} <base64 seed>')")
    return Ed25519PrivateKey.from_private_bytes(base64.b64decode(value.split()[0], validate=True))


def scope_matches(pattern: str, origin: str) -> bool:
    """The engine's `trust::scope_matches`: `*` is any run of characters, `/` included; all of `origin`."""
    return re.fullmatch(".*".join(re.escape(part) for part in pattern.split("*")), origin, re.DOTALL) is not None


def load_public_lines(path: Path, origin: str | None = None) -> dict[str, tuple[Ed25519PublicKey, str]]:
    """The keys in `path` that may vouch for a file from `origin`: all of them when it is None, else the
    unscoped ones and those with a scope that matches it."""
    keys = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        kind, value, *rest = line.split()
        if kind != "ed25519":
            sys.exit(f"{path}: expected 'ed25519 <base64 key> [name] [scope=<origin pattern>]', got {line!r}")
        scopes = [w[len("scope="):] for w in rest if w.startswith("scope=")]
        name = " ".join(w for w in rest if not w.startswith("scope="))
        if origin is not None and scopes and not any(scope_matches(s, origin) for s in scopes):
            continue
        raw = base64.b64decode(value, validate=True)
        keys[key_id(raw)] = (Ed25519PublicKey.from_public_bytes(raw), name)
    return keys


def signature_for(path: Path, secret: Ed25519PrivateKey, digest: str | None = None, size: int | None = None) -> dict:
    """The envelope for `path`. `digest`/`size` override the file's own, for the fixtures that need a lie."""
    actual_digest, actual_size = file_digest(path)
    statement = {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": path.name, "digest": {"sha256": digest or actual_digest}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {"size": actual_size if size is None else size},
    }
    payload = json.dumps(statement, separators=(",", ":"), sort_keys=True).encode()
    public = raw_public(secret.public_key())
    return {
        "payloadType": PAYLOAD_TYPE,
        "payload": b64(payload),
        "signatures": [{"keyid": key_id(public), "sig": b64(secret.sign(pae(PAYLOAD_TYPE, payload)))}],
    }


def write_signature(path: Path, envelope: dict) -> Path:
    out = Path(str(path) + ".sig")
    out.write_text(json.dumps(envelope, indent=2) + "\n")
    return out


def verify(path: Path, keys: dict) -> tuple[str, str]:
    """('verified' | 'unsigned' | 'unknown-signer' | 'invalid', detail), as the engine decides it."""
    sig_path = Path(str(path) + ".sig")
    if not sig_path.exists():
        return "unsigned", f"no signature ({sig_path})"
    try:
        envelope = json.loads(sig_path.read_text())
        payload = base64.b64decode(envelope["payload"], validate=True)
        if envelope["payloadType"] != PAYLOAD_TYPE:
            return "invalid", f"payloadType is {envelope['payloadType']!r}"
        signatures = envelope["signatures"]
    except (ValueError, KeyError, TypeError) as e:
        return "invalid", f"{sig_path} is not a DSSE envelope ({e})"
    for s in signatures:
        if s["keyid"] not in keys:
            continue
        public, name = keys[s["keyid"]]
        try:
            public.verify(base64.b64decode(s["sig"], validate=True), pae(PAYLOAD_TYPE, payload))
        except (InvalidSignature, ValueError):
            return "invalid", f"the signature by trusted key {s['keyid']} does not verify"
        statement = json.loads(payload)
        if statement.get("_type") != STATEMENT_TYPE or statement.get("predicateType") != PREDICATE_TYPE:
            return "invalid", "the signed statement is not a loom model signature"
        want, want_size = statement["subject"][0]["digest"]["sha256"], statement["predicate"]["size"]
        got, got_size = file_digest(path)
        if (got, got_size) != (want, want_size):
            return "invalid", f"the file is not the one signed: sha256 {got} ({got_size} bytes), signed {want} ({want_size})"
        return "verified", f"signed by {name or s['keyid']}"
    first = signatures[0]["keyid"] if signatures else ""
    return "unknown-signer", f"signed by key {first}, which is not a trusted key here"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("name", type=Path)
    s = sub.add_parser("sign")
    s.add_argument("key", type=Path)
    s.add_argument("files", type=Path, nargs="+")
    v = sub.add_parser("verify")
    v.add_argument("keys", type=Path)
    v.add_argument("files", type=Path, nargs="+")
    v.add_argument("--origin", help="where the files came from, for scoped keys (default: each file's absolute path)")
    i = sub.add_parser("keyid")
    i.add_argument("key", type=Path)
    a = p.parse_args()

    if a.cmd == "keygen":
        secret_path, public_path = Path(f"{a.name}.key"), Path(f"{a.name}.pub")
        if secret_path.exists():
            sys.exit(f"{secret_path} exists; not overwriting a secret key")
        secret = Ed25519PrivateKey.generate()
        seed = secret.private_bytes_raw()
        fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"{SECRET_TAG} {b64(seed)}\n")
        public = raw_public(secret.public_key())
        public_path.write_text(f"ed25519 {b64(public)} {a.name.name}\n")
        print(f"{secret_path} (keep it secret), {public_path} (key id {key_id(public)})")
    elif a.cmd == "sign":
        secret = load_secret(a.key)
        for f in a.files:
            print(write_signature(f, signature_for(f, secret)))
    elif a.cmd == "verify":
        bad = 0
        for f in a.files:
            keys = load_public_lines(a.keys, a.origin or Path(f).absolute().as_posix())
            status, detail = verify(f, keys)
            bad += status != "verified"
            print(f"{f}: {status}: {detail}")
        return 1 if bad else 0
    elif a.cmd == "keyid":
        text = a.key.read_text()
        if text.startswith(SECRET_TAG):
            print(key_id(raw_public(load_secret(a.key).public_key())))
        else:
            for kid in load_public_lines(a.key):
                print(kid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
