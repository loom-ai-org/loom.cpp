---
type: adr
status: accepted
date: 2026-12-02
domain: packaging
tags: [security, signing, ed25519, trust, scope, tofu, distribution]
supersedes: []
---

# ADR-149: A Third Party's Key Is Trusted for Its Own Origins

Serves [Epic-08](../epics/epic-08-packaging-and-release.md). Builds on
[ADR-148](adr-148-a-model-file-is-checked-against-its-signature-before-it-is-parsed.md), which checks a file
against the keys a machine trusts, and says nothing about how a key other than loom-ai-org's gets trusted.

## Context

The engine refuses an unsigned file by default, and trusts one key out of the box: loom-ai-org's, which signs
the published zoo. A model from anyone else (a fine-tune on another Hub account, a company's private models)
loads under `require` only once its publisher's key is trusted. Before this ADR that meant editing a file by
hand, and a key added there vouched for every file from anywhere.

A publisher can put its `.pub` in its own repo. **A key from the same place as the file is not evidence of who
published it**: whoever controls the repo can sign a harmful file and put their own key beside it. The key from
the repo proves only that the file is the one its signer published, which a download already mostly proves.

What other systems do, none of which trusts a key found beside the file as such:

* **Keys shipped with the software** (Debian's and Fedora's keyrings, a browser's CA store): ADR-148's built-in
  key.
* **A key fetched out of band and bound to one source** (apt's `signed-by=` for a third-party repo, Notation's
  trust policy): the vendor's key vouches for the vendor's packages only.
* **Trust on first use, then pinning** (SSH's `known_hosts`, Docker Content Trust's root keys, Android's update
  signing): the first contact is not verified, but a key that later changes is refused, which stops a repo taken
  over after the user started using it.
* **Keyless identity** (Sigstore: PyPI attestations, npm provenance, the OpenSSF `model-signing` project): the
  signer proves an identity (a CI workflow, an email) for a short-lived certificate, and a public transparency
  log makes a wrongly issued one visible. The strongest, and the most infrastructure.

## Options

A. **Trust a repo's `.pub` on every load.** Protects against damage and tampering in transit, which the
   download's own checks mostly cover. A hijacked repo swaps model and key together and passes `require`.
B. **Explicit keys only.** The user adds every publisher's key themselves. The strictest, and the most
   friction: every third-party model fails its first load.
C. **Scoped keys, and the repo's key pinned on first use** (apt plus SSH). A key can be bound to the origins it
   may vouch for. A Hub model's repo key is trusted for that repo the first time it is seen, with a warning, and
   recorded; from then on the repo's files must be signed by that key, and a repo that changes it is refused.
D. **Sigstore identities.** Right if third-party publishing grows. It needs Fulcio, Rekor and a TUF root, and
   network access or a trust bundle to verify.

## Decision

**C.** D stays open: the `.sig` is a DSSE envelope with an in-toto statement, the format Sigstore and
`model-signing` use.

1. **A key line can carry scopes**: `ed25519 <base64 key> [name] [scope=<pattern>]...`. A key with scopes
   vouches only for a file whose ORIGIN matches one. A pattern's `*` is any run of characters, `/` included, and
   it must match the whole origin. A key with no scope vouches for anything, as before; the same key on two lines
   has both lines' scopes, or none if either has none.
2. **The origin is the host's to name.** The engine loads a path; loom-py knows the file came from
   `hf://<org>/<repo>/<file>` and says so. Without a name, a file's origin is its absolute path, so
   `scope=/srv/models/acme/*` scopes a key to a directory.
3. **A host passes its choices per load**, as one `trust::Options` argument on `GgufModel::load`,
   `GgufModel::load_metadata` and `load_voice`: the policy (ADR-148's `verify`), extra key lines for this load
   (not filtered by scope: the host gave them for it), and the origin.
4. **A refusal by a key trusted elsewhere says so**: the key, its scopes, where it was configured, and the
   file's origin. Otherwise the fix looks like adding the key again.
5. **loom-py does the Hub's part** (loom-py `loom/_trust.py`):
   * `loom.trust_key(key, scope=...)`, `loom.trusted_keys()`, `loom.untrust_key(key_id)`, and
     `python -m loom trust add|list|remove`, on the user's file.
   * `trusted_keys=` on a load: keys for that load only, which also skip the pinning below.
   * `from_pretrained` from any owner but loom-ai-org, under `require`, looks for `*.pub` at the repo's top
     level before downloading the model.
   * **One key per Hub owner.** The first repo of an owner that is used has its key added to the user's file
     with `scope=hf://<owner>/*`, every repo of that user or org, with a warning unless the user already trusted
     it. It is pinned even then: a key trusted unscoped by hand would otherwise leave the owner with no pin, and
     a later swap would look like a first use. From then on, a repo of that owner publishing a different key is
     refused before the download, naming both keys and how to accept a confirmed rotation (`untrust_key`, then
     load again). A repo publishing more than one key is refused outright: which speaks for the owner is not
     something to guess. A key the user added by hand for the owner's scope counts as the pin.
   * Per owner rather than per repo: a publisher signs all its repos with one key, so a repo of the same owner
     showing another key is the case a takeover of one repo produces, and a per-repo pin would accept it as that
     repo's first use.
   * A loom-ai-org repo is never asked for a key: the built-in key is its only one.
6. **`scripts/loom_sign.py verify` applies scopes too** (`--origin`), so the second implementation still agrees.

## Consequences

* **A third party's model loads under `require` with no setup**, and a later swap of its key is caught. The
  first download is trusted on the repo's word, which the warning says.
* **A key trusted for one publisher cannot vouch for another's files**, whether pinned or added by hand with a
  scope.
* **A publisher has to use one key for all its repos**, and replacing it means every user accepts the new one
  by hand. The publishing guide in the README says so, and `loom-export --sign-key` makes signing with that one
  key part of the export.
* **The format is backward compatible in one direction only.** An engine before this ADR reads `scope=...` as
  part of the key's name, and trusts the key everywhere. No released engine reads trusted keys yet (ADR-148
  ships with this one), so no user has one.
* The user's file is now written by a program as well as by hand. loom-py appends lines and removes only lines
  it is asked to, and keeps comments.
