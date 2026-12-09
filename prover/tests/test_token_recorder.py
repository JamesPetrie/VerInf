"""P0 gates for the token-binding reference recorder (ref/token_recorder.py).

Run: python tests/run_tests.py test_token_recorder   (pure Python, no GPU)

Covers: the AES core against the FIPS-197 Appendix C vector; the pinned
GCM-counter-layout claim (our CTR output == AES-GCM ciphertext byte-for-byte)
against the `cryptography` library when available, including offset slices
and whole multi-turn sessions; the serialization, key-material, and
keystream-separation invariants; position addressing (token-binding.md
§9.5); the recorder's refusals; and vector determinism.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
import token_recorder as tr


def _aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        print("    (cryptography not installed — GCM cross-check skipped)")
        return None
    return AESGCM


def _session(seed, shape):
    """Deterministic (key, iv, packets) for a [(direction, n), ...] shape."""
    key = hashlib.sha256(seed + b"/k").digest()[:16]
    iv = hashlib.sha256(seed + b"/iv").digest()[:12]
    packets = [(d, [int.from_bytes(hashlib.sha256(
                    seed + b"/%d/%d" % (k, i)).digest()[:3], "little") % 202048
                    for i in range(n)])
               for k, (d, n) in enumerate(shape)]
    return key, iv, packets


# two turns; both responses split into packets; most packets start mid-block
MULTITURN = [("in", 5), ("out", 4), ("out", 2), ("in", 3), ("out", 5), ("out", 4)]


def test_fips197_appendix_c_block():
    # FIPS-197 Appendix C.1: AES-128, key 000102...0f, pt 00112233...ff
    key = bytes(range(16))
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    rks = tr._key_expand(key)
    ct = tr._encrypt_block(rks, pt)
    assert ct.hex() == "69c4e0d86a7b0430d8cdb78070b4c55a", ct.hex()


def test_gcm_ciphertext_equality():
    # The pinned compatibility claim: AES-CTR with the GCM counter layout
    # reproduces AES-GCM ciphertext exactly (tag excluded). Uses the
    # cryptography library as the independent reference when installed.
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        print("    (cryptography not installed — GCM cross-check skipped)")
        return
    key = hashlib.sha256(b"tb-gcm-key").digest()[:16]
    iv = hashlib.sha256(b"tb-gcm-iv").digest()[:12]
    for n in (1, 15, 16, 17, 64, 100):
        pt = hashlib.sha256(b"tb-gcm-pt%d" % n).digest() * 4
        pt = pt[:n]
        ref = AESGCM(key).encrypt(iv, pt, None)[:n]   # strip the tag
        ours = tr.aes128_ctr_gcm(key, iv, pt)
        assert ours == ref, f"GCM mismatch at len {n}"


def test_offset_encryption_is_a_slice_of_one_stream():
    # A segment at keystream offset o is the matching slice of the stream
    # encrypted from 0: against our own offset-0 output always, and against
    # library AES-GCM when available. Offsets cover block-aligned, mid-block,
    # and last-byte-of-block starts; lengths cover partial first/last blocks.
    key = hashlib.sha256(b"tb-off-key").digest()[:16]
    iv = hashlib.sha256(b"tb-off-iv").digest()[:12]
    full_pt = (hashlib.sha256(b"tb-off-pt").digest() * 4)[:120]
    whole = tr.aes128_ctr_gcm(key, iv, full_pt)
    AESGCM = _aesgcm()
    if AESGCM is not None:
        assert whole == AESGCM(key).encrypt(iv, full_pt, None)[:len(full_pt)]
    for o in (0, 1, 4, 12, 15, 16, 17, 36, 44, 63, 64, 100):
        for n in (1, 4, 13, 16, 20):
            if o + n > len(full_pt):
                continue
            got = tr.aes128_ctr_gcm(key, iv, full_pt[o:o + n], offset=o)
            assert got == whole[o:o + n], (o, n)


def test_ctr_roundtrip():
    key = bytes(range(16))
    iv = bytes(range(12))
    pt = bytes(range(256)) * 2
    ct = tr.aes128_ctr_gcm(key, iv, pt)
    assert tr.aes128_ctr_gcm(key, iv, ct) == pt      # CTR is an involution
    assert ct != pt
    ct36 = tr.aes128_ctr_gcm(key, iv, pt[:40], offset=36)
    assert tr.aes128_ctr_gcm(key, iv, ct36, offset=36) == pt[:40]


def test_serialization():
    assert tr.serialize_tokens([0]) == b"\x00\x00\x00\x00"
    assert tr.serialize_tokens([1, 258]) == b"\x01\x00\x00\x00\x02\x01\x00\x00"
    assert len(tr.serialize_tokens(list(range(7)))) == 28   # PLD_LEN = 4*T
    try:
        tr.serialize_tokens([1 << 32])
        assert False, "out-of-range token accepted"
    except ValueError:
        pass


def test_record_shape_and_h2_layout():
    key, iv, packets = _session(b"shape", [("in", 3), ("out", 2), ("in", 1),
                                           ("out", 3)])
    rec = tr.record_session(key, iv, packets)
    km = bytes.fromhex(rec["key_material"])
    assert km == key + iv and len(km) == 28
    assert rec["H2"] == hashlib.sha256(km).hexdigest()
    assert [p["pos"] for p in rec["packets"]] == [0, 3, 5, 6]
    assert [p["dir"] for p in rec["packets"]] == ["in", "out", "in", "out"]
    for p, (_d, toks) in zip(rec["packets"], packets):
        ct = bytes.fromhex(p["ct"])
        assert len(ct) == 4 * len(toks)
        assert p["H1"] == hashlib.sha256(ct).hexdigest()
        assert ct == tr.encrypt_tokens(key, iv, p["pos"], toks)


def test_keystream_separation():
    # Every packet's keystream interval [4·pos, 4·(pos + n)) is disjoint from
    # every other's, across directions and turns, and together they tile the
    # transcript: no keystream byte is used twice in a session. (The P0 rule
    # started every stream at 0, so a second request under the same key reused
    # the first request's keystream.)
    key, iv, packets = _session(b"disjoint", MULTITURN)
    rec = tr.record_session(key, iv, packets)
    spans = sorted((4 * p["pos"], 4 * (p["pos"] + len(t)))
                   for p, (_d, t) in zip(rec["packets"], packets))
    assert spans[0][0] == 0
    for (_a, b), (c, _d) in zip(spans, spans[1:]):
        assert b == c, "keystream intervals overlap or leave a gap"
    # the same token at every position: every ciphertext unit differs
    same = [(d, [7] * n) for d, n in MULTITURN]
    rec = tr.record_session(key, iv, same)
    units = [ct[i:i + 4] for p in rec["packets"]
             for ct in [bytes.fromhex(p["ct"])] for i in range(0, len(ct), 4)]
    assert len(set(units)) == len(units)


def test_multiturn_session_is_one_keystream():
    # The multi-turn property: request 2 continues the keystream where
    # response 1 ended, so the session's payloads concatenated in position
    # order ARE the encryption of the whole transcript from position 0, and
    # (with the library) byte-identical to one AES-GCM ciphertext of it.
    key, iv, packets = _session(b"multiturn", MULTITURN)
    rec = tr.record_session(key, iv, packets)
    transcript = tr.serialize_tokens(sum((t for _d, t in packets), []))
    cat = b"".join(bytes.fromhex(p["ct"]) for p in rec["packets"])
    assert cat == tr.aes128_ctr_gcm(key, iv, transcript)
    AESGCM = _aesgcm()
    if AESGCM is not None:
        assert cat == AESGCM(key).encrypt(iv, transcript, None)[:len(transcript)]


def test_packet_reproducible_from_its_position_alone():
    # Position addressability: a token's ciphertext unit depends only on
    # (key, iv, position, token), never on how the transcript was split into
    # packets — so a challenged packet (e.g. a response packet other than
    # the first) is re-derived from its own public position, with no other
    # packet in hand.
    key, iv, _ = _session(b"addr", [])
    toks = [int.from_bytes(hashlib.sha256(b"addr%d" % i).digest()[:3],
                           "little") % 202048 for i in range(23)]
    splits = ([("in", 5), ("out", 18)],
              [("in", 5), ("out", 4), ("out", 2), ("out", 12)],
              [("in", 2), ("in", 3), ("out", 1), ("out", 17)])
    cats = []
    for shape in splits:
        packets, i = [], 0
        for d, n in shape:
            packets.append((d, toks[i:i + n]))
            i += n
        rec = tr.record_session(key, iv, packets)
        cats.append(b"".join(bytes.fromhex(p["ct"]) for p in rec["packets"]))
        for p, (_d, t) in zip(rec["packets"], packets):
            assert bytes.fromhex(p["ct"]) == tr.encrypt_tokens(key, iv, p["pos"], t)
    assert cats[0] == cats[1] == cats[2]


def test_recorder_refusals():
    key, iv, packets = _session(b"refuse", [("in", 2), ("out", 2)])

    def refused(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    assert refused(lambda: tr.record_session(key, iv, [("out", [1])])), \
        "a session must open with a request (it carries H2)"
    assert refused(lambda: tr.record_session(key, iv, [])), "empty session"
    assert refused(lambda: tr.record_session(key, iv, [("in", [1]), ("out", [])])), \
        "empty payload"
    assert refused(lambda: tr.record_session(key, iv, [("in", [1]), ("sideways", [2])])), \
        "unknown direction"
    assert refused(lambda: tr.record_session(key[:15], iv, packets)), "short key"
    assert refused(lambda: tr.record_session(key, iv + b"\x00", packets)), "long iv"
    # the 32-bit counter never wraps: the last keystream block is usable,
    # one byte past it is not
    last = 16 * (tr.CTR_MAX - tr.CTR_START)
    assert len(tr.aes128_ctr_gcm(key, iv, b"\x00" * 16, offset=last)) == 16
    assert refused(lambda: tr.aes128_ctr_gcm(key, iv, b"\x00" * 16, offset=last + 1))
    assert refused(lambda: tr.aes128_ctr_gcm(key, iv, b"\x00", offset=-1))


def test_vectors_deterministic_and_consistent():
    v1, v2 = tr.make_vectors(), tr.make_vectors()
    assert v1 == v2
    for v in v1["vectors"]:
        rec = tr.record_session(bytes.fromhex(v["key"]), bytes.fromhex(v["iv"]),
                                [(p["dir"], p["tokens"]) for p in v["packets"]])
        assert rec["H2"] == v["H2"] and rec["key_material"] == v["key_material"]
        assert [(p["pos"], p["ct"], p["H1"]) for p in rec["packets"]] == \
            [(p["pos"], p["ct"], p["H1"]) for p in v["packets"]]
    names = [v["name"] for v in v1["vectors"]]
    assert "multiturn" in names     # the vectors exercise multi-turn sessions


def test_vectors_match_checked_in_file():
    path = os.path.join(os.path.dirname(__file__), "vectors",
                        "token_binding_v0.json")
    if not os.path.exists(path):
        print("    (no checked-in vector file yet — regenerate gate skipped)")
        return
    import json
    with open(path) as f:
        on_disk = json.load(f)
    assert on_disk == tr.make_vectors(), \
        "checked-in vectors diverge from the recorder — spec drift"
