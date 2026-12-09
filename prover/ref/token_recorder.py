"""Reference recorder for the token-binding construction (paper Appendix E,
analysis/token-binding.md §9/§12 P0).

This file IS the byte-level spec the circuit must match: it maps one
session's transcript (its request and response packets, in order) and the
session's key material to the public digests

    H2        = SHA256( key || iv )                              per session
    H1[k]     = SHA256( PAYLOAD[k] )                             per packet
    PAYLOAD[k] = serialize(tokens[k]) XOR KS[4·pos[k] : 4·(pos[k] + n[k])]
    KS        = E_K(iv || BE32(2)) || E_K(iv || BE32(3)) || ...  one keystream

exactly as the recording side (e.g. the interlock frontend) computes them,
and it is the test-vector source for every implementation phase (P1-P5).

Pinned conventions (v0) — every constant here is part of the public claim
format; a mismatch anywhere silently breaks the binding (B1/B2):

  * Token serialization: each token id is 4 little-endian bytes
    (`TOKEN_BYTES = 4`); the payload length is always a multiple of 4, and
    a token unit never straddles a 16-byte AES block (4 | 16).
  * Cipher: AES-128 in counter mode with the AES-GCM counter layout, so
    hardware that encrypts with AES-GCM produces byte-identical ciphertext:
    with a 96-bit IV, GCM's J0 = IV || 0x00000001 and the first ciphertext
    counter block is inc32(J0) = IV || 0x00000002; block j uses
    IV || BE32(2 + j). PAYLOAD is ciphertext only — the GCM tag is never
    hashed (v6 interlock: nothing verifies tags; integrity comes from the
    certificate chain). A session's payloads, concatenated in position
    order, are AES-GCM(key, iv, serialize(transcript)) without the tag, so a
    streaming GCM core, or a CTR core seeking to a packet's counter block,
    produces every packet. The 32-bit counter never wraps.
  * Key material: `key (16 bytes) || iv (12 bytes)`, 28 bytes, hashed as-is
    for H2. One key material per session (v6 decision 1 widened from one
    exchange to the session), fixed with the session's first request, before
    any response exists, and never reused for another session.
  * Packetization: one keystream per session, addressed by transcript
    position (token-binding.md §9.5). The transcript is the session's tokens
    in model-context order, requests and responses interleaved as they occur
    (request 1, response 1, request 2, ...). The token at transcript
    position p, whichever direction carries it, is unit p and is encrypted
    with keystream bytes [4p, 4p + 4). Packet k carries the contiguous
    positions [pos[k], pos[k] + n[k]) of one direction; packets tile the
    transcript from position 0 in order, so every keystream byte is used at
    most once per session, across directions, turns and packets alike. The
    packet's start position is public (the verifier derives it from the
    certified lengths of the session's earlier packets), and it is the same
    context position the model uses for that token.
  * Append-only: a position is never encrypted twice. A regenerated or
    edited continuation is a new session (new key material), never a rewind,
    and a later request carries only its new tokens; the earlier turns are
    the session's already-recorded packets.

The AES here is pure Python from FIPS-197 (S-box generated algebraically,
not typed), validated by test_token_recorder.py against the FIPS-197
Appendix C vector and cross-checked against the `cryptography` library's
AES-GCM ciphertext when that library is available. SHA-256 is hashlib
(the reference by definition).
"""
import hashlib
import json
import sys

TOKEN_BYTES = 4          # little-endian bytes per token id
KEY_BYTES = 16           # AES-128
IV_BYTES = 12            # 96-bit IV, GCM-compatible
AES_BLOCK = 16
CTR_START = 2            # GCM: ciphertext counter blocks start at inc32(J0)
CTR_MAX = (1 << 32) - 1  # the 32-bit counter field must never wrap
DIRECTIONS = ("in", "out")   # request, response


# ---------------------------------------------------------------- AES-128

def _gf_mul(a, b):
    """Multiply in GF(2^8) mod x^8 + x^4 + x^3 + x + 1 (0x11b)."""
    r = 0
    for _ in range(8):
        if b & 1:
            r ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return r


def _build_sbox():
    """S-box from the definition: multiplicative inverse then affine map —
    generated, not transcribed, so there is no 256-entry table to typo."""
    # inverses by brute force (256^2 once at import; fine for a reference)
    inv = [0] * 256
    for x in range(1, 256):
        for y in range(1, 256):
            if _gf_mul(x, y) == 1:
                inv[x] = y
                break
    sbox = []
    for x in range(256):
        b = inv[x]
        s = 0
        for i in range(8):
            bit = ((b >> i) ^ (b >> ((i + 4) % 8)) ^ (b >> ((i + 5) % 8)) ^
                   (b >> ((i + 6) % 8)) ^ (b >> ((i + 7) % 8)) ^ (0x63 >> i)) & 1
            s |= bit << i
        sbox.append(s)
    return sbox


SBOX = _build_sbox()
assert SBOX[0x00] == 0x63 and SBOX[0x53] == 0xED, "S-box generation broken"


def _key_expand(key):
    """AES-128 key schedule: 11 round keys of 16 bytes."""
    assert len(key) == KEY_BYTES
    w = [list(key[4 * i:4 * i + 4]) for i in range(4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = t[1:] + t[:1]                      # RotWord
            t = [SBOX[b] for b in t]               # SubWord
            t[0] ^= rcon                           # Rcon
            rcon = _gf_mul(rcon, 2)
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return [bytes(sum(w[4 * r:4 * r + 4], [])) for r in range(11)]


def _encrypt_block(rks, block):
    """One AES-128 block encryption. State is column-major per FIPS-197:
    state[r][c] = in[r + 4c]."""
    s = [[block[r + 4 * c] for c in range(4)] for r in range(4)]

    def add_rk(rk):
        for c in range(4):
            for r in range(4):
                s[r][c] ^= rk[r + 4 * c]

    add_rk(rks[0])
    for rnd in range(1, 11):
        for r in range(4):                          # SubBytes
            for c in range(4):
                s[r][c] = SBOX[s[r][c]]
        for r in range(1, 4):                       # ShiftRows
            s[r] = s[r][r:] + s[r][:r]
        if rnd < 10:                                # MixColumns
            for c in range(4):
                a = [s[r][c] for r in range(4)]
                s[0][c] = _gf_mul(a[0], 2) ^ _gf_mul(a[1], 3) ^ a[2] ^ a[3]
                s[1][c] = a[0] ^ _gf_mul(a[1], 2) ^ _gf_mul(a[2], 3) ^ a[3]
                s[2][c] = a[0] ^ a[1] ^ _gf_mul(a[2], 2) ^ _gf_mul(a[3], 3)
                s[3][c] = _gf_mul(a[0], 3) ^ a[1] ^ a[2] ^ _gf_mul(a[3], 2)
        add_rk(rks[rnd])
    return bytes(s[r % 4][r // 4] for r in range(16))


def ctr_blocks(offset, n):
    """Keystream blocks that cover bytes [offset, offset + n): returns
    (first, count, lead) — keystream block indices first .. first+count-1
    (counter suffixes BE32(CTR_START + first + j)), with the segment starting
    `lead` bytes into the first block. Raises if the counter would wrap."""
    if offset < 0 or n <= 0:
        raise ValueError(f"bad keystream segment (offset {offset}, length {n})")
    first, lead = divmod(offset, AES_BLOCK)
    count = (lead + n + AES_BLOCK - 1) // AES_BLOCK
    if CTR_START + first + count - 1 > CTR_MAX:
        raise ValueError("keystream exhausted: the 32-bit counter would wrap")
    return first, count, lead


def aes128_ctr_gcm(key, iv, plaintext, offset=0):
    """AES-128-CTR with the GCM counter layout: keystream block j is
    E_K( iv || BE32(CTR_START + j) ), and output byte i is
    plaintext[i] XOR KS[offset + i]. At offset 0 the bytes are identical to
    AES-GCM ciphertext for the same (key, iv, plaintext); at any offset they
    are the matching slice of the AES-GCM ciphertext of the longer message."""
    assert len(key) == KEY_BYTES and len(iv) == IV_BYTES
    if not plaintext:
        return b""
    first, count, lead = ctr_blocks(offset, len(plaintext))
    rks = _key_expand(key)
    ks = bytearray()
    for j in range(first, first + count):
        ks.extend(_encrypt_block(rks, iv + (CTR_START + j).to_bytes(4, "big")))
    return bytes(p ^ k for p, k in zip(plaintext, ks[lead:]))


# ---------------------------------------------------- serialization + record

def serialize_tokens(tokens):
    """Fixed-width serialization: 4 little-endian bytes per token id."""
    out = bytearray()
    for t in tokens:
        if not (0 <= t < 1 << (8 * TOKEN_BYTES)):
            raise ValueError(f"token id {t} out of range")
        out.extend(int(t).to_bytes(TOKEN_BYTES, "little"))
    return bytes(out)


def key_material(key, iv):
    """The H2 preimage: key (16) || iv (12)."""
    if len(key) != KEY_BYTES or len(iv) != IV_BYTES:
        raise ValueError("key material is a 16-byte key and a 12-byte iv")
    return bytes(key) + bytes(iv)


def encrypt_tokens(key, iv, pos, tokens):
    """PAYLOAD of a packet carrying transcript positions
    [pos, pos + len(tokens)): unit p is encrypted with keystream bytes
    [TOKEN_BYTES·p, TOKEN_BYTES·(p + 1))."""
    return aes128_ctr_gcm(key, iv, serialize_tokens(tokens),
                          offset=TOKEN_BYTES * pos)


def record_session(key, iv, packets):
    """The recorder: one session's key material and its packets, given in
    transcript order as (direction, tokens) pairs -> the public digests (H2
    once; per packet its start position and H1), plus the intermediates the
    circuit difftests need. Positions are assigned contiguously from 0, so
    no position is ever encrypted twice. The session opens with a request,
    which carries the key commitment H2."""
    km = key_material(key, iv)
    if not packets or packets[0][0] != "in":
        raise ValueError("a session opens with a request (it carries H2)")
    out, pos = [], 0
    for direction, tokens in packets:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction {direction!r} is not one of {DIRECTIONS}")
        if not tokens:
            raise ValueError("empty payloads are never recorded")
        ct = encrypt_tokens(key, iv, pos, tokens)
        out.append({"dir": direction, "pos": pos, "ct": ct.hex(),
                    "H1": hashlib.sha256(ct).hexdigest()})
        pos += len(tokens)
    return {"H2": hashlib.sha256(km).hexdigest(), "key_material": km.hex(),
            "packets": out}


# --------------------------------------------------------------- vectors

def _deterministic_bytes(seed, n):
    """Deterministic expandable bytes for test vectors (no RNG state)."""
    out = bytearray()
    counter = 0
    while len(out) < n:
        out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:n])


VECTOR_SESSIONS = [
    # (name, [(direction, number of tokens), ...] in transcript order)
    ("tiny", [("in", 1), ("out", 1)]),
    ("blocky", [("in", 4), ("out", 4)]),            # block-aligned packets
    ("uneven", [("in", 3), ("out", 7)]),            # response starts mid-block
    ("prompt50", [("in", 50), ("out", 13)]),
    # two turns, each response split into two packets: request 2 follows
    # response 1 in the context, and most packets start mid-block
    ("multiturn", [("in", 5), ("out", 4), ("out", 2),
                   ("in", 3), ("out", 5), ("out", 4)]),
]


def make_vectors():
    """Deterministic test vectors for the circuit phases (P1-P5)."""
    vectors = []
    for name, shape in VECTOR_SESSIONS:
        seed = b"token-binding-v0/" + name.encode()
        key = _deterministic_bytes(seed + b"/key", KEY_BYTES)
        iv = _deterministic_bytes(seed + b"/iv", IV_BYTES)
        packets = [(d, [int.from_bytes(_deterministic_bytes(
                        seed + b"/p%d/t%d" % (k, i), 3), "little") % 202048
                        for i in range(n)])
                   for k, (d, n) in enumerate(shape)]
        rec = record_session(key, iv, packets)
        vectors.append({
            "name": name, "key": key.hex(), "iv": iv.hex(),
            "key_material": rec["key_material"], "H2": rec["H2"],
            "packets": [{"dir": p["dir"], "pos": p["pos"], "tokens": toks,
                         "ct": p["ct"], "H1": p["H1"]}
                        for p, (_d, toks) in zip(rec["packets"], packets)],
        })
    return {"spec": "token-binding-v0", "token_bytes": TOKEN_BYTES,
            "ctr_start": CTR_START,
            "key_material_layout": "key16 || iv12",
            "keystream_offset": "token_bytes * transcript position",
            "vectors": vectors}


if __name__ == "__main__":
    out = make_vectors()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {len(out['vectors'])} vectors to {sys.argv[1]}")
    else:
        print(json.dumps(out, indent=1))
