"""P3 end-to-end: AES-128-CTR proven and Rust-verified against the P0
recorder's ciphertext (token-binding.md §12 P3).

The gadget commits key/IV/plaintext bytes and proves the CTR ciphertext
(GCM counter layout) of a packet at its PUBLIC transcript position equals
the recorder's, pinned public for this standalone gate. Positives: a
block-aligned request packet at position 0; a response packet starting
mid-block (position 3, three blocks, partial first and last); the second
response packet of a later turn (position 19, counters from 6). Cheats
(want REJECT): a wrong public ciphertext byte; a tampered key byte; a
tampered plaintext byte; a tampered MixColumns intermediate; a tampered IV
byte; a later request proven from position 0 (the old per-direction restart);
a response packet proven one block off; and the re-interpretation attack —
the recorded ciphertext decrypted under another position's keystream and
claimed as tokens, internally consistent and matching the ciphertext, so
only the counter pins derived from the public position reject it.

Run on the Spark:  ~/venv-hf/bin/python tests/test_aes_p3.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch  # noqa: F401

import core
import claims as _C        # noqa: F401
import packets as _PK      # noqa: F401
from tape import Tape
from _rust_verify import rust_verify_tape

import token_binding as tb
import aes_trace as _at
from ref.token_recorder import TOKEN_BYTES, serialize_tokens, aes128_ctr_gcm

CFG = core.LigeroConfig(ELL=64, K_DEG=64, N_LIG=256, T_QUERIES=4)
SEED = b"aes-p3"
VEC_PATH = pathlib.Path(__file__).parent / "vectors" / "token_binding_v0.json"


def _vec(name):
    with open(VEC_PATH) as f:
        return next(v for v in json.load(f)["vectors"] if v["name"] == name)


def _packet(name, k):
    """(key, iv, plaintext, ct, keystream offset) of packet k of a vector."""
    v = _vec(name)
    p = v["packets"][k]
    return (bytes.fromhex(v["key"]), bytes.fromhex(v["iv"]),
            serialize_tokens(p["tokens"]), bytes.fromhex(p["ct"]),
            TOKEN_BYTES * p["pos"])


def _build(key, iv, pt, ct_public, offset, _tamper=None):
    core._COSET_POWERS_K_CACHE.clear()
    tape = Tape(CFG, lazy=True)
    tables = tb.register_binding_tables(tape, with_xor=True)
    tb.aes_ctr_gadget(tape, tables, key, iv, pt, ct_public=ct_public,
                      offset=offset, _tamper=_tamper)
    return tape


def run_case(label, key, iv, pt, ct_public, want_accept, offset=0,
             _tamper=None):
    tape = _build(key, iv, pt, ct_public, offset, _tamper)
    acc, msg = rust_verify_tape(tape, tape.prove(seed=SEED), seed=SEED)
    ok = acc == want_accept
    print(f"[{'OK ' if ok else 'XX '}] {label}: "
          f"verify={'ACCEPT' if acc else 'REJECT'} "
          f"(want {'ACCEPT' if want_accept else 'REJECT'}) ({msg})", flush=True)
    return ok


def main():
    # request, 4 tokens = 16 bytes = 1 block at position 0
    key, iv, pt, ct, off = _packet("blocky", 0)
    assert off == 0 and aes128_ctr_gcm(key, iv, pt) == ct
    # response at position 3: keystream [12, 40) = blocks 0..2, lead 12
    rkey, riv, rpt, rct, roff = _packet("uneven", 1)
    assert roff == 12 and aes128_ctr_gcm(rkey, riv, rpt, roff) == rct
    # turn 2: its request (position 11) and its second response packet
    # (position 19: keystream [76, 92) = blocks 4..5, counters 6..7)
    mkey, miv, qpt, qct, qoff = _packet("multiturn", 3)
    _, _, mpt, mct, moff = _packet("multiturn", 5)
    assert (qoff, moff) == (44, 76)
    assert aes128_ctr_gcm(mkey, miv, mpt, moff) == mct

    wrong_ct = bytearray(ct)
    wrong_ct[3] ^= 1
    # re-interpretation: the recorded response ct decrypted one block on
    fake_off = roff + 16
    fake_pt = aes128_ctr_gcm(rkey, riv, rct, fake_off)
    fake_trace = _at.trace(rkey, riv, fake_pt, fake_off)
    assert fake_trace["ciphertext"] == rct

    results = [
        run_case("P3 positive, 1 block (P0 vector)", key, iv, pt, ct, True),
        run_case("P3 positive, response packet mid-block (pos 3, 3 blocks)",
                 rkey, riv, rpt, rct, True, offset=roff),
        run_case("P3 positive, turn-2 second response packet (pos 19)",
                 mkey, miv, mpt, mct, True, offset=moff),
        run_case("cheat: wrong public ct byte", key, iv, pt, bytes(wrong_ct), False),
        run_case("cheat: tampered key byte", key, iv, pt, ct, False,
                 _tamper=lambda t: t["rk"][0].__setitem__(3, t["rk"][0][3] ^ 1)),
        run_case("cheat: tampered plaintext byte", key, iv, pt, ct, False,
                 _tamper=lambda t: t["pt_bytes"][0].__setitem__(
                     5, t["pt_bytes"][0][5] ^ 1)),
        run_case("cheat: tampered MixColumns mid", key, iv, pt, ct, False,
                 _tamper=lambda t: t["mc_mid"][0][4][7].__setitem__(
                     1, t["mc_mid"][0][4][7][1] ^ 1)),
        run_case("cheat: tampered IV byte", key, iv, pt, ct, False,
                 _tamper=lambda t: t["iv_bytes"].__setitem__(
                     2, t["iv_bytes"][2] ^ 1)),
        run_case("cheat: turn-2 request proven from position 0",
                 mkey, miv, qpt, qct, False, offset=0),
        run_case("cheat: response packet proven one block off",
                 rkey, riv, rpt, rct, False, offset=fake_off),
        run_case("cheat: recorded ct re-read at another position",
                 rkey, riv, rpt, rct, False, offset=roff,
                 _tamper=lambda t: t.update(fake_trace)),
    ]
    fails = results.count(False)
    print(f"=== aes P3: {len(results) - fails}/{len(results)} "
          f"{'PASS' if not fails else 'FAIL'} ===")
    return fails


if __name__ == "__main__":
    raise SystemExit(main())
