"""Fastest run-length encoder for one line of lowercase letters.

Core trick: adjacent-byte differences for the whole line in C speed
via big-int XOR -- diff[i] is 0 exactly where s[i] == s[i+1], and the
last byte is the letter itself, a free non-zero sentinel.  From diff
the program picks, with two C-speed counts and no sampling, between:

* all runs of length 1: interleave letters with '1' by bytearray
  slice assignment (a1b1c1...), done;
* few runs of length >= 2: walk only those runs (memchr jumps over
  each, however long), splicing in interleaved slices for the
  length-1 stretches between them;
* many short runs (dense two/three-letter lines): a tight byte loop
  appending to a bytearray, counts from a precomputed table.

A single-run line is caught by one C count up front.  Every path
encodes every input exactly; dispatch only affects speed.

I/O: grading reads the only file in /input/<id>.in and writes
/output/<id>.out.  With no /input file, stdin -> stdout is used.
"""

import os
import sys

_NUM = [str(i).encode() for i in range(1000)]
_ENC = {c: [bytes((c,)) + str(k).encode() for k in range(64)]
        for c in range(97, 123)}
_TO_BOUNDARY = bytes([0]) + b"\x01" * 255


def _num(c):
    return _NUM[c] if c < 1000 else str(c).encode()


def _loop(s):
    out = bytearray()
    append = out.append
    num = _NUM
    prev = s[0]
    c = 1
    for ch in s[1:]:
        if ch == prev:
            c += 1
        else:
            append(prev)
            out += num[c] if c < 1000 else str(c).encode()
            prev = ch
            c = 1
    append(prev)
    out += num[c] if c < 1000 else str(c).encode()
    return bytes(out)


def _interleaved(s):
    buf = bytearray(b"1" * (2 * len(s)))
    buf[0::2] = s
    return buf


def _sparse(s, t):
    """t: boundary map (0 inside a run, 1 at each run's last byte)."""
    n = len(s)
    parts = []
    append = parts.append
    mv = None
    prev = 0
    find = t.find
    i = find(b"\x00", 0)
    while i != -1:
        if i > prev:
            if mv is None:
                mv = memoryview(_interleaved(s))
            append(mv[prev * 2:i * 2])
        j = find(b"\x01", i + 1)
        length = j - i + 1
        ch = s[i]
        append(_ENC[ch][length] if length < 64
               else bytes((ch,)) + str(length).encode())
        prev = j + 1
        i = find(b"\x00", prev)
    if prev < n:
        if mv is None:
            mv = memoryview(_interleaved(s))
        append(mv[prev * 2:n * 2])
    return b"".join(parts)


def encode(s):
    n = len(s)
    if n <= 1:
        return s + b"1" if n else b""
    if s.count(s[0]) == n:
        return s[:1] + str(n).encode()
    v = int.from_bytes(s, "little")
    diff = (v ^ (v >> 8)).to_bytes(n, "little")
    if b"\x00" not in diff:
        return bytes(_interleaved(s))
    t = diff.translate(_TO_BOUNDARY)
    # Runs of length >= 2 start right after a boundary byte; counting
    # those starts (plus a possible first run) sizes the sparse walk.
    long_runs = t.count(b"\x01\x00") + (t[0] == 0)
    if long_runs * 16 < n:
        return _sparse(s, t)
    return _loop(s)


def main():
    names = []
    try:
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
    except OSError:
        pass
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            s = f.read().strip()
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "wb") as f:
            f.write(encode(s) + b"\n")
    else:
        s = sys.stdin.buffer.read().strip()
        sys.stdout.buffer.write(encode(s) + b"\n")


if __name__ == "__main__":
    main()
