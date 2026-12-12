#!/usr/bin/env python3
"""Zero-dependency ISO/IEC 18004 QR Code encoder (Byte mode, EC Level M, Versions 1-40).

Outputs:
  - Terminal ANSI half-block art (high-contrast black-on-white regardless of terminal theme)
  - Inline SVG (vector, crispEdges)
  - Minimal grayscale PNG bytes (pure stdlib zlib+struct)
"""
from __future__ import annotations

import struct
import zlib

# ISO/IEC 18004 EC Level M parameters: (total_cw, ec_per_blk, g1_blks, g1_dc, g2_blks, g2_dc)
_VER_M: list[tuple[int, int, int, int, int, int]] = [
    (0, 0, 0, 0, 0, 0),          # 0 placeholder
    (26, 10, 1, 16, 0, 0),       # 1
    (44, 16, 1, 28, 0, 0),       # 2
    (70, 26, 1, 44, 0, 0),       # 3
    (100, 18, 2, 32, 0, 0),      # 4
    (134, 24, 2, 43, 0, 0),      # 5
    (172, 16, 4, 27, 0, 0),      # 6
    (196, 18, 4, 31, 0, 0),      # 7
    (242, 22, 2, 38, 2, 39),     # 8
    (292, 22, 3, 36, 2, 37),     # 9
    (346, 26, 4, 43, 1, 44),     # 10
    (404, 30, 1, 50, 4, 51),     # 11
    (466, 22, 6, 36, 2, 37),     # 12
    (532, 22, 8, 37, 1, 38),     # 13
    (581, 24, 4, 40, 5, 41),     # 14
    (655, 24, 5, 41, 5, 42),     # 15
    (733, 28, 7, 45, 3, 46),     # 16
    (815, 28, 10, 46, 1, 47),    # 17
    (901, 26, 9, 43, 4, 44),     # 18
    (991, 26, 3, 44, 11, 45),    # 19
    (1085, 26, 3, 41, 13, 42),   # 20
    (1156, 26, 17, 42, 0, 0),    # 21
    (1258, 28, 17, 46, 0, 0),    # 22
    (1364, 28, 4, 47, 14, 48),   # 23
    (1474, 28, 6, 45, 14, 46),   # 24
    (1588, 28, 8, 47, 13, 48),   # 25
    (1706, 28, 19, 46, 4, 47),   # 26
    (1828, 28, 22, 45, 3, 46),   # 27
    (1921, 28, 3, 45, 23, 46),   # 28
    (2051, 28, 21, 45, 7, 46),   # 29
    (2185, 28, 19, 47, 10, 48),  # 30
    (2323, 28, 2, 46, 29, 47),   # 31
    (2465, 28, 10, 46, 23, 47),  # 32
    (2611, 28, 14, 46, 21, 47),  # 33
    (2761, 28, 14, 46, 23, 47),  # 34
    (2876, 28, 12, 47, 26, 48),  # 35
    (3034, 28, 6, 47, 34, 48),   # 36
    (3196, 28, 29, 46, 14, 47),  # 37
    (3362, 28, 13, 46, 32, 47),  # 38
    (3532, 28, 40, 47, 7, 48),   # 39
    (3706, 28, 18, 47, 31, 48),  # 40
]

# Alignment pattern centers per version (ISO/IEC 18004 Table E.1)
_ALIGN: list[list[int]] = [
    [], [],
    [6, 18], [6, 22], [6, 26], [6, 30], [6, 34],
    [6, 22, 38], [6, 24, 42], [6, 26, 46], [6, 28, 50], [6, 30, 54], [6, 32, 58], [6, 34, 62],
    [6, 26, 46, 66], [6, 26, 48, 70], [6, 26, 50, 74], [6, 30, 54, 78], [6, 30, 56, 82], [6, 30, 58, 86], [6, 34, 62, 90],
    [6, 28, 50, 72, 94], [6, 26, 50, 74, 98], [6, 30, 54, 78, 102], [6, 28, 54, 80, 106], [6, 32, 58, 84, 110],
    [6, 30, 58, 86, 114], [6, 34, 62, 90, 118],
    [6, 26, 50, 74, 98, 122], [6, 30, 54, 78, 102, 126], [6, 26, 52, 78, 104, 130], [6, 30, 56, 82, 108, 134],
    [6, 34, 60, 86, 112, 138], [6, 30, 58, 86, 114, 142], [6, 34, 62, 90, 118, 146],
    [6, 30, 54, 78, 102, 126, 150], [6, 24, 50, 76, 102, 128, 154], [6, 28, 54, 80, 106, 132, 158],
    [6, 32, 58, 84, 110, 136, 162], [6, 26, 54, 82, 110, 138, 166], [6, 30, 58, 86, 114, 142, 170],
]

# GF(256) with primitive polynomial 0x11D
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _EXP[_LOG[a] + _LOG[b]]


def _rs_gen(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        # multiply poly by (x - alpha^i) == (x + alpha^i)
        a = _EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, c in enumerate(poly):
            nxt[j] ^= c
            nxt[j + 1] ^= _gf_mul(c, a)
        poly = nxt
    return poly


def _rs_encode(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_gen(ec_len)
    res = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = res[i]
        if coef != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data):]


def _pick_version(n_bytes: int) -> int:
    for v in range(1, 41):
        _tot, ec, g1b, g1d, g2b, g2d = _VER_M[v]
        data_cw = g1b * g1d + g2b * g2d
        cc_bits = 8 if v <= 9 else 16
        avail_bytes = (data_cw * 8 - 4 - cc_bits) // 8
        if n_bytes <= avail_bytes:
            return v
    raise ValueError(f"Payload too large for QR EC Level M ({n_bytes} bytes)")


def _encode_bits(payload: bytes, ver: int) -> list[int]:
    tot_cw, ec_len, g1b, g1d, g2b, g2d = _VER_M[ver]
    data_cw = g1b * g1d + g2b * g2d
    cc_bits = 8 if ver <= 9 else 16

    bits: list[int] = []

    def push(val: int, width: int) -> None:
        for k in range(width - 1, -1, -1):
            bits.append((val >> k) & 1)

    push(0b0100, 4)
    push(len(payload), cc_bits)
    for b in payload:
        push(b, 8)
    for _ in range(min(4, data_cw * 8 - len(bits))):
        bits.append(0)
    while len(bits) % 8:
        bits.append(0)
    pad = (0xEC, 0x11)
    pi = 0
    while len(bits) < data_cw * 8:
        push(pad[pi & 1], 8)
        pi += 1

    cw = [sum(bits[i + k] << (7 - k) for k in range(8)) for i in range(0, len(bits), 8)]

    blocks: list[list[int]] = []
    ecs: list[list[int]] = []
    idx = 0
    for count, dlen in ((g1b, g1d), (g2b, g2d)):
        for _ in range(count):
            blk = cw[idx:idx + dlen]
            idx += dlen
            blocks.append(blk)
            ecs.append(_rs_encode(blk, ec_len))

    interleaved: list[int] = []
    for i in range(max(len(b) for b in blocks)):
        for blk in blocks:
            if i < len(blk):
                interleaved.append(blk[i])
    for i in range(ec_len):
        for ec in ecs:
            interleaved.append(ec[i])

    out_bits: list[int] = []
    for byte in interleaved:
        for k in range(7, -1, -1):
            out_bits.append((byte >> k) & 1)
    return out_bits


def _format_bits(mask: int) -> int:
    data = (0b00 << 3) | mask  # EC Level M = 00
    d = data << 10
    gen = 0b10100110111
    for i in range(14, 9, -1):
        if (d >> i) & 1:
            d ^= gen << (i - 10)
    raw = (data << 10) | d
    return raw ^ 0b101010000010010


def _version_bits(ver: int) -> int:
    d = ver << 12
    gen = 0b1111100100101
    for i in range(17, 11, -1):
        if (d >> i) & 1:
            d ^= gen << (i - 12)
    return (ver << 12) | d


def _build_base_matrix(ver: int) -> tuple[list[list[int]], list[list[bool]]]:
    n = 4 * ver + 17
    mat = [[0] * n for _ in range(n)]
    func = [[False] * n for _ in range(n)]

    def set_func(r: int, c: int, val: int) -> None:
        mat[r][c] = val
        func[r][c] = True

    # Finders + 1-module separator
    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < n and 0 <= c < n:
                    if 0 <= dr <= 6 and 0 <= dc <= 6:
                        on_border = dr in (0, 6) or dc in (0, 6)
                        on_center = 2 <= dr <= 4 and 2 <= dc <= 4
                        set_func(r, c, 1 if (on_border or on_center) else 0)
                    else:
                        set_func(r, c, 0)

    # Alignment patterns
    centers = _ALIGN[ver]
    for cr in centers:
        for cc in centers:
            if func[cr][cc]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = 1 if (max(abs(dr), abs(dc)) == 2 or (dr == 0 and dc == 0)) else 0
                    set_func(cr + dr, cc + dc, val)

    # Timing patterns
    for i in range(8, n - 8):
        if not func[6][i]:
            set_func(6, i, 1 - (i % 2))
        if not func[i][6]:
            set_func(i, 6, 1 - (i % 2))

    # Dark module
    set_func(n - 8, 8, 1)

    # Reserve format info cells
    for i in range(9):
        if i != 6:
            func[8][i] = True
            func[i][8] = True
    for i in range(8):
        func[8][n - 1 - i] = True
        if i < 7:
            func[n - 1 - i][8] = True

    # Version info blocks (versions >= 7)
    if ver >= 7:
        vbits = _version_bits(ver)
        idx = 0
        for i in range(6):
            for j in range(3):
                b = (vbits >> idx) & 1
                set_func(i, n - 11 + j, b)
                set_func(n - 11 + j, i, b)
                idx += 1

    return mat, func


def _apply_format(mat: list[list[int]], mask: int) -> None:
    n = len(mat)
    fb = _format_bits(mask)
    # Bit 14 (MSB) .. Bit 0 (LSB)
    c1 = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
          (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    c2 = [(n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
          (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1)]
    for i in range(15):
        b = (fb >> (14 - i)) & 1
        r1, x1 = c1[i]
        r2, x2 = c2[i]
        mat[r1][x1] = b
        mat[r2][x2] = b


def _mask_cond(mask: int, r: int, c: int) -> int:
    if mask == 0:
        return (r + c) % 2 == 0
    if mask == 1:
        return r % 2 == 0
    if mask == 2:
        return c % 3 == 0
    if mask == 3:
        return (r + c) % 3 == 0
    if mask == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    return ((r + c) % 2 + (r * c) % 3) % 2 == 0


def _penalty(mat: list[list[int]]) -> int:
    n = len(mat)
    score = 0

    # N1: runs >= 5
    for line in mat:
        run = 1
        for i in range(1, n):
            if line[i] == line[i - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(n):
        run = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)

    # N2: 2x2 blocks
    for r in range(n - 1):
        row0, row1 = mat[r], mat[r + 1]
        for c in range(n - 1):
            v = row0[c]
            if v == row0[c + 1] == row1[c] == row1[c + 1]:
                score += 3

    # N3: finder-like 1:1:3:1:1 with 4 light modules on either side
    p1 = (1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0)
    p2 = (0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1)
    for r in range(n):
        row = mat[r]
        for c in range(n - 10):
            seg = tuple(row[c:c + 11])
            if seg == p1 or seg == p2:
                score += 40
    for c in range(n):
        for r in range(n - 10):
            seg = tuple(mat[r + k][c] for k in range(11))
            if seg == p1 or seg == p2:
                score += 40

    # N4: dark ratio deviation from 50%
    dark = sum(sum(row) for row in mat)
    pct = (dark * 100) / (n * n)
    k = int(abs(pct - 50) // 5)
    score += k * 10
    return score


class QRCode:
    def __init__(self, data: str | bytes):
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.version = _pick_version(len(raw))
        bits = _encode_bits(raw, self.version)
        base, func = _build_base_matrix(self.version)
        n = len(base)

        # Place data bits in zig-zag order
        bit_idx = 0
        up = True
        col = n - 1
        while col > 0:
            if col == 6:
                col -= 1
            rows = range(n - 1, -1, -1) if up else range(n)
            for r in rows:
                for dc in (0, -1):
                    c = col + dc
                    if not func[r][c]:
                        b = bits[bit_idx] if bit_idx < len(bits) else 0
                        bit_idx += 1
                        base[r][c] = b
            up = not up
            col -= 2

        best_score = 10**18
        best_mat: list[list[int]] = base
        for mask in range(8):
            cand = [list(row) for row in base]
            for r in range(n):
                for c in range(n):
                    if not func[r][c] and _mask_cond(mask, r, c):
                        cand[r][c] ^= 1
            _apply_format(cand, mask)
            sc = _penalty(cand)
            if sc < best_score:
                best_score = sc
                best_mat = cand

        self.matrix = best_mat
        self.size = n

    def to_terminal(self, quiet: int = 2, ansi: bool = True) -> str:
        n = self.size
        w = n + 2 * quiet

        def px(r: int, c: int) -> int:
            rr, cc = r - quiet, c - quiet
            if 0 <= rr < n and 0 <= cc < n:
                return self.matrix[rr][cc]
            return 0  # white quiet zone

        lines: list[str] = []
        prefix = "\033[47;30m" if ansi else ""
        suffix = "\033[0m" if ansi else ""
        for r in range(0, w, 2):
            row_chars: list[str] = []
            for c in range(w):
                top = px(r, c)
                bot = px(r + 1, c) if r + 1 < w else 0
                if top and bot:
                    ch = "█"
                elif top and not bot:
                    ch = "▀"
                elif not top and bot:
                    ch = "▄"
                else:
                    ch = " "
                row_chars.append(ch)
            lines.append(f"{prefix}{''.join(row_chars)}{suffix}")
        return "\n".join(lines)

    def to_svg(self, scale: int = 5, quiet: int = 4) -> str:
        n = self.size
        total = (n + 2 * quiet) * scale
        rects = [
            f'<rect x="{(c + quiet) * scale}" y="{(r + quiet) * scale}" width="{scale}" height="{scale}"/>'
            for r in range(n)
            for c in range(n)
            if self.matrix[r][c]
        ]
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
            f'shape-rendering="crispEdges" width="{total}" height="{total}">'
            f'<rect width="{total}" height="{total}" fill="#ffffff"/>'
            f'<g fill="#000000">{"".join(rects)}</g></svg>'
        )

    def to_png_bytes(self, scale: int = 8, quiet: int = 4) -> bytes:
        n = self.size
        dim = (n + 2 * quiet) * scale

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        raw_rows = bytearray()
        white_row = bytes([255]) * dim
        for r in range(n + 2 * quiet):
            mr = r - quiet
            if 0 <= mr < n:
                line = bytearray()
                m_row = self.matrix[mr]
                white_q = bytes([255]) * (quiet * scale)
                line.extend(white_q)
                blk = bytes([0]) * scale
                wht = bytes([255]) * scale
                for val in m_row:
                    line.extend(blk if val else wht)
                line.extend(white_q)
                row_bytes = bytes(line)
            else:
                row_bytes = white_row
            for _ in range(scale):
                raw_rows.append(0)  # PNG filter type 0
                raw_rows.extend(row_bytes)

        ihdr = struct.pack(">IIBBBBB", dim, dim, 8, 0, 0, 0, 0)  # 8-bit grayscale
        idat = zlib.compress(bytes(raw_rows), level=6)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def decode_matrix(matrix: list[list[int]]) -> bytes:
    """Decode a clean module matrix made by this encoder (EC level M, byte mode) back to the payload bytes.

    Reads the format bits, unmasks, de-interleaves the blocks and checks every block's Reed-Solomon codewords.
    It is an independent check of placement, masking and interleaving for the self-test, not a camera decoder.
    """
    n = len(matrix)
    ver = (n - 17) // 4
    if not (1 <= ver <= 40) or 4 * ver + 17 != n:
        raise ValueError(f"bad matrix size {n}")
    _, func = _build_base_matrix(ver)
    c1 = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
          (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    fb = 0
    for r, c in c1:
        fb = (fb << 1) | (matrix[r][c] & 1)
    mask = None
    for m in range(8):
        if _format_bits(m) == fb:
            mask = m
            break
    if mask is None:
        raise ValueError("format bits do not match EC level M with any mask")
    bits: list[int] = []
    up = True
    col = n - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not func[r][c]:
                    bits.append((matrix[r][c] ^ (1 if _mask_cond(mask, r, c) else 0)) & 1)
        up = not up
        col -= 2
    tot_cw, ec_len, g1b, g1d, g2b, g2d = _VER_M[ver]
    cws = [sum(bits[i + k] << (7 - k) for k in range(8)) for i in range(0, tot_cw * 8, 8)]
    lens = [g1d] * g1b + [g2d] * g2b
    blocks: list[list[int]] = [[] for _ in lens]
    pos = 0
    for i in range(max(lens)):
        for b, ln in enumerate(lens):
            if i < ln:
                blocks[b].append(cws[pos])
                pos += 1
    ecs: list[list[int]] = [[] for _ in lens]
    for _i in range(ec_len):
        for b in range(len(lens)):
            ecs[b].append(cws[pos])
            pos += 1
    for b, blk in enumerate(blocks):
        if _rs_encode(blk, ec_len) != ecs[b]:
            raise ValueError(f"Reed-Solomon mismatch in block {b}")
    data = [x for blk in blocks for x in blk]
    dbits = [(byte >> k) & 1 for byte in data for k in range(7, -1, -1)]

    def take(i: int, w: int) -> int:
        return sum(dbits[i + k] << (w - 1 - k) for k in range(w))

    if take(0, 4) != 0b0100:
        raise ValueError("not byte mode")
    cc_bits = 8 if ver <= 9 else 16
    length = take(4, cc_bits)
    start = 4 + cc_bits
    return bytes(take(start + 8 * i, 8) for i in range(length))


if __name__ == "__main__":
    import sys
    msg = sys.argv[1] if len(sys.argv) > 1 else "MGB1|test-ok"
    q = QRCode(msg)
    print(f"version={q.version} size={q.size}x{q.size}")
    print(q.to_terminal())
