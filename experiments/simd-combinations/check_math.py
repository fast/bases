"""Check finite domains, block bounds, and bit placement for the SIMD experiments."""


def signed_byte(value):
    return (value ^ 0x80) - 0x80


def saturating_i8(value):
    return max(-128, min(127, value)) & 0xff


def check_base32_arithmetic():
    for strict, upper in [(True, True), (True, False), (False, True)]:
        alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
        if not upper:
            alphabet = alphabet.lower()
        accepted = {ch: rank for rank, ch in enumerate(alphabet)}
        if not strict:
            accepted.update((ch, rank) for rank, ch in enumerate(alphabet.lower()))
        for byte in range(256):
            digit = min(255, saturating_i8(signed_byte(byte) - ord("2")) + 26)
            letter = byte if strict else byte | 0x20
            bias = 37 if strict and upper else 5
            letter = saturating_i8(signed_byte((letter + bias) & 0xff) - 102)
            rank = min(letter, digit)
            valid = not (min(rank + 96, 255) & 0x80)
            assert valid == (byte in accepted), (strict, upper, byte)
            if valid:
                assert rank == accepted[byte]


def check_base32_mapping():
    for letter in (ord("A"), ord("a")):
        standard = bytes(range(letter, letter + 26)) + b"234567"
        extended = b"0123456789" + bytes(range(letter, letter + 22))
        for index in range(32):
            got = index + (letter if max(index - 25, 0) == 0 else ord("2") - 26)
            assert got == standard[index]
            got = index + (letter - 10 if max(10 - index, 0) == 0 else ord("0"))
            assert got == extended[index]


def check_strict_base32hex():
    for letter in (ord("A"), ord("a")):
        alphabet = b"0123456789" + bytes(range(letter, letter + 22))
        accepted = {byte: rank for rank, byte in enumerate(alphabet)}
        correction = [10 - letter] + [-ord("0")] * 10 + [-128] * 5
        for byte in range(256):
            shifted = (byte - letter) % 256
            key = max(0, shifted - (191 - letter))
            delta = 0 if key & 128 else correction[key & 15]
            rank = (byte + delta) % 256
            assert (rank if rank < 32 else None) == accepted.get(byte), (letter, byte, rank)
            assert bool(rank & 0xe0) == bool(min(rank + 96, 255) & 0x80)


def check_decode_stores():
    # The next full output block always covers the overlap. Only the last
    # full block needs a spare-capacity check.
    for block, overlap, half in [(20, 6, 10), (24, 4, 12)]:
        for chunks in range(65):
            for tail in (0, 1):
                for extra in range(33):
                    spare = tail * half + extra
                    capacity = chunks * block + spare
                    wide = chunks - int(chunks != 0 and spare < overlap)
                    expected = min(max(0, capacity - overlap) // block, chunks)
                    assert wide == expected
                    if tail:
                        assert (spare >= 16) == (chunks * block + 16 <= capacity)


def check_multipliers():
    for word in range(1 << 16):
        for mask, factor in [(0xf800, 0x20), (0x3e00, 0x80), (0x0f80, 0x200), (0x03e0, 0x800)]:
            masked = word & mask
            assert ((masked * factor) >> 16) == ((masked * (factor + 1)) >> 16)
        for mask, factor in [(0xfc00, 0x40), (0x0fc0, 0x400)]:
            masked = word & mask
            signed = (masked ^ 0x8000) - 0x8000
            rounded = ((signed * (factor // 2) + (1 << 14)) >> 15) & 0x3f
            assert rounded == ((masked * factor) >> 16)
        masked = word & 0x03f0
        assert (masked * 0x1010) & 0xffff == (masked * 0x0010) & 0xffff


def check_overlap():
    shuffle = (1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8)
    # The two 16-byte loads start at offsets 0 and 4. The upper lane
    # skips six bytes. A single 32-byte load starts six bytes earlier.
    edge = list(shuffle) + [4 + 6 + index for index in shuffle]
    middle = [-6 + 6 + index for index in shuffle] + [-6 + 16 + index for index in shuffle]
    assert edge == middle == list(shuffle) + [10 + index for index in shuffle]
    for groups in range(2, 129):
        width = 2 if groups < 4 else 4
        blocks, tail = divmod(groups, width)
        starts = list(range(0, blocks * width, width))
        if tail:
            starts.append(groups - width)
        covered = set()
        for start in starts:
            if width == 4 and 0 < start < (blocks - 1) * width:
                load = start * 5 - 6
                assert 0 <= load and load + 32 <= groups * 5
            assert (start + width) * 5 <= groups * 5
            assert (start + width) * 8 <= groups * 8
            covered.update(range(start, start + width))
        assert covered == set(range(groups))


def check_packing():
    # The 20-bit halves are formed from disjoint 10-bit terms. The final OR
    # combines disjoint bits, so the basis vectors cover every 40-bit value.
    for wire in [0, (1 << 40) - 1, *(1 << bit for bit in range(40))]:
        first, second = wire >> 20, wire & ((1 << 20) - 1)
        lanes = first << 4 | second << 32
        merged = (lanes | lanes >> 48).to_bytes(8, "little")
        assert bytes(merged[i] for i in (2, 1, 0, 5, 4)) == wire.to_bytes(5, "big")


if __name__ == "__main__":
    check_base32_arithmetic()
    check_base32_mapping()
    check_strict_base32hex()
    check_decode_stores()
    check_multipliers()
    check_overlap()
    check_packing()
    print("SIMD arithmetic, mappings, and block geometry checked")
