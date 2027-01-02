// Copyright 2026 FastLabs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! x86 / x86_64 SSSE3 and AVX2 Base16 kernels.

#[cfg(target_arch = "x86")]
use core::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as x86_arch;
use core::array;
use core::mem::MaybeUninit;

use x86_arch::__m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::__m256i;
use x86_arch::_mm_add_epi8;
use x86_arch::_mm_adds_epu8;
use x86_arch::_mm_and_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_loadl_epi64;
use x86_arch::_mm_loadu_si128;
use x86_arch::_mm_maddubs_epi16;
use x86_arch::_mm_max_epu8;
use x86_arch::_mm_movemask_epi8;
use x86_arch::_mm_or_si128;
use x86_arch::_mm_packus_epi16;
use x86_arch::_mm_set1_epi8;
use x86_arch::_mm_set1_epi16;
use x86_arch::_mm_setr_epi8;
use x86_arch::_mm_shuffle_epi8;
use x86_arch::_mm_srli_epi16;
use x86_arch::_mm_srli_si128;
use x86_arch::_mm_storel_epi64;
use x86_arch::_mm_storeu_si128;
use x86_arch::_mm_unpackhi_epi8;
use x86_arch::_mm_unpacklo_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_add_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_and_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_castsi256_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_cvtepu8_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_extracti128_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_loadu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_maddubs_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_max_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_mullo_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_or_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_packus_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_permute4x64_epi64;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set_m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_shuffle_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_srli_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_storeu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_testz_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_unpackhi_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_unpacklo_epi8;

use crate::backend::simd::X86Token;
use crate::backend::simd::simd_fn;

#[inline]
pub fn encode<const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    if input.len() < 8 || output.len() < 16 {
        return (0, 0);
    }

    match X86Token::detect() {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        Some(X86Token::Avx2(token)) => encode_avx2::<UPPERCASE>(token, input, output),
        #[cfg(not(target_feature = "avx2"))]
        Some(X86Token::Ssse3(token)) => encode_ssse3::<UPPERCASE>(token, input, output),
        None => (0, 0),
    }
}

#[inline]
pub fn decode<const UPPERCASE: bool, const STRICT_CASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    let pairs = (input.len() / 2).min(output.len());
    // SAFETY: The slices are disjoint, with two readable bytes and one writable byte per pair.
    unsafe {
        decode_pairs::<UPPERCASE, STRICT_CASE>(input.as_ptr(), output.as_mut_ptr().cast(), pairs)
    }
}

#[inline]
pub fn decode_in_place<const UPPERCASE: bool, const STRICT_CASE: bool>(
    buf: &mut [u8],
) -> (usize, usize) {
    let pairs = buf.len() / 2;
    let ptr = buf.as_mut_ptr();
    // SAFETY: Every pair has two bytes, and both pointers share the same start.
    unsafe { decode_pairs::<UPPERCASE, STRICT_CASE>(ptr.cast_const(), ptr, pairs) }
}

/// # Safety
///
/// The buffers must be disjoint or share their start. Each pair requires two readable
/// input bytes and one writable output byte.
#[inline]
unsafe fn decode_pairs<const UPPERCASE: bool, const STRICT_CASE: bool>(
    src: *const u8,
    dst: *mut u8,
    pairs: usize,
) -> (usize, usize) {
    if pairs < 8 {
        return (0, 0);
    }
    let written = match X86Token::detect() {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        // SAFETY: The token confirms AVX2 support. At least eight pairs fit both buffers.
        Some(X86Token::Avx2(_)) => unsafe {
            decode_windows::<UPPERCASE, STRICT_CASE>(src, dst, pairs)
        },
        #[cfg(not(target_feature = "avx2"))]
        // SAFETY: The token confirms SSSE3 support. At least eight pairs fit both buffers.
        Some(X86Token::Ssse3(_)) => unsafe {
            decode_ssse3::<UPPERCASE, STRICT_CASE>(src, dst, pairs)
        },
        None => 0,
    };
    (written * 2, written)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn hex_table_128<const UPPERCASE: bool>() -> __m128i {
    if UPPERCASE {
        _mm_setr_epi8(
            b'0' as i8, b'1' as i8, b'2' as i8, b'3' as i8, b'4' as i8, b'5' as i8, b'6' as i8,
            b'7' as i8, b'8' as i8, b'9' as i8, b'A' as i8, b'B' as i8, b'C' as i8, b'D' as i8,
            b'E' as i8, b'F' as i8,
        )
    } else {
        _mm_setr_epi8(
            b'0' as i8, b'1' as i8, b'2' as i8, b'3' as i8, b'4' as i8, b'5' as i8, b'6' as i8,
            b'7' as i8, b'8' as i8, b'9' as i8, b'a' as i8, b'b' as i8, b'c' as i8, b'd' as i8,
            b'e' as i8, b'f' as i8,
        )
    }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn encode_chunk_16(v: __m128i, hex_tbl: __m128i, mask_0f: __m128i) -> (__m128i, __m128i) {
    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
    let lo = _mm_and_si128(v, mask_0f);
    let hi_ascii = _mm_shuffle_epi8(hex_tbl, hi);
    let lo_ascii = _mm_shuffle_epi8(hex_tbl, lo);
    (
        _mm_unpacklo_epi8(hi_ascii, lo_ascii),
        _mm_unpackhi_epi8(hi_ascii, lo_ascii),
    )
}

simd_fn! {
    #[cfg(not(target_feature = "avx2"))]
    fn encode_ssse3<const UPPERCASE: bool>(
        _token: Ssse3Token,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (usize, usize) {
        let hex_tbl = hex_table_128::<UPPERCASE>();
        let mask_0f = _mm_set1_epi8(0x0f);
        let (blocks, _) = input.as_chunks::<16>();
        let (outputs, _) = output.as_chunks_mut::<32>();
        let blocks = blocks.iter().zip(outputs);
        let chunks = blocks.len();
        for (block, out) in blocks {
            // SAFETY: The input array contains sixteen bytes.
            let v = unsafe { _mm_loadu_si128(block.as_ptr().cast()) };
            let (lo, hi) = encode_chunk_16(v, hex_tbl, mask_0f);
            // SAFETY: The output array contains two sixteen-byte halves.
            unsafe {
                _mm_storeu_si128(out.as_mut_ptr().cast(), lo);
                _mm_storeu_si128(out[16..].as_mut_ptr().cast(), hi);
            }
        }
        (chunks * 16, chunks * 32)
    }
}

simd_fn! {
    #[cfg(any(feature = "std", target_feature = "avx2"))]
    fn encode_avx2<const UPPERCASE: bool>(
        _token: Avx2Token,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (usize, usize) {
        let n = input.len().min(output.len() / 2);
        let hex_128 = hex_table_128::<UPPERCASE>();
        let hex_tbl = _mm256_set_m128i(hex_128, hex_128);
        if n < 16 {
            if n < 8 {
                return (0, 0);
            }
            let mut eight = |i: usize| {
                let block = &input[i..i + 8];
                let out = &mut output[2 * i..2 * i + 16];
                // SAFETY: The slice contains exactly eight input bytes.
                let v = unsafe { _mm_loadl_epi64(block.as_ptr().cast()) };
                let (ascii, _) = encode_chunk_16(v, hex_128, _mm_set1_epi8(15));
                // SAFETY: The slice contains exactly sixteen output bytes.
                unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), ascii) };
            };
            eight(0);
            if n > 8 {
                eight(n - 8);
            }
            return (n, n * 2);
        }

        // Leave one to 32 bytes for the final windows. Repeated input bytes produce
        // identical output where the windows overlap.
        let mask_0f = _mm256_set1_epi8(0x0f);
        let blocks = (n - 1) / 32;
        let src = input.as_ptr();
        let dst = output.as_mut_ptr();
        for i in 0..blocks {
            // SAFETY: Each block contains 32 bytes within the first n input bytes.
            let v = unsafe { _mm256_loadu_si256(src.add(i * 32).cast()) };
            let v = _mm256_permute4x64_epi64::<0xd8>(v);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let lo = _mm256_and_si256(v, mask_0f);
            let hi_ascii = _mm256_shuffle_epi8(hex_tbl, hi);
            let lo_ascii = _mm256_shuffle_epi8(hex_tbl, lo);
            let out0 = _mm256_unpacklo_epi8(hi_ascii, lo_ascii);
            let out1 = _mm256_unpackhi_epi8(hi_ascii, lo_ascii);
            // SAFETY: Every complete block has 64 output bytes within 2 * n.
            unsafe {
                _mm256_storeu_si256(dst.add(i * 64).cast(), out0);
                _mm256_storeu_si256(dst.add(i * 64 + 32).cast(), out1);
            }
        }

        let sixteen = |i: usize| {
            debug_assert!(i <= n - 16);
            // SAFETY: Both windows lie within the first n bytes.
            let v = unsafe { _mm_loadu_si128(src.add(i).cast()) };
            let wide = _mm256_cvtepu8_epi16(v);
            // Shift the two nibbles into the low bits of consecutive shuffle indices.
            let index = _mm256_srli_epi16::<4>(_mm256_mullo_epi16(wide, _mm256_set1_epi16(0x1001)));
            let ascii = _mm256_shuffle_epi8(hex_tbl, index);
            // SAFETY: The window ends at or before n, which bounds the store by 2 * n.
            unsafe { _mm256_storeu_si256(dst.add(2 * i).cast(), ascii) };
        };
        let done = blocks * 32;
        if n - done > 16 {
            sixteen(done);
        }
        sixteen(n - 16);
        (n, n * 2)
    }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_offsets<const UPPERCASE: bool, const STRICT_CASE: bool>() -> __m128i {
    if STRICT_CASE {
        // Digits share slot 9. Letters use slots 1 through 6.
        let letter = if UPPERCASE { -55 } else { -87 };
        _mm_setr_epi8(
            0, letter, letter, letter, letter, letter, letter, 0, 0, -48, 0, 0, 0, 0, 0, 0,
        )
    } else {
        // After folding case and adding the selected offset, only ASCII hex digits
        // have values in 0..=15. The other offsets keep invalid bytes out of range.
        _mm_setr_epi8(
            -48, -48, -59, -60, -61, -13, -63, -64, -49, -87, -87, -87, -87, -87, -87, -56,
        )
    }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_nibbles_128<const UPPERCASE: bool, const STRICT_CASE: bool>(v: __m128i) -> __m128i {
    let offsets = decode_offsets::<UPPERCASE, STRICT_CASE>();
    let (bytes, key) = if STRICT_CASE {
        (v, _mm_max_epu8(v, _mm_set1_epi8(b'9' as i8)))
    } else {
        // Derive the key before folding to distinguish control bytes from digits.
        let key = _mm_max_epu8(_mm_add_epi8(v, _mm_set1_epi8(-40)), _mm_set1_epi8(16));
        (_mm_or_si128(v, _mm_set1_epi8(32)), key)
    };
    _mm_add_epi8(bytes, _mm_shuffle_epi8(offsets, key))
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_chunk_32<const UPPERCASE: bool, const STRICT_CASE: bool>(
    in0: __m128i,
    in1: __m128i,
) -> Option<__m128i> {
    let nib0 = decode_nibbles_128::<UPPERCASE, STRICT_CASE>(in0);
    let nib1 = decode_nibbles_128::<UPPERCASE, STRICT_CASE>(in1);
    // Biasing by 127 - 15 sets the sign bit exactly when either nibble is invalid.
    let err = _mm_adds_epu8(_mm_or_si128(nib0, nib1), _mm_set1_epi8(112));
    if _mm_movemask_epi8(err) != 0 {
        return None;
    }

    Some(pack_128(nib0, nib1))
}

#[inline]
#[target_feature(enable = "ssse3")]
fn pack_128(a: __m128i, b: __m128i) -> __m128i {
    let mul = _mm_set1_epi16(0x0110);
    _mm_packus_epi16(_mm_maddubs_epi16(a, mul), _mm_maddubs_epi16(b, mul))
}

/// # Safety
///
/// Requires SSSE3, at least eight pairs and at most sixteen undecoded pairs.
/// The buffers must be disjoint or share their start. Each pair needs two readable
/// bytes and one writable byte. Prior writes must end before either input window.
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_tail<const UPPERCASE: bool, const STRICT_CASE: bool>(
    src: *const u8,
    dst: *mut u8,
    pairs: usize,
    done: usize,
) -> usize {
    debug_assert!(pairs >= 8 && done <= pairs && pairs - done <= 16);
    let last = pairs - 8;
    let first = done.min(last);
    debug_assert!(first * 2 >= done);
    // SAFETY: Both windows start at or before the last eight complete pairs.
    let (a, b) = unsafe {
        (
            _mm_loadu_si128(src.add(2 * first).cast()),
            _mm_loadu_si128(src.add(2 * last).cast()),
        )
    };
    let Some(value) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(a, b) else {
        return done;
    };
    // SAFETY: Both eight-byte stores fit. All input is loaded and overlapping bytes agree.
    unsafe {
        _mm_storel_epi64(dst.add(first).cast(), value);
        _mm_storel_epi64(dst.add(last).cast(), _mm_srli_si128::<8>(value));
    }
    pairs
}

/// # Safety
///
/// Requires SSSE3 and at least eight pairs. The buffers may share a start or be
/// disjoint, with two readable bytes and one writable byte per pair.
#[cfg(not(target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_ssse3<const UPPERCASE: bool, const STRICT_CASE: bool>(
    src: *const u8,
    dst: *mut u8,
    pairs: usize,
) -> usize {
    const WIDTH: usize = 4;
    let chunks = pairs / 16;
    let load = |i: usize| {
        debug_assert!(i < chunks);
        // SAFETY: Each complete chunk has two readable 16-byte halves.
        unsafe {
            let ptr = src.add(i * 32);
            (
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(16).cast()),
            )
        }
    };
    let decode_one = |i| {
        let (a, b) = load(i);
        let Some(value) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(a, b) else {
            return false;
        };
        // SAFETY: Chunk i has 16 writable bytes and both halves have been loaded.
        unsafe { _mm_storeu_si128(dst.add(i * 16).cast(), value) };
        true
    };

    // Reject an invalid prefix before loading a batch.
    if chunks > 0 && !decode_one(0) {
        return 0;
    }
    let mut done = chunks.min(1);
    while chunks - done >= WIDTH {
        let lanes: [(__m128i, __m128i); WIDTH] = array::from_fn(|i| {
            let (a, b) = load(done + i);
            (
                decode_nibbles_128::<UPPERCASE, STRICT_CASE>(a),
                decode_nibbles_128::<UPPERCASE, STRICT_CASE>(b),
            )
        });
        let bits = lanes
            .iter()
            .map(|&(a, b)| _mm_or_si128(a, b))
            .reduce(|a, b| _mm_or_si128(a, b))
            .expect("a batch contains at least one vector");
        if _mm_movemask_epi8(_mm_adds_epu8(bits, _mm_set1_epi8(112))) != 0 {
            break;
        }
        for (i, (a, b)) in lanes.into_iter().enumerate() {
            let data = pack_128(a, b);
            // SAFETY: The full batch was loaded and each chunk has 16 writable bytes.
            unsafe { _mm_storeu_si128(dst.add((done + i) * 16).cast(), data) };
        }
        done += WIDTH;
    }
    // A failed batch has not been stored. Stop at its first invalid chunk.
    for i in done..chunks {
        if !decode_one(i) {
            return i * 16;
        }
    }
    if pairs.is_multiple_of(16) {
        return pairs;
    }
    // SAFETY: Fewer than 16 pairs remain. For each complete chunk, prior stores
    // end at 16 * chunks, at or before the last window's input at 2 * (pairs - 8).
    unsafe { decode_tail::<UPPERCASE, STRICT_CASE>(src, dst, pairs, chunks * 16) }
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn decode_nibbles_256<const UPPERCASE: bool, const STRICT_CASE: bool>(v: __m256i) -> __m256i {
    let offsets = decode_offsets::<UPPERCASE, STRICT_CASE>();
    let (bytes, key) = if STRICT_CASE {
        (v, _mm256_max_epu8(v, _mm256_set1_epi8(b'9' as i8)))
    } else {
        let key = _mm256_max_epu8(
            _mm256_add_epi8(v, _mm256_set1_epi8(-40)),
            _mm256_set1_epi8(16),
        );
        (_mm256_or_si256(v, _mm256_set1_epi8(32)), key)
    };
    let table = _mm256_set_m128i(offsets, offsets);
    _mm256_add_epi8(bytes, _mm256_shuffle_epi8(table, key))
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn decode_chunk_64<const UPPERCASE: bool, const STRICT_CASE: bool>(
    in0: __m256i,
    in1: __m256i,
) -> Option<__m256i> {
    let nib0 = decode_nibbles_256::<UPPERCASE, STRICT_CASE>(in0);
    let nib1 = decode_nibbles_256::<UPPERCASE, STRICT_CASE>(in1);
    if _mm256_testz_si256(_mm256_or_si256(nib0, nib1), _mm256_set1_epi8(-16)) == 0 {
        return None;
    }

    Some(pack_256(nib0, nib1))
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn pack_256(a: __m256i, b: __m256i) -> __m256i {
    let mul = _mm256_set1_epi16(0x0110);
    let first = _mm256_maddubs_epi16(a, mul);
    let last = _mm256_maddubs_epi16(b, mul);
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(first, last))
}

/// Returns the number of complete 32-byte input blocks decoded.
///
/// # Safety
///
/// Requires AVX2, `chunks_32 * 32` readable bytes and `chunks_32 * 16` writable bytes.
/// The buffers must be disjoint or share their start. Each step loads all its input before
/// writing half as many bytes, so in-place writes never reach unread bytes.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2<const UPPERCASE: bool, const STRICT_CASE: bool>(
    src: *const u8,
    dst: *mut u8,
    chunks_32: usize,
) -> usize {
    const WIDTH: usize = 5;
    let chunks = chunks_32 / 2;
    let load = |i: usize| {
        debug_assert!(i < chunks);
        // SAFETY: Each complete chunk has two readable 32-byte halves.
        unsafe {
            let ptr = src.add(i * 64);
            (
                _mm256_loadu_si256(ptr.cast()),
                _mm256_loadu_si256(ptr.add(32).cast()),
            )
        }
    };
    let decode_one = |i| {
        let (a, b) = load(i);
        let Some(value) = decode_chunk_64::<UPPERCASE, STRICT_CASE>(a, b) else {
            return false;
        };
        // SAFETY: Chunk i has 32 writable bytes and both halves have been loaded.
        unsafe { _mm256_storeu_si256(dst.add(i * 32).cast(), value) };
        true
    };

    // Reject an invalid prefix before loading a batch.
    if chunks > 0 && !decode_one(0) {
        return 0;
    }
    let mut done = chunks.min(1);
    while chunks - done >= WIDTH {
        let nibs: [(__m256i, __m256i); WIDTH] = array::from_fn(|i| {
            let (left, right) = load(done + i);
            (
                decode_nibbles_256::<UPPERCASE, STRICT_CASE>(left),
                decode_nibbles_256::<UPPERCASE, STRICT_CASE>(right),
            )
        });
        let bits = nibs
            .iter()
            .map(|&(a, b)| _mm256_or_si256(a, b))
            .reduce(|a, b| _mm256_or_si256(a, b))
            .expect("a batch contains at least one vector");
        if _mm256_testz_si256(bits, _mm256_set1_epi8(-16)) == 0 {
            break;
        }
        for (i, (left, right)) in nibs.into_iter().enumerate() {
            let value = pack_256(left, right);
            // SAFETY: The full batch was loaded and each chunk has 32 writable bytes.
            unsafe { _mm256_storeu_si256(dst.add((done + i) * 32).cast(), value) };
        }
        done += WIDTH;
    }
    // A failed batch has not been stored. Stop at its first invalid chunk.
    for i in done..chunks {
        if !decode_one(i) {
            return i * 2;
        }
    }

    if !chunks_32.is_multiple_of(2) {
        // SAFETY: One 32-byte input block remains.
        let v = unsafe { _mm256_loadu_si256(src.add(chunks * 64).cast()) };
        let n = decode_nibbles_256::<UPPERCASE, STRICT_CASE>(v);
        if _mm256_testz_si256(n, _mm256_set1_epi8(-16)) == 0 {
            return chunks * 2;
        }
        let pairs = _mm256_maddubs_epi16(n, _mm256_set1_epi16(0x0110));
        let packed = _mm_packus_epi16(
            _mm256_castsi256_si128(pairs),
            _mm256_extracti128_si256::<1>(pairs),
        );
        // SAFETY: The input was loaded and the last 16 output bytes fit.
        unsafe { _mm_storeu_si128(dst.add(chunks * 32).cast(), packed) };
    }
    chunks_32
}

/// # Safety
/// Requires AVX2, at least eight pairs, 2 * pairs readable bytes and pairs writable bytes. Buffers
/// may be disjoint or share their starting address.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_windows<const UPPERCASE: bool, const STRICT_CASE: bool>(
    src: *const u8,
    dst: *mut u8,
    pairs: usize,
) -> usize {
    if pairs <= 16 {
        // SAFETY: There are 8 to 16 pairs. AVX2 implies SSSE3.
        return unsafe { decode_tail::<UPPERCASE, STRICT_CASE>(src, dst, pairs, 0) };
    }
    if pairs <= 32 {
        let last = pairs - 16;
        // SAFETY: Both 16-pair windows lie in the remaining 16..=32 pairs.
        // Read all input before writing, including for the in-place path.
        let (lo, hi) = unsafe {
            (
                _mm256_loadu_si256(src.cast()),
                _mm256_loadu_si256(src.add(last * 2).cast()),
            )
        };
        let Some(value) = decode_chunk_64::<UPPERCASE, STRICT_CASE>(lo, hi) else {
            return 0;
        };
        // SAFETY: Each 16-byte output fits. The overlap contains identical pairs.
        unsafe {
            _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(value));
            _mm_storeu_si128(dst.add(last).cast(), _mm256_extracti128_si256::<1>(value));
        }
        return pairs;
    }
    if pairs <= 64 {
        let last = pairs - 32;
        let load = |index: usize| {
            debug_assert!(index <= last);
            // SAFETY: The caller provides 32 complete pairs from this position.
            let (a, b) = unsafe {
                (
                    _mm256_loadu_si256(src.add(2 * index).cast()),
                    _mm256_loadu_si256(src.add(2 * index + 32).cast()),
                )
            };
            decode_chunk_64::<UPPERCASE, STRICT_CASE>(a, b)
        };
        let Some(left) = load(0) else {
            return 0;
        };
        let Some(right) = load(last) else {
            return 0;
        };
        // SAFETY: Both 32-byte stores are within the output, agree where
        // they overlap and execute after all loads in the in-place case.
        unsafe {
            _mm256_storeu_si256(dst.cast(), left);
            _mm256_storeu_si256(dst.add(last).cast(), right);
        }
        return pairs;
    }
    let chunks = pairs / 16;
    // SAFETY: All complete blocks fit in both buffers.
    let done = unsafe { decode_avx2::<UPPERCASE, STRICT_CASE>(src, dst, chunks) };
    if done != chunks || pairs % 16 < 2 {
        return done * 16;
    }
    // SAFETY: After complete blocks, at most 15 pairs remain. The final eight-pair
    // window starts at input byte 2*(pairs-8), at or beyond all prior stores.
    unsafe { decode_tail::<UPPERCASE, STRICT_CASE>(src, dst, pairs, done * 16) }
}
