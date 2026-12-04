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
use core::mem::MaybeUninit;
#[cfg(all(not(target_feature = "avx2"), feature = "std"))]
use std::arch::is_x86_feature_detected;

use x86_arch::__m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::__m256i;
use x86_arch::_mm_add_epi8;
use x86_arch::_mm_adds_epu8;
use x86_arch::_mm_and_si128;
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
use x86_arch::_mm_storeu_si128;
use x86_arch::_mm_unpackhi_epi8;
use x86_arch::_mm_unpacklo_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_add_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_and_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_loadu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_maddubs_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_max_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_or_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_packus_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_permute2x128_si256;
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

#[inline]
pub fn encode<const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    if input.len() < 16 || output.len() < 32 {
        return (0, 0);
    }

    #[cfg(target_feature = "avx2")]
    {
        // SAFETY: `target_feature = "avx2"` is enabled at compile time.
        unsafe { encode_avx2::<UPPERCASE>(input, output) }
    }

    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature detection confirmed AVX2 support.
            unsafe { encode_avx2::<UPPERCASE>(input, output) }
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime feature detection confirmed SSSE3 support.
            unsafe { encode_ssse3::<UPPERCASE>(input, output) }
        } else {
            let _ = (input, output);
            (0, 0)
        }
    }

    #[cfg(all(
        not(target_feature = "avx2"),
        not(feature = "std"),
        target_feature = "ssse3"
    ))]
    {
        // SAFETY: `target_feature = "ssse3"` is enabled at compile time.
        unsafe { encode_ssse3::<UPPERCASE>(input, output) }
    }
}

#[inline]
pub fn decode<const UPPERCASE: bool, const STRICT_CASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    let chunks_32 = (input.len() / 32).min(output.len() / 16);
    if chunks_32 == 0 {
        return (0, 0);
    }

    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr().cast::<u8>();
    let done_32 = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time and `chunks_32` is
            // bounded by `input` and `output`.
            unsafe { decode_avx2::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, chunks_32) }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support and `chunks_32` is
                // bounded by `input` and `output`.
                unsafe { decode_avx2::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, chunks_32) }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support and `chunks_32` is
                // bounded by `input` and `output`.
                unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, chunks_32) }
            } else {
                let _ = (in_ptr, out_ptr);
                0
            }
        }

        #[cfg(all(
            not(target_feature = "avx2"),
            not(feature = "std"),
            target_feature = "ssse3"
        ))]
        {
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time and `chunks_32` is
            // bounded by `input` and `output`.
            unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, chunks_32) }
        }
    };

    (done_32 * 32, done_32 * 16)
}

#[inline]
pub fn decode_in_place<const UPPERCASE: bool, const STRICT_CASE: bool>(
    buf: &mut [u8],
) -> (usize, usize) {
    let chunks_32 = buf.len() / 32;
    if chunks_32 == 0 {
        return (0, 0);
    }

    let ptr = buf.as_mut_ptr();
    let in_ptr = ptr.cast_const();
    let done_32 = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time, `chunks_32 * 32 <=
            // buf.len()`, and each step loads its full input before writing half as many bytes.
            unsafe { decode_avx2::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, chunks_32) }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support, `chunks_32 * 32 <=
                // buf.len()`, and each step loads its full input before writing half as many bytes.
                unsafe { decode_avx2::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, chunks_32) }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support, `chunks_32 * 32 <=
                // buf.len()`, and each step loads its full input before writing half as many bytes.
                unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, chunks_32) }
            } else {
                let _ = (in_ptr, ptr);
                0
            }
        }

        #[cfg(all(
            not(target_feature = "avx2"),
            not(feature = "std"),
            target_feature = "ssse3"
        ))]
        {
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time, `chunks_32 * 32 <=
            // buf.len()`, and each step loads its full input before writing half as many bytes.
            unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, chunks_32) }
        }
    };

    (done_32 * 32, done_32 * 16)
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

#[cfg(not(target_feature = "avx2"))]
#[target_feature(enable = "ssse3")]
fn encode_ssse3<const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    let chunks = (input.len() / 16).min(output.len() / 32);
    if chunks == 0 {
        return (0, 0);
    }

    let mut in_ptr = input.as_ptr();
    let mut out_ptr = output.as_mut_ptr().cast::<u8>();
    let hex_tbl = hex_table_128::<UPPERCASE>();
    let mask_0f = _mm_set1_epi8(0x0f);
    for _ in 0..chunks {
        // SAFETY: `chunks * 16 <= input.len()`, so `in_ptr` is valid for 16 readable bytes.
        let v = unsafe { _mm_loadu_si128(in_ptr.cast()) };
        let (out0, out1) = encode_chunk_16(v, hex_tbl, mask_0f);
        // SAFETY: `chunks * 32 <= output.len()`, so `out_ptr` is valid for 32 writes and
        // advancing both pointers stays in bounds.
        unsafe {
            _mm_storeu_si128(out_ptr.cast(), out0);
            _mm_storeu_si128(out_ptr.add(16).cast(), out1);
            in_ptr = in_ptr.add(16);
            out_ptr = out_ptr.add(32);
        }
    }
    (chunks * 16, chunks * 32)
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
fn encode_avx2<const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    let chunks = (input.len() / 32).min(output.len() / 64);
    let mut input_index = chunks * 32;
    let mut output_index = chunks * 64;

    let hex_128 = hex_table_128::<UPPERCASE>();
    if chunks > 0 {
        let hex_tbl = _mm256_set_m128i(hex_128, hex_128);
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut in_ptr = input.as_ptr();
        let mut out_ptr = output.as_mut_ptr().cast::<u8>();
        for _ in 0..chunks {
            // SAFETY: `chunks * 32 <= input.len()`, so `in_ptr` is valid for 32 reads.
            let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let lo = _mm256_and_si256(v, mask_0f);
            let hi_ascii = _mm256_shuffle_epi8(hex_tbl, hi);
            let lo_ascii = _mm256_shuffle_epi8(hex_tbl, lo);
            let unp_lo = _mm256_unpacklo_epi8(hi_ascii, lo_ascii);
            let unp_hi = _mm256_unpackhi_epi8(hi_ascii, lo_ascii);
            let out0 = _mm256_permute2x128_si256::<0x20>(unp_lo, unp_hi);
            let out1 = _mm256_permute2x128_si256::<0x31>(unp_lo, unp_hi);
            // SAFETY: `chunks * 64 <= output.len()`, so `out_ptr` is valid for 64 writes and
            // advancing both pointers stays in bounds.
            unsafe {
                _mm256_storeu_si256(out_ptr.cast(), out0);
                _mm256_storeu_si256(out_ptr.add(32).cast(), out1);
                in_ptr = in_ptr.add(32);
                out_ptr = out_ptr.add(64);
            }
        }
    }
    if input_index + 16 <= input.len() && output_index + 32 <= output.len() {
        // SAFETY: The guard above ensures `input_index + 16 <= input.len()`.
        let v = unsafe { _mm_loadu_si128(input.as_ptr().add(input_index).cast()) };
        let (out0, out1) = encode_chunk_16(v, hex_128, _mm_set1_epi8(0x0f));
        // SAFETY: The guard above ensures `output_index + 32 <= output.len()`.
        unsafe {
            let out_ptr = output.as_mut_ptr().cast::<u8>().add(output_index);
            _mm_storeu_si128(out_ptr.cast(), out0);
            _mm_storeu_si128(out_ptr.add(16).cast(), out1);
        }
        input_index += 16;
        output_index += 32;
    }
    (input_index, output_index)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_nibbles_128<const UPPERCASE: bool, const STRICT_CASE: bool>(v: __m128i) -> __m128i {
    if STRICT_CASE {
        // All valid digits share slot 9. The letters occupy slots 1..=6.
        // PSHUFB inserts zero for non-ASCII bytes. The result is at most
        // 15 only when the input is a digit or a letter of the chosen case.
        let letter = if UPPERCASE { -55 } else { -87 };
        let offset = _mm_setr_epi8(
            0, letter, letter, letter, letter, letter, letter, 0, 0, -48, 0, 0, 0, 0, 0, 0,
        );
        let key = _mm_max_epu8(v, _mm_set1_epi8(b'9' as i8));
        return _mm_add_epi8(v, _mm_shuffle_epi8(offset, key));
    }
    let upper = if !STRICT_CASE || UPPERCASE { 10 } else { 64 };
    let lower = if !STRICT_CASE || !UPPERCASE { 10 } else { 64 };
    // Adding 15 puts '0' at 0x3f, '1'..'9' at 0x40..0x48, and each letter range
    // at the start of its own high-nibble row. Every invalid sum is above 15.
    let high = _mm_setr_epi8(
        64, 64, 64, -128, 1, upper, 64, lower, 64, 64, 64, 64, 64, 64, 64, 64,
    );
    let low = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 64, 64, 64, 64, 64, 64, -128);
    let biased = _mm_add_epi8(v, _mm_set1_epi8(15));
    let row = _mm_and_si128(_mm_srli_epi16::<4>(biased), _mm_set1_epi8(15));
    _mm_add_epi8(_mm_shuffle_epi8(high, row), _mm_shuffle_epi8(low, biased))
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

    let mul_0110 = _mm_set1_epi16(0x0110);
    let pair0 = _mm_maddubs_epi16(nib0, mul_0110);
    let pair1 = _mm_maddubs_epi16(nib1, mul_0110);
    Some(_mm_packus_epi16(pair0, pair1))
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks * 32` reads, `out_ptr` is valid for
/// `chunks * 16` writes, and SSSE3 is enabled. `out_ptr` must either not overlap `in_ptr` or equal
/// `in_ptr` (each iteration loads 32 input bytes before writing 16 output bytes, so `out_ptr` never
/// overtakes unread input).
#[cfg(not(target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_ssse3<const UPPERCASE: bool, const STRICT_CASE: bool>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    chunks: usize,
) -> usize {
    let mut done = 0;
    while done < chunks {
        // SAFETY: `done < chunks` guarantees 32 readable bytes at `in_ptr`.
        let (in0, in1) = unsafe {
            (
                _mm_loadu_si128(in_ptr.cast()),
                _mm_loadu_si128(in_ptr.add(16).cast()),
            )
        };
        let Some(packed) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(in0, in1) else {
            break;
        };
        // SAFETY: `done < chunks` guarantees 16 writable bytes at `out_ptr`, in-place writes lag
        // behind `in_ptr`, and advancing `in_ptr`/`out_ptr` by 32 and 16 bytes stays within both
        // buffers.
        unsafe {
            _mm_storeu_si128(out_ptr.cast(), packed);
            in_ptr = in_ptr.add(32);
            out_ptr = out_ptr.add(16);
        }
        done += 1;
    }
    done
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn decode_nibbles_256<const UPPERCASE: bool, const STRICT_CASE: bool>(v: __m256i) -> __m256i {
    if STRICT_CASE {
        // All valid digits share slot 9. The letters occupy slots 1..=6.
        // PSHUFB inserts zero for non-ASCII bytes. The result is at most
        // 15 only when the input is a digit or a letter of the chosen case.
        let letter = if UPPERCASE { -55 } else { -87 };
        let offset = _mm_setr_epi8(
            0, letter, letter, letter, letter, letter, letter, 0, 0, -48, 0, 0, 0, 0, 0, 0,
        );
        let key = _mm256_max_epu8(v, _mm256_set1_epi8(b'9' as i8));
        return _mm256_add_epi8(
            v,
            _mm256_shuffle_epi8(_mm256_set_m128i(offset, offset), key),
        );
    }
    let upper = if !STRICT_CASE || UPPERCASE { 10 } else { 64 };
    let lower = if !STRICT_CASE || !UPPERCASE { 10 } else { 64 };
    // Adding 15 puts '0' at 0x3f, '1'..'9' at 0x40..0x48, and each letter range
    // at the start of its own high-nibble row. Every invalid sum is above 15.
    let high = _mm_setr_epi8(
        64, 64, 64, -128, 1, upper, 64, lower, 64, 64, 64, 64, 64, 64, 64, 64,
    );
    let low = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 64, 64, 64, 64, 64, 64, -128);
    let biased = _mm256_add_epi8(v, _mm256_set1_epi8(15));
    let row = _mm256_and_si256(_mm256_srli_epi16::<4>(biased), _mm256_set1_epi8(15));
    _mm256_add_epi8(
        _mm256_shuffle_epi8(_mm256_set_m128i(high, high), row),
        _mm256_shuffle_epi8(_mm256_set_m128i(low, low), biased),
    )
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

    let mul_0110 = _mm256_set1_epi16(0x0110);
    let pair0 = _mm256_maddubs_epi16(nib0, mul_0110);
    let pair1 = _mm256_maddubs_epi16(nib1, mul_0110);
    let packed = _mm256_packus_epi16(pair0, pair1);
    Some(_mm256_permute4x64_epi64::<0xD8>(packed))
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks_32 * 32` reads, `out_ptr` is valid for
/// `chunks_32 * 16` writes, and AVX2 is enabled. `out_ptr` must either not overlap `in_ptr` or
/// equal `in_ptr` (each iteration loads 64 or 32 input bytes before writing 32 or 16 output bytes,
/// so `out_ptr` never overtakes unread input).
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2<const UPPERCASE: bool, const STRICT_CASE: bool>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    chunks_32: usize,
) -> usize {
    let chunks_64 = chunks_32 / 2;
    let mut done_32 = 0;

    for _ in 0..chunks_64 {
        // SAFETY: `done_32 + 2 <= chunks_32` guarantees 64 readable bytes at `in_ptr`.
        let (in0, in1) = unsafe {
            (
                _mm256_loadu_si256(in_ptr.cast()),
                _mm256_loadu_si256(in_ptr.add(32).cast()),
            )
        };
        let Some(packed) = decode_chunk_64::<UPPERCASE, STRICT_CASE>(in0, in1) else {
            return done_32;
        };
        // SAFETY: `done_32 + 2 <= chunks_32` guarantees 32 writable bytes at `out_ptr`, in-place
        // writes lag behind `in_ptr`, and advancing `in_ptr`/`out_ptr` by 64 and 32 bytes stays
        // within both buffers.
        unsafe {
            _mm256_storeu_si256(out_ptr.cast(), packed);
            in_ptr = in_ptr.add(64);
            out_ptr = out_ptr.add(32);
        }
        done_32 += 2;
    }

    if done_32 < chunks_32 {
        // SAFETY: `done_32 < chunks_32` guarantees 32 readable bytes at `in_ptr`.
        let (in0, in1) = unsafe {
            (
                _mm_loadu_si128(in_ptr.cast()),
                _mm_loadu_si128(in_ptr.add(16).cast()),
            )
        };
        if let Some(packed) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(in0, in1) {
            // SAFETY: `done_32 < chunks_32` guarantees 16 writable bytes at `out_ptr`, and this
            // chunk's input was already loaded so in-place writes do not overwrite unread input.
            unsafe { _mm_storeu_si128(out_ptr.cast(), packed) };
            done_32 += 1;
        }
    }

    done_32
}
