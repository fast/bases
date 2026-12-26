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
use x86_arch::_mm_storeu_si128;
use x86_arch::_mm_unpackhi_epi8;
use x86_arch::_mm_unpacklo_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_add_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_and_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_cvtepu8_epi16;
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

#[inline]
pub fn encode<const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    if input.len() < 8 || output.len() < 16 {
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
    let pairs = (input.len() / 2).min(output.len());
    if pairs < 8 {
        return (0, 0);
    }

    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr().cast::<u8>();
    let written = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time and `pairs` is
            // bounded by `input` and `output`.
            unsafe { decode_windows::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, pairs) }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support and `pairs` is
                // bounded by `input` and `output`.
                unsafe { decode_windows::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, pairs) }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support and `pairs` is
                // bounded by `input` and `output`.
                unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, pairs) }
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
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time and `pairs` is
            // bounded by `input` and `output`.
            unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, out_ptr, pairs) }
        }
    };

    (written * 2, written)
}

#[inline]
pub fn decode_in_place<const UPPERCASE: bool, const STRICT_CASE: bool>(
    buf: &mut [u8],
) -> (usize, usize) {
    let pairs = buf.len() / 2;
    if pairs < 8 {
        return (0, 0);
    }

    let ptr = buf.as_mut_ptr();
    let in_ptr = ptr.cast_const();
    let written = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time, `pairs * 2 <=
            // buf.len()`, and each step loads its full input before writing half as many bytes.
            unsafe { decode_windows::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, pairs) }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support, `pairs * 2 <=
                // buf.len()`, and each step loads its full input before writing half as many bytes.
                unsafe { decode_windows::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, pairs) }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support, `pairs * 2 <=
                // buf.len()`, and each step loads its full input before writing half as many bytes.
                unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, pairs) }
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
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time, `pairs * 2 <=
            // buf.len()`, and each step loads its full input before writing half as many bytes.
            unsafe { decode_ssse3::<UPPERCASE, STRICT_CASE>(in_ptr, ptr, pairs) }
        }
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
    let n = input.len().min(output.len() / 2);
    let hex_128 = hex_table_128::<UPPERCASE>();
    let hex_tbl = _mm256_set_m128i(hex_128, hex_128);
    let ptr = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    if n < 16 {
        if n < 8 {
            return (0, 0);
        }
        let eight = |i: usize| {
            // SAFETY: Each window contains eight bytes with room for sixteen output bytes.
            unsafe {
                let v = _mm_loadl_epi64(ptr.add(i).cast());
                let (out, _) = encode_chunk_16(v, hex_128, _mm_set1_epi8(15));
                _mm_storeu_si128(dst.add(2 * i).cast(), out);
            }
        };
        eight(0);
        if n > 8 {
            eight(n - 8);
        }
        return (n, n * 2);
    }
    let sixteen = |i: usize| {
        // SAFETY: Each window contains sixteen bytes with room for 32 output bytes.
        unsafe {
            let v = _mm_loadu_si128(ptr.add(i).cast());
            let wide = _mm256_cvtepu8_epi16(v);
            // Multiplication places each nibble in the low bits of its shuffle index after the
            // shift.
            let index = _mm256_srli_epi16::<4>(_mm256_mullo_epi16(wide, _mm256_set1_epi16(0x1001)));
            _mm256_storeu_si256(dst.add(i * 2).cast(), _mm256_shuffle_epi8(hex_tbl, index));
        }
    };
    let blocks = (n - 1) / 32;
    if blocks > 0 {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut in_ptr = input.as_ptr();
        let mut out_ptr = output.as_mut_ptr().cast::<u8>();
        for _ in 0..blocks {
            // SAFETY: `blocks * 32 <= input.len()`, so `in_ptr` is valid for 32 reads.
            let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
            let v = _mm256_permute4x64_epi64::<0xd8>(v);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let lo = _mm256_and_si256(v, mask_0f);
            let hi_ascii = _mm256_shuffle_epi8(hex_tbl, hi);
            let lo_ascii = _mm256_shuffle_epi8(hex_tbl, lo);
            let out0 = _mm256_unpacklo_epi8(hi_ascii, lo_ascii);
            let out1 = _mm256_unpackhi_epi8(hi_ascii, lo_ascii);
            // SAFETY: `blocks * 64 <= output.len()`, so `out_ptr` is valid for 64 writes and
            // advancing both pointers stays in bounds.
            unsafe {
                _mm256_storeu_si256(out_ptr.cast(), out0);
                _mm256_storeu_si256(out_ptr.add(32).cast(), out1);
                in_ptr = in_ptr.add(32);
                out_ptr = out_ptr.add(64);
            }
        }
    }
    let done = blocks * 32;
    if n - done > 16 {
        sixteen(done);
    }
    sixteen(n - 16);
    (n, n * 2)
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
    // Compute the lookup key before folding. This keeps control bytes distinct from digits.
    let key = _mm_max_epu8(_mm_add_epi8(v, _mm_set1_epi8(-40)), _mm_set1_epi8(16));
    let folded = _mm_or_si128(v, _mm_set1_epi8(32));
    let lut = _mm_setr_epi8(
        -48, -48, -59, -60, -61, -13, -63, -64, -49, -87, -87, -87, -87, -87, -87, -56,
    );
    _mm_add_epi8(folded, _mm_shuffle_epi8(lut, key))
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
/// The caller provides SSSE3, 2*pairs readable bytes
/// and pairs writable bytes. The buffers may share a start or be disjoint.
#[cfg(not(target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_ssse3<const UPPERCASE: bool, const STRICT_CASE: bool>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    pairs: usize,
) -> usize {
    let src = in_ptr;
    let dst = out_ptr;
    let chunks = pairs / 16;
    let mut done = 0;
    while done < chunks.min(1) {
        // SAFETY: `done < chunks` guarantees 32 readable bytes at `in_ptr`.
        let (in0, in1) = unsafe {
            (
                _mm_loadu_si128(in_ptr.cast()),
                _mm_loadu_si128(in_ptr.add(16).cast()),
            )
        };
        let Some(packed) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(in0, in1) else {
            return done * 16;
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
    while chunks - done >= 4 {
        let lanes: [(__m128i, __m128i); 4] = core::array::from_fn(|i| {
            // SAFETY: Each pair of vectors is within the checked batch.
            let (a, b) = unsafe {
                (
                    _mm_loadu_si128(in_ptr.add(i * 32).cast()),
                    _mm_loadu_si128(in_ptr.add(i * 32 + 16).cast()),
                )
            };
            (
                decode_nibbles_128::<UPPERCASE, STRICT_CASE>(a),
                decode_nibbles_128::<UPPERCASE, STRICT_CASE>(b),
            )
        });
        let bits = lanes
            .iter()
            .map(|&(a, b)| _mm_or_si128(a, b))
            .reduce(|a, b| _mm_or_si128(a, b))
            .unwrap();
        if _mm_movemask_epi8(_mm_adds_epu8(bits, _mm_set1_epi8(112))) != 0 {
            break;
        }
        for (i, (a, b)) in lanes.into_iter().enumerate() {
            let mul = _mm_set1_epi16(0x0110);
            let data = _mm_packus_epi16(_mm_maddubs_epi16(a, mul), _mm_maddubs_epi16(b, mul));
            // SAFETY: Each pair produces 16 bytes, with all input already loaded.
            unsafe { _mm_storeu_si128(out_ptr.add(i * 16).cast(), data) };
        }
        // SAFETY: Pointers advance only by complete batches.
        unsafe {
            in_ptr = in_ptr.add(32 * 4);
            out_ptr = out_ptr.add(16 * 4);
        }
        done += 4;
    }
    while done < chunks {
        // SAFETY: `done < chunks` guarantees 32 readable bytes at `in_ptr`.
        let (in0, in1) = unsafe {
            (
                _mm_loadu_si128(in_ptr.cast()),
                _mm_loadu_si128(in_ptr.add(16).cast()),
            )
        };
        let Some(packed) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(in0, in1) else {
            return done * 16;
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
    let window = |first: usize, last: usize| {
        // SAFETY: Each index starts an eight-pair window. Both input windows
        // are loaded and validated before either overlapping output store.
        let (a, b) = unsafe {
            (
                _mm_loadu_si128(src.add(2 * first).cast()),
                _mm_loadu_si128(src.add(2 * last).cast()),
            )
        };
        let Some(value) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(a, b) else {
            return false;
        };
        // SAFETY: Both eight-byte stores fit. Overlapping bytes agree.
        unsafe {
            x86_arch::_mm_storel_epi64(dst.add(first).cast(), value);
            x86_arch::_mm_storel_epi64(dst.add(last).cast(), x86_arch::_mm_srli_si128::<8>(value));
        }
        true
    };
    // At least eight pairs fit. In-place writes stop at done*16, and
    // 2*(pairs-8) is at least done*16 whenever any output has been stored.
    if pairs % 16 >= 1 && window((done * 16).min(pairs - 8), pairs - 8) {
        return pairs;
    }
    done * 16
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
    // Compute the lookup key before folding. This keeps control bytes distinct from digits.
    let key = _mm256_max_epu8(
        _mm256_add_epi8(v, _mm256_set1_epi8(-40)),
        _mm256_set1_epi8(16),
    );
    let folded = _mm256_or_si256(v, _mm256_set1_epi8(32));
    let lut = _mm_setr_epi8(
        -48, -48, -59, -60, -61, -13, -63, -64, -49, -87, -87, -87, -87, -87, -87, -56,
    );
    _mm256_add_epi8(folded, _mm256_shuffle_epi8(_mm256_set_m128i(lut, lut), key))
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
    in_ptr: *const u8,
    out_ptr: *mut u8,
    chunks_32: usize,
) -> usize {
    if !STRICT_CASE && chunks_32 >= 8 {
        let gfni = cfg!(target_feature = "gfni");
        #[cfg(all(feature = "std", not(target_feature = "gfni")))]
        let gfni = gfni || std::arch::is_x86_feature_detected!("gfni");
        if gfni {
            // SAFETY: Both features are enabled and the buffer requirements are identical.
            return unsafe {
                decode_selected::<UPPERCASE, STRICT_CASE, true, 3>(in_ptr, out_ptr, chunks_32)
            };
        }
    }
    // SAFETY: The fallback requires only AVX2 and the same buffers.
    unsafe { decode_selected::<UPPERCASE, STRICT_CASE, false, 5>(in_ptr, out_ptr, chunks_32) }
}

/// # Safety
/// Same as decode_avx2. WIDTH must be in 1..=8. USE_GFNI requires GFNI and mixed case.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_selected<
    const UPPERCASE: bool,
    const STRICT_CASE: bool,
    const USE_GFNI: bool,
    const WIDTH: usize,
>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    chunks_32: usize,
) -> usize {
    let classify = |v: __m256i| {
        if USE_GFNI {
            let biased = x86_arch::_mm256_xor_si256(v, _mm256_set1_epi8(-4));
            let matrix = x86_arch::_mm256_set1_epi64x(0x1a2f488800000000_u64 as i64);
            let key: __m256i;
            // SAFETY: The caller checked GFNI. Only vector registers are accessed.
            unsafe {
                core::arch::asm!(
                    "vgf2p8affineinvqb {key}, {input}, {matrix}, 0",
                    key = lateout(ymm_reg) key,
                    input = in(ymm_reg) biased,
                    matrix = in(ymm_reg) matrix,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            let t = _mm_setr_epi8(
                -87, -48, -48, -87, -48, -87, -55, -48, 10, -55, -55, 4, 39, 15, -87, -48,
            );
            _mm256_add_epi8(v, _mm256_shuffle_epi8(_mm256_set_m128i(t, t), key))
        } else {
            decode_nibbles_256::<UPPERCASE, STRICT_CASE>(v)
        }
    };
    let chunks_64 = chunks_32 / 2;
    let mut done_32 = 0;

    for _ in 0..chunks_64.min(1) {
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

    while chunks_64 - done_32 / 2 >= WIDTH {
        let nibs: [(__m256i, __m256i); WIDTH] = core::array::from_fn(|i| {
            // SAFETY: The complete batch is readable, and all input is
            // loaded before any store, including for in-place calls.
            let (left, right) = unsafe {
                (
                    _mm256_loadu_si256(in_ptr.add(i * 64).cast()),
                    _mm256_loadu_si256(in_ptr.add(i * 64 + 32).cast()),
                )
            };
            (classify(left), classify(right))
        });
        let bits = nibs
            .iter()
            .map(|&(a, b)| _mm256_or_si256(a, b))
            .reduce(|a, b| _mm256_or_si256(a, b))
            .unwrap();
        if _mm256_testz_si256(bits, _mm256_set1_epi8(-16)) == 0 {
            break;
        }
        for (i, (left, right)) in nibs.into_iter().enumerate() {
            let mul = _mm256_set1_epi16(0x0110);
            let first = _mm256_maddubs_epi16(left, mul);
            let last = _mm256_maddubs_epi16(right, mul);
            let packed = _mm256_packus_epi16(first, last);
            // SAFETY: Each 64-byte chunk has space for 32 output bytes.
            unsafe {
                _mm256_storeu_si256(
                    out_ptr.add(i * 32).cast(),
                    _mm256_permute4x64_epi64::<0xD8>(packed),
                )
            };
        }
        // SAFETY: These advances stay inside the two buffers.
        unsafe {
            in_ptr = in_ptr.add(64 * WIDTH);
            out_ptr = out_ptr.add(32 * WIDTH);
        }
        done_32 += WIDTH * 2;
    }
    for _ in done_32 / 2..chunks_64 {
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
        // SAFETY: One 32-byte input block remains, including for in-place calls.
        let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
        let n = decode_nibbles_256::<UPPERCASE, STRICT_CASE>(v);
        if _mm256_testz_si256(n, _mm256_set1_epi8(-16)) != 0 {
            let pairs = _mm256_maddubs_epi16(n, _mm256_set1_epi16(0x0110));
            let packed = _mm_packus_epi16(
                x86_arch::_mm256_castsi256_si128(pairs),
                x86_arch::_mm256_extracti128_si256::<1>(pairs),
            );
            // SAFETY: The input was loaded and the last 16 output bytes fit.
            unsafe { _mm_storeu_si128(out_ptr.cast(), packed) };
            done_32 += 1;
        }
    }
    done_32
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
    let window = |first: usize, last: usize| {
        // SAFETY: Each index starts an eight-pair window. Both input windows
        // are loaded and validated before either overlapping output store.
        let (a, b) = unsafe {
            (
                _mm_loadu_si128(src.add(2 * first).cast()),
                _mm_loadu_si128(src.add(2 * last).cast()),
            )
        };
        let Some(value) = decode_chunk_32::<UPPERCASE, STRICT_CASE>(a, b) else {
            return false;
        };
        // SAFETY: Both eight-byte stores fit. Overlapping bytes agree.
        unsafe {
            x86_arch::_mm_storel_epi64(dst.add(first).cast(), value);
            x86_arch::_mm_storel_epi64(dst.add(last).cast(), x86_arch::_mm_srli_si128::<8>(value));
        }
        true
    };
    if pairs < 16 {
        return if window(0, pairs - 8) { pairs } else { 0 };
    }
    if pairs < 32 {
        let first = 0;
        let last = pairs - 16;
        // SAFETY: Both 16-pair windows lie in the remaining 16..31 pairs.
        // Read all input before writing, including for the in-place path.
        let (lo, hi) = unsafe {
            (
                _mm256_loadu_si256(src.add(first * 2).cast()),
                _mm256_loadu_si256(src.add(last * 2).cast()),
            )
        };
        let Some(value) = decode_chunk_64::<UPPERCASE, STRICT_CASE>(lo, hi) else {
            return first;
        };
        // SAFETY: Each 16-byte output fits. The overlap contains identical pairs.
        unsafe {
            _mm_storeu_si128(
                dst.add(first).cast(),
                x86_arch::_mm256_castsi256_si128(value),
            );
            _mm_storeu_si128(
                dst.add(last).cast(),
                x86_arch::_mm256_extracti128_si256::<1>(value),
            );
        }
        return pairs;
    }
    if pairs < 64 {
        let last = pairs - 32;
        let load = |index: usize| {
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
    // After complete blocks, at most 15 pairs remain. The final eight-pair
    // window starts at input byte 2*(pairs-8), at or beyond all prior stores.
    if done == chunks && pairs % 16 >= 2 && window((done * 16).min(pairs - 8), pairs - 8) {
        return pairs;
    }
    done * 16
}
