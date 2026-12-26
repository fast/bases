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

//! x86 / x86_64 SSSE3 and AVX2 Base32 kernels.

#[cfg(target_arch = "x86")]
use core::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as x86_arch;
use core::mem::MaybeUninit;
use core::ptr;
#[cfg(all(not(target_feature = "avx2"), feature = "std"))]
use std::arch::is_x86_feature_detected;

use x86_arch::__m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::__m256i;
use x86_arch::_mm_add_epi8;
use x86_arch::_mm_adds_epu8;
use x86_arch::_mm_and_si128;
use x86_arch::_mm_cmpeq_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_cvtsi128_si32;
use x86_arch::_mm_extract_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_insert_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_loadl_epi64;
use x86_arch::_mm_loadu_si128;
use x86_arch::_mm_madd_epi16;
use x86_arch::_mm_maddubs_epi16;
use x86_arch::_mm_movemask_epi8;
use x86_arch::_mm_mulhi_epu16;
use x86_arch::_mm_mullo_epi16;
use x86_arch::_mm_or_si128;
use x86_arch::_mm_set1_epi8;
use x86_arch::_mm_set1_epi16;
use x86_arch::_mm_setr_epi8;
use x86_arch::_mm_setr_epi16;
use x86_arch::_mm_setr_epi32;
use x86_arch::_mm_setzero_si128;
use x86_arch::_mm_shuffle_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_slli_si128;
use x86_arch::_mm_srli_epi16;
use x86_arch::_mm_srli_epi64;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_srli_si128;
use x86_arch::_mm_storel_epi64;
use x86_arch::_mm_storeu_si128;
use x86_arch::_mm_sub_epi8;
use x86_arch::_mm_subs_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_add_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_adds_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_and_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_andnot_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_castsi256_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_extracti128_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_loadu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_madd_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_maddubs_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_min_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_movemask_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_mulhi_epu16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_mullo_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_or_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set_m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_setr_epi32;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_setzero_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_shuffle_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_srli_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_srli_epi64;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_storeu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_sub_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_subs_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_subs_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_testc_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_testz_si256;

use crate::backend::base32::LO_MASK_HEX;
use crate::backend::base32::LO_MASK_STD;
use crate::backend::base32::select_hi_mask;

const ROLL_STD: [i8; 16] = [0, 0, 0, -24, -65, -65, -97, -97, 0, 0, 0, 0, 0, 0, 0, 0];
const ROLL_HEX: [i8; 16] = [0, 0, 0, -48, -55, -55, -87, -87, 0, 0, 0, 0, 0, 0, 0, 0];

#[inline]
pub fn encode<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Option<(usize, usize)> {
    if input.len() < 10 || output.len() < 16 {
        return Some((0, 0));
    }

    #[cfg(target_feature = "avx2")]
    {
        // SAFETY: `target_feature = "avx2"` is enabled at compile time.
        Some(unsafe { encode_avx2::<EXTENDED_HEX, UPPERCASE>(input, output) })
    }

    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature detection confirmed AVX2 support.
            Some(unsafe { encode_avx2::<EXTENDED_HEX, UPPERCASE>(input, output) })
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: Runtime feature detection confirmed SSSE3 support.
            Some(unsafe { encode_ssse3::<EXTENDED_HEX, UPPERCASE>(input, output) })
        } else {
            let _ = (input, output);
            None
        }
    }

    #[cfg(all(
        not(target_feature = "avx2"),
        not(feature = "std"),
        target_feature = "ssse3"
    ))]
    {
        // SAFETY: `target_feature = "ssse3"` is enabled at compile time.
        Some(unsafe { encode_ssse3::<EXTENDED_HEX, UPPERCASE>(input, output) })
    }
}

#[inline]
pub fn decode<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Option<(usize, usize)> {
    let chunks_16 = (input.len() / 16).min(output.len() / 10);
    if chunks_16 == 0 {
        return Some((0, 0));
    }

    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr().cast::<u8>();
    let out_len = output.len();
    let done_16 = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time and `chunks_16` is
            // bounded by `input` and `output`.
            unsafe {
                if chunks_16 >= 12 {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, true>(
                        in_ptr, out_ptr, chunks_16, out_len,
                    )
                } else {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, false>(
                        in_ptr, out_ptr, chunks_16, out_len,
                    )
                }
            }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support and `chunks_16` is
                // bounded by `input` and `output`.
                unsafe {
                    if chunks_16 >= 12 {
                        decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, true>(
                            in_ptr, out_ptr, chunks_16, out_len,
                        )
                    } else {
                        decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, false>(
                            in_ptr, out_ptr, chunks_16, out_len,
                        )
                    }
                }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support and `chunks_16` is
                // bounded by `input` and `output`.
                unsafe {
                    decode_ssse3::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                        in_ptr, out_ptr, chunks_16, out_len,
                    )
                }
            } else {
                let _ = (in_ptr, out_ptr, out_len);
                return None;
            }
        }

        #[cfg(all(
            not(target_feature = "avx2"),
            not(feature = "std"),
            target_feature = "ssse3"
        ))]
        {
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time and `chunks_16` is
            // bounded by `input` and `output`.
            unsafe {
                decode_ssse3::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                    in_ptr, out_ptr, chunks_16, out_len,
                )
            }
        }
    };

    Some((done_16 * 16, done_16 * 10))
}

#[inline]
pub fn decode_in_place<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    buf: &mut [u8],
    complete_len: usize,
    required: usize,
) -> (usize, usize) {
    let chunks_16 = complete_len.min(buf.len()) / 16;
    if chunks_16 == 0 {
        return (0, 0);
    }

    let out_len = required.min(buf.len());
    let ptr = buf.as_mut_ptr();
    let in_ptr = ptr.cast_const();
    let done_16 = {
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: `target_feature = "avx2"` is enabled at compile time, `chunks_16 * 16 <=
            // buf.len()`, and each step loads its full input before writing fewer output bytes.
            unsafe {
                if chunks_16 >= 12 {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, true>(
                        in_ptr, ptr, chunks_16, out_len,
                    )
                } else {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, false>(
                        in_ptr, ptr, chunks_16, out_len,
                    )
                }
            }
        }

        #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature detection confirmed AVX2 support, `chunks_16 * 16 <=
                // buf.len()`, and each step loads its full input before writing fewer output bytes.
                unsafe {
                    if chunks_16 >= 12 {
                        decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, true>(
                            in_ptr, ptr, chunks_16, out_len,
                        )
                    } else {
                        decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, false>(
                            in_ptr, ptr, chunks_16, out_len,
                        )
                    }
                }
            } else if is_x86_feature_detected!("ssse3") {
                // SAFETY: Runtime feature detection confirmed SSSE3 support, `chunks_16 * 16 <=
                // buf.len()`, and each step loads its full input before writing fewer output bytes.
                unsafe {
                    decode_ssse3::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                        in_ptr, ptr, chunks_16, out_len,
                    )
                }
            } else {
                let _ = (in_ptr, ptr, out_len);
                0
            }
        }

        #[cfg(all(
            not(target_feature = "avx2"),
            not(feature = "std"),
            target_feature = "ssse3"
        ))]
        {
            // SAFETY: `target_feature = "ssse3"` is enabled at compile time, `chunks_16 * 16 <=
            // buf.len()`, and each step loads its full input before writing fewer output bytes.
            unsafe {
                decode_ssse3::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                    in_ptr, ptr, chunks_16, out_len,
                )
            }
        }
    };

    (done_16 * 16, done_16 * 10)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn load_16(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` contains 16 initialized readable bytes.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn load_16_i8(bytes: &[i8; 16]) -> __m128i {
    // SAFETY: `bytes` contains 16 initialized readable bytes.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn encode_128_consts<const EXTENDED_HEX: bool, const UPPERCASE: bool>() -> (
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
) {
    let w_shuf = _mm_setr_epi8(1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8);
    let even_mask = _mm_setr_epi16(
        0xF800_u16 as i16,
        0x3E00_u16 as i16,
        0x0F80_u16 as i16,
        0x03E0_u16 as i16,
        0xF800_u16 as i16,
        0x3E00_u16 as i16,
        0x0F80_u16 as i16,
        0x03E0_u16 as i16,
    );
    // The mask makes each word a multiple of 2^(16 - log2(factor)).
    // Adding the word to the product cannot change the high word.
    let even_mul = _mm_setr_epi16(
        0x0021, 0x0081, 0x0201, 0x0801, 0x0021, 0x0081, 0x0201, 0x0801,
    );
    let odd_mask = _mm_setr_epi16(
        0x07C0, 0x01F0, 0x007C, 0x001F, 0x07C0, 0x01F0, 0x007C, 0x001F,
    );
    let odd_mul = _mm_setr_epi16(
        0x0004, 0x0010, 0x0040, 0x0100, 0x0004, 0x0010, 0x0040, 0x0100,
    );

    let letter = if UPPERCASE { b'A' as i8 } else { b'a' as i8 };
    let (cutoff, offset_lut) = if EXTENDED_HEX {
        (
            10,
            _mm_setr_epi8(
                letter - 10,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
                48,
            ),
        )
    } else {
        (
            25,
            _mm_setr_epi8(
                letter, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
            ),
        )
    };

    (
        w_shuf,
        even_mask,
        even_mul,
        odd_mask,
        odd_mul,
        _mm_set1_epi8(cutoff),
        offset_lut,
    )
}

#[inline]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
fn encode_chunk_16<const EXTENDED_HEX: bool>(
    raw: __m128i,
    w_shuf: __m128i,
    even_mask: __m128i,
    even_mul: __m128i,
    odd_mask: __m128i,
    odd_mul: __m128i,
    cutoff: __m128i,
    offset_lut: __m128i,
) -> __m128i {
    let w = _mm_shuffle_epi8(raw, w_shuf);
    let even = _mm_mulhi_epu16(_mm_and_si128(w, even_mask), even_mul);
    let odd = _mm_mullo_epi16(_mm_and_si128(w, odd_mask), odd_mul);
    let indices = _mm_or_si128(even, odd);
    let key = if EXTENDED_HEX {
        _mm_subs_epu8(cutoff, indices)
    } else {
        _mm_subs_epu8(indices, cutoff)
    };
    _mm_add_epi8(indices, _mm_shuffle_epi8(offset_lut, key))
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn encode_ten<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
    block: &[u8; 10],
    dst: &mut [MaybeUninit<u8>; 16],
) {
    let (layout, em, eml, om, oml, cut, lut) = encode_128_consts::<EXTENDED_HEX, UPPERCASE>();
    // SAFETY: The array supplies eight bytes for the low half.
    let low = unsafe { _mm_loadl_epi64(block.as_ptr().cast()) };
    let high = i16::from_le_bytes([block[8], block[9]]);
    let raw = _mm_insert_epi16::<4>(low, i32::from(high));
    let ascii = encode_chunk_16::<EXTENDED_HEX>(raw, layout, em, eml, om, oml, cut, lut);
    // SAFETY: The destination is a complete sixteen-byte array.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), ascii) };
}

#[cfg(not(target_feature = "avx2"))]
#[target_feature(enable = "ssse3")]
fn encode_ssse3<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    if input.len() < 16 {
        return (0, 0);
    }
    let chunks = ((input.len() - 6) / 10).min(output.len() / 16);
    if chunks == 0 {
        return (0, 0);
    }

    let mut in_ptr = input.as_ptr();
    let mut out_ptr = output.as_mut_ptr().cast::<u8>();
    let (w_shuf, even_mask, even_mul, odd_mask, odd_mul, cutoff, offset_lut) =
        encode_128_consts::<EXTENDED_HEX, UPPERCASE>();
    for _ in 0..chunks {
        // SAFETY: `chunks > 0` guarantees `input.len() >= (chunks - 1) * 10 + 16`.
        let raw = unsafe { _mm_loadu_si128(in_ptr.cast()) };
        let ascii = encode_chunk_16::<EXTENDED_HEX>(
            raw, w_shuf, even_mask, even_mul, odd_mask, odd_mul, cutoff, offset_lut,
        );
        // SAFETY: `output.len() >= chunks * 16`, so `out_ptr` is valid for 16 writes and
        // advancing both pointers stays in bounds.
        unsafe {
            _mm_storeu_si128(out_ptr.cast(), ascii);
            in_ptr = in_ptr.add(10);
            out_ptr = out_ptr.add(16);
        }
    }
    (chunks * 10, chunks * 16)
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
fn encode_avx2<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    // Count complete five-byte groups before choosing the vector width.
    let quanta = (input.len() / 5).min(output.len() / 8);
    let chunks = quanta / 4;

    if chunks == 0 {
        let (Some(first), Some(out)) = (input.first_chunk::<10>(), output.first_chunk_mut::<16>())
        else {
            return (0, 0);
        };
        encode_ten::<EXTENDED_HEX, UPPERCASE>(first, out);
        // With three quanta, the middle quantum has identical output in both windows.
        if let (Some(last), Some(out)) = (
            input[5..].first_chunk::<10>(),
            output[8..].first_chunk_mut::<16>(),
        ) {
            encode_ten::<EXTENDED_HEX, UPPERCASE>(last, out);
            return (15, 24);
        }
        return (10, 16);
    }

    let (w_shuf_128, em_128, eml_128, om_128, oml_128, cut_128, lut_128) =
        encode_128_consts::<EXTENDED_HEX, UPPERCASE>();

    let lo_shuf = _mm_add_epi8(w_shuf_128, _mm_set1_epi8(6));
    let shuf = _mm256_set_m128i(w_shuf_128, lo_shuf);
    let edge_shuf = _mm256_set_m128i(lo_shuf, w_shuf_128);
    let even_mask = _mm256_set_m128i(em_128, em_128);
    let even_mul = _mm256_set_m128i(eml_128, eml_128);
    let odd_mask = _mm256_set_m128i(om_128, om_128);
    let odd_mul = _mm256_set_m128i(oml_128, oml_128);
    let cutoff = _mm256_set_m128i(cut_128, cut_128);
    let offset_lut = _mm256_set_m128i(lut_128, lut_128);

    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr().cast::<u8>();
    let encode = |raw, layout| {
        let w = _mm256_shuffle_epi8(raw, layout);
        let even = _mm256_mulhi_epu16(_mm256_and_si256(w, even_mask), even_mul);
        let odd = _mm256_mullo_epi16(_mm256_and_si256(w, odd_mask), odd_mul);
        let indices = _mm256_or_si256(even, odd);
        let key = if EXTENDED_HEX {
            _mm256_subs_epu8(cutoff, indices)
        } else {
            _mm256_subs_epu8(indices, cutoff)
        };
        _mm256_add_epi8(indices, _mm256_shuffle_epi8(offset_lut, key))
    };
    // At either edge, two overlapping 16-byte reads stay inside four quanta.
    // A final partial block repeats whole quanta, so overlapping stores agree.
    let encode_edge = |q: usize| {
        // SAFETY: Every call has q + 4 <= quanta, so 20 bytes are readable
        // starting at 5 * q and 32 bytes are writable starting at 8 * q.
        unsafe {
            let src = in_ptr.add(q * 5);
            let lo = _mm_loadu_si128(src.cast());
            let hi = _mm_loadu_si128(src.add(4).cast());
            let raw = _mm256_set_m128i(hi, lo);
            _mm256_storeu_si256(out_ptr.add(q * 8).cast(), encode(raw, edge_shuf));
        }
    };
    encode_edge(0);
    if chunks > 1 {
        let last = chunks - 1;
        for chunk in 1..last {
            // SAFETY: The load starts inside the input and ends before the last block ends.
            // The chunk count also guarantees 32 writable bytes for this block.
            unsafe {
                let raw = _mm256_loadu_si256(in_ptr.add(chunk * 20 - 6).cast());
                _mm256_storeu_si256(out_ptr.add(chunk * 32).cast(), encode(raw, shuf));
            }
        }
        encode_edge(last * 4);
    }
    if !quanta.is_multiple_of(4) {
        encode_edge(quanta - 4);
    }

    (quanta * 5, quanta * 8)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_128_tables<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>()
-> (__m128i, __m128i, __m128i, __m128i) {
    let hi_mask = load_16(select_hi_mask::<UPPERCASE, STRICT_CASE>());
    let lo_mask = load_16(if EXTENDED_HEX {
        &LO_MASK_HEX
    } else {
        &LO_MASK_STD
    });
    let roll_tbl = load_16_i8(if EXTENDED_HEX { &ROLL_HEX } else { &ROLL_STD });
    let pack_shuf = _mm_setr_epi8(2, 1, 0, 5, 4, 10, 9, 8, 13, 12, -1, -1, -1, -1, -1, -1);
    (hi_mask, lo_mask, roll_tbl, pack_shuf)
}

#[inline]
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
fn decode_chunk_16<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    v: __m128i,
    hi_mask: __m128i,
    lo_mask: __m128i,
    roll_tbl: __m128i,
    pack_shuf: __m128i,
    mask_0f: __m128i,
    mul_0120: __m128i,
    pack_weights: __m128i,
    zero: __m128i,
) -> Option<__m128i> {
    let vals = if EXTENDED_HEX && STRICT_CASE {
        let letter = if UPPERCASE { b'A' } else { b'a' } as i8;
        let shifted = _mm_sub_epi8(v, _mm_set1_epi8(letter));
        // Letters use slot 0 and digits use slots 1 through 10, as in the AVX2 path.
        let key = _mm_subs_epu8(shifted, _mm_set1_epi8((191 - letter as i16) as i8));
        let digit = -(b'0' as i8);
        let correction = _mm_setr_epi8(
            10 - letter,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            -128,
            -128,
            -128,
            -128,
            -128,
        );
        let ranks = _mm_add_epi8(v, _mm_shuffle_epi8(correction, key));
        // Adding 96 sets the sign bit exactly when a rank is above 31.
        if _mm_movemask_epi8(_mm_adds_epu8(ranks, _mm_set1_epi8(96))) != 0 {
            return None;
        }
        ranks
    } else {
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let lo = _mm_and_si128(v, mask_0f);
        let chk = _mm_and_si128(_mm_shuffle_epi8(hi_mask, hi), _mm_shuffle_epi8(lo_mask, lo));
        if _mm_movemask_epi8(_mm_cmpeq_epi8(chk, zero)) != 0 {
            return None;
        }
        _mm_add_epi8(v, _mm_shuffle_epi8(roll_tbl, hi))
    };
    let merged10 = _mm_maddubs_epi16(vals, mul_0120);
    let packed20 = _mm_madd_epi16(merged10, pack_weights);
    // The first dword already has its 20 bits left-aligned on a byte boundary.
    // Copy the second dword's top nibble into the vacant low nibble.
    let q = _mm_or_si128(packed20, _mm_srli_epi64::<48>(packed20));
    Some(_mm_shuffle_epi8(q, pack_shuf))
}

/// # Safety
///
/// Caller must ensure `out_ptr` is valid for 10 writes and SSSE3 is enabled.
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn store_10_ssse3(out_ptr: *mut u8, res: __m128i) {
    let hi16 = _mm_extract_epi16::<4>(res) as u16;
    // SAFETY: Caller guarantees `out_ptr` is valid for 10 writes.
    unsafe {
        _mm_storel_epi64(out_ptr.cast(), res);
        ptr::write_unaligned(out_ptr.add(8).cast::<u16>(), hi16);
    }
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks * 16` reads, `out_ptr` is valid for
/// `out_len >= chunks * 10` writes, and SSSE3 is enabled. `out_ptr` must either not overlap
/// `in_ptr` or equal `in_ptr` (each iteration loads 16 input bytes before writing, wide 16-byte
/// stores require `10 * k + 16 <= out_len`, and `out_ptr` never overtakes unread input).
#[cfg(not(target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_ssse3<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    chunks: usize,
    out_len: usize,
) -> usize {
    let wide_chunks = (out_len.saturating_sub(6) / 10).min(chunks);
    let mut done = 0;
    let (hi_mask, lo_mask, roll_tbl, pack_shuf) =
        decode_128_tables::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>();
    let mask_0f = _mm_set1_epi8(0x0f);
    let mul_0120 = _mm_set1_epi16(0x0120);
    let pack_weights = _mm_setr_epi32(0x0010_4000, 0x0001_0400, 0x0010_4000, 0x0001_0400);
    let zero = _mm_setzero_si128();

    while done < wide_chunks {
        // SAFETY: `done < wide_chunks <= chunks` guarantees 16 readable bytes at `in_ptr`.
        let v = unsafe { _mm_loadu_si128(in_ptr.cast()) };
        let Some(res) = decode_chunk_16::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
            v,
            hi_mask,
            lo_mask,
            roll_tbl,
            pack_shuf,
            mask_0f,
            mul_0120,
            pack_weights,
            zero,
        ) else {
            return done;
        };
        // SAFETY: `done < wide_chunks <= chunks` guarantees `done * 10 + 16 <= out_len`, in-place
        // writes lag behind `in_ptr`, and advancing `in_ptr`/`out_ptr` by 16 and 10 bytes stays
        // within both buffers.
        unsafe {
            _mm_storeu_si128(out_ptr.cast(), res);
            in_ptr = in_ptr.add(16);
            out_ptr = out_ptr.add(10);
        }
        done += 1;
    }

    while done < chunks {
        // SAFETY: `done < chunks` guarantees 16 readable bytes at `in_ptr`.
        let v = unsafe { _mm_loadu_si128(in_ptr.cast()) };
        let Some(res) = decode_chunk_16::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
            v,
            hi_mask,
            lo_mask,
            roll_tbl,
            pack_shuf,
            mask_0f,
            mul_0120,
            pack_weights,
            zero,
        ) else {
            break;
        };
        // SAFETY: `done < chunks` guarantees 10 writable bytes at `out_ptr`, in-place writes lag
        // behind `in_ptr`, and advancing `in_ptr`/`out_ptr` by 16 and 10 bytes stays within both
        // buffers.
        unsafe {
            store_10_ssse3(out_ptr, res);
            in_ptr = in_ptr.add(16);
            out_ptr = out_ptr.add(10);
        }
        done += 1;
    }
    done
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn decode_chunk_32<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    v: __m256i,
    hi_mask: __m256i,
    lo_mask: __m256i,
    roll_tbl: __m256i,
    pack_shuf: __m256i,
    mask_0f: __m256i,
    mul_0120: __m256i,
    pack_weights: __m256i,
    _zero: __m256i,
) -> Option<__m256i> {
    let vals = if EXTENDED_HEX && STRICT_CASE {
        let letter = if UPPERCASE { b'A' } else { b'a' } as i8;
        let shifted = _mm256_sub_epi8(v, _mm256_set1_epi8(letter));
        // Letters saturate to slot 0. Digits use shuffle slots 1 through 10.
        // The gap above '9' maps to unused slots or forces the shuffle to zero.
        let key = _mm256_subs_epu8(shifted, _mm256_set1_epi8((191 - letter as i16) as i8));
        let digit = -(b'0' as i8);
        let correction = _mm_setr_epi8(
            10 - letter,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            digit,
            -128,
            -128,
            -128,
            -128,
            -128,
        );
        let ranks = _mm256_add_epi8(
            v,
            _mm256_shuffle_epi8(_mm256_set_m128i(correction, correction), key),
        );
        if _mm256_testz_si256(ranks, _mm256_set1_epi8(-32)) == 0 {
            return None;
        }
        ranks
    } else if EXTENDED_HEX {
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let required = _mm256_shuffle_epi8(hi_mask, hi);
        let allowed = _mm256_shuffle_epi8(lo_mask, v);
        if _mm256_testc_si256(allowed, required) == 0 {
            return None;
        }

        _mm256_add_epi8(v, _mm256_shuffle_epi8(roll_tbl, hi))
    } else {
        let digits = _mm256_adds_epu8(
            _mm256_subs_epi8(v, _mm256_set1_epi8(b'2' as i8)),
            _mm256_set1_epi8(26),
        );
        let letter_input = if STRICT_CASE {
            v
        } else {
            _mm256_or_si256(v, _mm256_set1_epi8(0x20))
        };
        let bias = if STRICT_CASE && UPPERCASE { 37 } else { 5 };
        let letters = _mm256_subs_epi8(
            _mm256_add_epi8(letter_input, _mm256_set1_epi8(bias)),
            _mm256_set1_epi8(102),
        );
        // The valid candidate is at most 31. Both candidates are out of
        // range for an invalid byte, including non-ASCII bytes.
        let ranks = _mm256_min_epu8(digits, letters);
        if _mm256_movemask_epi8(_mm256_adds_epu8(ranks, _mm256_set1_epi8(96))) != 0 {
            return None;
        }
        ranks
    };
    let merged10 = _mm256_maddubs_epi16(vals, mul_0120);
    let packed20 = _mm256_madd_epi16(merged10, pack_weights);
    let q = _mm256_or_si256(packed20, _mm256_srli_epi64::<48>(packed20));
    Some(_mm256_shuffle_epi8(q, pack_shuf))
}

/// # Safety
///
/// Caller must ensure `out_ptr` is valid for 20 writes and AVX2 is enabled.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_20_avx2(out_ptr: *mut u8, res: __m256i) {
    let res_lo = _mm256_castsi256_si128(res);
    let res_hi = _mm256_extracti128_si256::<1>(res);
    let lo16 = _mm_or_si128(res_lo, _mm_slli_si128::<10>(res_hi));
    let hi4 = _mm_cvtsi128_si32(_mm_srli_si128::<6>(res_hi));
    // SAFETY: Caller guarantees `out_ptr` is valid for 20 writes.
    unsafe {
        _mm_storeu_si128(out_ptr.cast(), lo16);
        ptr::write_unaligned(out_ptr.add(16).cast::<i32>(), hi4);
    }
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks_16 * 16` reads, `out_ptr` is valid for
/// `out_len >= chunks_16 * 10` writes, and AVX2 is enabled. `out_ptr` must either not overlap
/// `in_ptr` or equal `in_ptr` (each step loads 32 or 16 input bytes before writing, wide stores
/// stay within `out_len`, and `out_ptr` never overtakes unread input).
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2<
    const EXTENDED_HEX: bool,
    const UPPERCASE: bool,
    const STRICT_CASE: bool,
    const BATCH: bool,
>(
    mut in_ptr: *const u8,
    mut out_ptr: *mut u8,
    chunks_16: usize,
    out_len: usize,
) -> usize {
    let chunks_32 = chunks_16 / 2;
    let mut done_16 = 0;
    // All full chunks have space for their exact output. The remainder covers the
    // overlap at the last full chunk and, when present, the final 16-byte input chunk.
    let spare = out_len - chunks_32 * 20;

    let (hi_128, lo_128, roll_128, shuf_128) =
        decode_128_tables::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>();
    if chunks_32 > 0 {
        // Every earlier chunk has another full output block after it. Only the last
        // full chunk needs to check the remaining space for an overlapping store.
        let wide_32 = chunks_32 - usize::from(spare < 6);
        // Replace the zero entries for invalid rows with a bit that
        // the column table never provides.
        let bad_rows = _mm_cmpeq_epi8(hi_128, _mm_setzero_si128());
        let required = _mm_or_si128(hi_128, _mm_and_si128(bad_rows, _mm_set1_epi8(-128)));
        let hi_mask = _mm256_set_m128i(required, required);
        let lo_mask = _mm256_set_m128i(lo_128, lo_128);
        let roll_tbl = _mm256_set_m128i(roll_128, roll_128);
        let pack_shuf = _mm256_set_m128i(shuf_128, shuf_128);
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mul_0120 = _mm256_set1_epi16(0x0120);
        let pack_weights = _mm256_setr_epi32(
            0x0010_4000,
            0x0001_0400,
            0x0010_4000,
            0x0001_0400,
            0x0010_4000,
            0x0001_0400,
            0x0010_4000,
            0x0001_0400,
        );
        let zero = _mm256_setzero_si256();

        let decode = |v| {
            decode_chunk_32::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                v,
                hi_mask,
                lo_mask,
                roll_tbl,
                pack_shuf,
                mask_0f,
                mul_0120,
                pack_weights,
                zero,
            )
        };
        if BATCH {
            // Check the first vectors separately to report early errors promptly.
            for _ in 0..wide_32.min(2) {
                // SAFETY: Each wide chunk has 32 readable bytes and 26 writable bytes. Its input
                // is fully loaded before the write, so in-place decoding cannot overtake the input.
                let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
                let Some(res) = decode(v) else {
                    return done_16;
                };
                let lo = _mm256_castsi256_si128(res);
                let hi = _mm256_extracti128_si256::<1>(res);
                // SAFETY: The wide chunk count bounds both stores and pointer advances.
                unsafe {
                    _mm_storeu_si128(out_ptr.cast(), lo);
                    _mm_storeu_si128(out_ptr.add(10).cast(), hi);
                    in_ptr = in_ptr.add(32);
                    out_ptr = out_ptr.add(20);
                }
                done_16 += 2;
            }

            let unpack = |v: __m256i| {
                let (flag, vals) = if EXTENDED_HEX && STRICT_CASE {
                    let letter = if UPPERCASE { b'A' } else { b'a' } as i8;
                    let shifted = _mm256_sub_epi8(v, _mm256_set1_epi8(letter));
                    // Letters saturate to slot 0. Digits use shuffle slots 1 through 10.
                    // The gap above '9' maps to unused slots or forces the shuffle to zero.
                    let key =
                        _mm256_subs_epu8(shifted, _mm256_set1_epi8((191 - letter as i16) as i8));
                    let digit = -(b'0' as i8);
                    let correction = _mm_setr_epi8(
                        10 - letter,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        digit,
                        -128,
                        -128,
                        -128,
                        -128,
                        -128,
                    );
                    let ranks = _mm256_add_epi8(
                        v,
                        _mm256_shuffle_epi8(_mm256_set_m128i(correction, correction), key),
                    );
                    (ranks, ranks)
                } else if EXTENDED_HEX {
                    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                    let required = _mm256_shuffle_epi8(hi_mask, hi);
                    let allowed = _mm256_shuffle_epi8(lo_mask, v);
                    let bad = _mm256_andnot_si256(allowed, required);
                    let vals = _mm256_add_epi8(v, _mm256_shuffle_epi8(roll_tbl, hi));
                    (bad, vals)
                } else {
                    let digits = _mm256_adds_epu8(
                        _mm256_subs_epi8(v, _mm256_set1_epi8(b'2' as i8)),
                        _mm256_set1_epi8(26),
                    );
                    let letter_input = if STRICT_CASE {
                        v
                    } else {
                        _mm256_or_si256(v, _mm256_set1_epi8(0x20))
                    };
                    let bias = if STRICT_CASE && UPPERCASE { 37 } else { 5 };
                    let letters = _mm256_subs_epi8(
                        _mm256_add_epi8(letter_input, _mm256_set1_epi8(bias)),
                        _mm256_set1_epi8(102),
                    );
                    // The valid candidate is at most 31. Both candidates are out of
                    // range for an invalid byte, including non-ASCII bytes.
                    let ranks = _mm256_min_epu8(digits, letters);
                    (ranks, ranks)
                };
                let merged10 = _mm256_maddubs_epi16(vals, mul_0120);
                let packed20 = _mm256_madd_epi16(merged10, pack_weights);
                let q = _mm256_or_si256(packed20, _mm256_srli_epi64::<48>(packed20));
                (flag, _mm256_shuffle_epi8(q, pack_shuf))
            };
            let invalid = |bits: __m256i| {
                if EXTENDED_HEX && !STRICT_CASE {
                    _mm256_testz_si256(bits, bits) == 0
                } else {
                    _mm256_testz_si256(bits, _mm256_set1_epi8(-32)) == 0
                }
            };
            let put = |ptr: *mut u8, value| {
                // SAFETY: Each wide chunk has room for two overlapping stores.
                unsafe {
                    _mm_storeu_si128(ptr.cast(), _mm256_castsi256_si128(value));
                    _mm_storeu_si128(ptr.add(10).cast(), _mm256_extracti128_si256::<1>(value));
                }
            };
            while wide_32 - done_16 / 2 >= 4 {
                // Load all four vectors before writing in place.
                let lanes: [(__m256i, __m256i); 4] = core::array::from_fn(|i| {
                    // SAFETY: The batch has four complete vectors.
                    unpack(unsafe { _mm256_loadu_si256(in_ptr.add(i * 32).cast()) })
                });
                // Check the combined mask before storing the batch.
                if invalid(_mm256_or_si256(
                    _mm256_or_si256(lanes[0].0, lanes[1].0),
                    _mm256_or_si256(lanes[2].0, lanes[3].0),
                )) {
                    for (flag, value) in lanes {
                        if invalid(flag) {
                            return done_16;
                        }
                        // SAFETY: All inputs were loaded. Each output has space for the wide
                        // stores.
                        unsafe {
                            put(out_ptr, value);
                            out_ptr = out_ptr.add(20);
                        }
                        done_16 += 2;
                    }
                    unreachable!();
                }
                // SAFETY: All wide stores fit, and the input advances faster than the output.
                unsafe {
                    for (i, (_, value)) in lanes.into_iter().enumerate() {
                        put(out_ptr.add(i * 20), value);
                    }
                    in_ptr = in_ptr.add(128);
                    out_ptr = out_ptr.add(80);
                }
                done_16 += 8;
            }
        }
        for _ in done_16 / 2..wide_32 {
            // SAFETY: Each wide chunk has 32 readable bytes and 26 writable bytes. Its input
            // is fully loaded before the write, so in-place decoding cannot overtake the input.
            let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
            let Some(res) = decode(v) else {
                return done_16;
            };
            let lo = _mm256_castsi256_si128(res);
            let hi = _mm256_extracti128_si256::<1>(res);
            // SAFETY: The wide chunk count bounds both stores and pointer advances.
            unsafe {
                _mm_storeu_si128(out_ptr.cast(), lo);
                _mm_storeu_si128(out_ptr.add(10).cast(), hi);
                in_ptr = in_ptr.add(32);
                out_ptr = out_ptr.add(20);
            }
            done_16 += 2;
        }

        // Only the final full chunk can have fewer than 26 writable bytes remaining.
        if wide_32 < chunks_32 {
            // SAFETY: One remaining chunk guarantees 32 readable and 20 writable bytes.
            let v = unsafe { _mm256_loadu_si256(in_ptr.cast()) };
            let Some(res) = decode(v) else {
                return done_16;
            };
            // SAFETY: The exact store writes 20 bytes, after all 32 input bytes were read.
            unsafe {
                store_20_avx2(out_ptr, res);
                in_ptr = in_ptr.add(32);
                out_ptr = out_ptr.add(20);
            }
            done_16 += 2;
        }
    }

    if done_16 < chunks_16 {
        let mask_0f = _mm_set1_epi8(0x0f);
        let mul_0120 = _mm_set1_epi16(0x0120);
        let pack_weights = _mm_setr_epi32(0x0010_4000, 0x0001_0400, 0x0010_4000, 0x0001_0400);
        let zero = _mm_setzero_si128();
        // SAFETY: `done_16 < chunks_16` guarantees 16 readable bytes at `in_ptr`.
        let v = unsafe { _mm_loadu_si128(in_ptr.cast()) };
        if let Some(res) = decode_chunk_16::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
            v,
            hi_128,
            lo_128,
            roll_128,
            shuf_128,
            mask_0f,
            mul_0120,
            pack_weights,
            zero,
        ) {
            // SAFETY: `done_16 < chunks_16` guarantees 10 writable bytes at `out_ptr` (and 16 when
            // `spare >= 16`), this chunk's input was already loaded, and AVX2
            // implies SSSE3.
            unsafe {
                if spare >= 16 {
                    _mm_storeu_si128(out_ptr.cast(), res);
                } else {
                    store_10_ssse3(out_ptr, res);
                }
            }
            done_16 += 1;
        }
    }

    done_16
}
