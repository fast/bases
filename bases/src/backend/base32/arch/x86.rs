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
#[cfg(any(feature = "std", target_feature = "avx2"))]
use core::array;
use core::mem::MaybeUninit;
use core::ptr;

use x86_arch::__m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::__m256i;
use x86_arch::_mm_add_epi8;
use x86_arch::_mm_adds_epu8;
use x86_arch::_mm_and_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_blendv_epi8;
use x86_arch::_mm_cmpeq_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_cmpgt_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_cvtsi32_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_cvtsi128_si32;
use x86_arch::_mm_extract_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_insert_epi8;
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
use x86_arch::_mm_unpacklo_epi64;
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
use crate::backend::simd::X86Token;
use crate::backend::simd::simd_fn;

const ROLL_STD: [i8; 16] = [0, 0, 0, -24, -65, -65, -97, -97, 0, 0, 0, 0, 0, 0, 0, 0];
const ROLL_HEX: [i8; 16] = [0, 0, 0, -48, -55, -55, -87, -87, 0, 0, 0, 0, 0, 0, 0, 0];

#[inline]
pub fn encode<const EXTENDED_HEX: bool, const PADDED: bool, const UPPERCASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Option<(usize, usize)> {
    let min_input = if PADDED { 6 } else { 10 };
    if input.len() < min_input {
        return Some((0, 0));
    }

    match X86Token::detect() {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        Some(X86Token::Avx2(token)) if input.len() < 10 => Some(encode_partial::<
            EXTENDED_HEX,
            UPPERCASE,
        >(token, input, output)),
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        Some(X86Token::Avx2(token)) => {
            Some(encode_avx2::<EXTENDED_HEX, UPPERCASE>(token, input, output))
        }
        #[cfg(not(target_feature = "avx2"))]
        Some(X86Token::Ssse3(token)) => Some(encode_ssse3::<EXTENDED_HEX, UPPERCASE>(
            token, input, output,
        )),
        None => None,
    }
}

#[inline]
pub fn decode<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Option<(usize, usize)> {
    let out_len = output.len();
    // SAFETY: The slices are disjoint and supply the indicated lengths.
    unsafe {
        decode_blocks::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
            input.as_ptr(),
            input.len(),
            output.as_mut_ptr().cast(),
            out_len,
        )
    }
}

#[inline]
pub fn decode_in_place<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    buf: &mut [u8],
    complete_len: usize,
    required: usize,
) -> (usize, usize) {
    let in_len = complete_len.min(buf.len());
    let out_len = required.min(buf.len());
    let ptr = buf.as_mut_ptr();
    // SAFETY: Both ranges start at the same address and lie within `buf`.
    unsafe {
        decode_blocks::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
            ptr.cast_const(),
            in_len,
            ptr,
            out_len,
        )
    }
    .unwrap_or((0, 0))
}

/// # Safety
///
/// The input must be readable for `in_len` bytes and the output writable for `out_len` bytes.
/// The buffers must be disjoint or start at the same address.
#[inline]
unsafe fn decode_blocks<
    const EXTENDED_HEX: bool,
    const UPPERCASE: bool,
    const STRICT_CASE: bool,
>(
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
) -> Option<(usize, usize)> {
    let quanta = (in_len / 8).min(out_len / 5);
    if quanta == 0 {
        return Some((0, 0));
    }

    let done = match X86Token::detect()? {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        X86Token::Avx2(_) => {
            // Two prefix blocks and four batched blocks each consume four quanta.
            // SAFETY: The token proves AVX2 support. All quanta fit in both buffers.
            unsafe {
                if quanta >= 24 {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, true>(
                        in_ptr, out_ptr, quanta, out_len,
                    )
                } else {
                    decode_avx2::<EXTENDED_HEX, UPPERCASE, STRICT_CASE, false>(
                        in_ptr, out_ptr, quanta, out_len,
                    )
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        X86Token::Ssse3(_) => {
            // SAFETY: The token proves SSSE3 support. This kernel processes two groups at a time.
            unsafe {
                2 * decode_ssse3::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(
                    in_ptr,
                    out_ptr,
                    quanta / 2,
                    out_len,
                )
            }
        }
    };
    Some((done * 8, done * 5))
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
    // Use powers of two plus one to keep LLVM from replacing PMULHUW with shifts and packing.
    // After masking, each power-of-two product is a multiple of 2^16, so adding the masked
    // input changes only the low 16 bits.
    let even_mul = _mm_setr_epi16(
        0x0021, 0x0081, 0x0201, 0x0801, 0x0021, 0x0081, 0x0201, 0x0801,
    );
    let odd_mask = _mm_setr_epi16(
        0x07C0, 0x01F0, 0x007C, 0x001F, 0x07C0, 0x01F0, 0x007C, 0x001F,
    );
    let odd_mul = _mm_setr_epi16(
        0x0004, 0x0010, 0x0040, 0x0100, 0x0004, 0x0010, 0x0040, 0x0100,
    );

    // Saturating subtraction maps every letter to slot zero.
    let letter = if UPPERCASE { b'A' } else { b'a' } as i8;
    let (cutoff, letter_offset, digit_offset) = if EXTENDED_HEX {
        (10, letter - 10, b'0' as i8)
    } else {
        (25, letter, b'2' as i8 - 26)
    };
    let mut offsets = [digit_offset; 16];
    offsets[0] = letter_offset;

    (
        w_shuf,
        even_mask,
        even_mul,
        odd_mask,
        odd_mul,
        _mm_set1_epi8(cutoff),
        load_16_i8(&offsets),
    )
}

#[inline]
#[target_feature(enable = "ssse3")]
fn encode_chunk_16<const EXTENDED_HEX: bool, const UPPERCASE: bool>(raw: __m128i) -> __m128i {
    let (w_shuf, even_mask, even_mul, odd_mask, odd_mul, cutoff, offset_lut) =
        encode_128_consts::<EXTENDED_HEX, UPPERCASE>();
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
    // SAFETY: The array supplies eight bytes for the low half.
    let low = unsafe { _mm_loadl_epi64(block.as_ptr().cast()) };
    let high = i16::from_le_bytes([block[8], block[9]]);
    let raw = _mm_insert_epi16::<4>(low, i32::from(high));
    let ascii = encode_chunk_16::<EXTENDED_HEX, UPPERCASE>(raw);
    // SAFETY: The destination is a complete sixteen-byte array.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), ascii) };
}

simd_fn! {
    #[cfg(any(feature = "std", target_feature = "avx2"))]
    fn encode_partial<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
        _token: Avx2Token,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (usize, usize) {
        let n = input.len();
        if !(6..10).contains(&n) {
            return (0, 0);
        }
        let Some(out) = output.first_chunk_mut::<16>() else {
            return (0, 0);
        };
        // Six to nine bytes produce two padded quanta. Place the first five
        // bytes at the start and align the final one to four immediately after them.
        let [a, b, c, d, e] = *input.first_chunk::<5>().expect("at least six bytes");
        let last = u32::from_le_bytes(*input.last_chunk::<4>().expect("at least four bytes"));
        let tail = last >> ((9 - n) * 8);
        let lo = _mm_cvtsi32_si128(i32::from_le_bytes([a, b, c, d]));
        let high = _mm_cvtsi32_si128(tail as i32);
        let prefix = _mm_insert_epi8::<4>(lo, i32::from(e));
        let raw = _mm_or_si128(prefix, _mm_slli_si128::<5>(high));
        let ascii = encode_chunk_16::<EXTENDED_HEX, UPPERCASE>(raw);
        // A symbol is present if its first bit falls inside the input.
        let bits = n * 8;
        let positions = _mm_setr_epi8(0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75);
        let valid = _mm_cmpgt_epi8(_mm_set1_epi8(bits as i8), positions);
        let padded = _mm_blendv_epi8(_mm_set1_epi8(b'=' as i8), ascii, valid);
        // SAFETY: The destination has space for all sixteen bytes.
        unsafe {
            _mm_storeu_si128(out.as_mut_ptr().cast(), padded);
        }
        (n, 16)
    }
}

simd_fn! {
    #[cfg(not(target_feature = "avx2"))]
    fn encode_ssse3<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
        _token: Ssse3Token,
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

        for i in 0..chunks {
            // SAFETY: The chunk count leaves six extra input bytes for the last load.
            let raw = unsafe { _mm_loadu_si128(input.as_ptr().add(i * 10).cast()) };
            let ascii = encode_chunk_16::<EXTENDED_HEX, UPPERCASE>(raw);
            // SAFETY: Each chunk has sixteen writable bytes.
            unsafe { _mm_storeu_si128(output.as_mut_ptr().add(i * 16).cast(), ascii) };
        }
        (chunks * 10, chunks * 16)
    }
}

simd_fn! {
    #[cfg(any(feature = "std", target_feature = "avx2"))]
    fn encode_avx2<const EXTENDED_HEX: bool, const UPPERCASE: bool>(
        _token: Avx2Token,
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
            debug_assert!(q <= quanta - 4);
            // SAFETY: Four quanta contain 20 bytes starting at 5 * q.
            let raw = unsafe {
                let src = in_ptr.add(q * 5);
                let lo = _mm_loadu_si128(src.cast());
                let hi = _mm_loadu_si128(src.add(4).cast());
                _mm256_set_m128i(hi, lo)
            };
            let ascii = encode(raw, edge_shuf);
            // SAFETY: Each of the four quanta has eight output bytes.
            unsafe { _mm256_storeu_si256(out_ptr.add(q * 8).cast(), ascii) };
        };
        encode_edge(0);
        if chunks > 1 {
            let last = chunks - 1;
            for chunk in 1..last {
                // SAFETY: Each interior block has six readable bytes on either side.
                let raw = unsafe { _mm256_loadu_si256(in_ptr.add(chunk * 20 - 6).cast()) };
                let ascii = encode(raw, shuf);
                // SAFETY: Each block has 32 writable bytes.
                unsafe { _mm256_storeu_si256(out_ptr.add(chunk * 32).cast(), ascii) };
            }
            encode_edge(last * 4);
        }
        if !quanta.is_multiple_of(4) {
            encode_edge(quanta - 4);
        }

        (quanta * 5, quanta * 8)
    }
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
fn hex_correction<const UPPERCASE: bool>() -> (i8, i8, __m128i) {
    // Letters saturate to slot 0. Subtracting the bias from a wrapped digit
    // maps '0' to 0x71 and '9' to 0x7a, i.e. shuffle slots 1 through 10.
    let letter = if UPPERCASE { b'A' } else { b'a' } as i8;
    let bias = (256 + i16::from(b'0') - i16::from(letter) - 0x71) as i8;
    let d = -(b'0' as i8);
    let x = i8::MIN;
    let table = _mm_setr_epi8(10 - letter, d, d, d, d, d, d, d, d, d, d, x, x, x, x, x);
    (letter, bias, table)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn pack_weights() -> __m128i {
    // Four ten-bit pairs form five bytes. Leave the first 20 bits shifted
    // left by four to make room for the top nibble of the second 20 bits.
    _mm_setr_epi32(0x0010_4000, 0x0001_0400, 0x0010_4000, 0x0001_0400)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_chunk_16<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    v: __m128i,
) -> Option<__m128i> {
    let (hi_mask, lo_mask, roll_tbl, pack_shuf) =
        decode_128_tables::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>();
    let vals = if EXTENDED_HEX && STRICT_CASE {
        let (letter, bias, correction) = hex_correction::<UPPERCASE>();
        let shifted = _mm_sub_epi8(v, _mm_set1_epi8(letter));
        let key = _mm_subs_epu8(shifted, _mm_set1_epi8(bias));
        let ranks = _mm_add_epi8(v, _mm_shuffle_epi8(correction, key));
        // Adding 96 sets the sign bit exactly when a rank is above 31.
        if _mm_movemask_epi8(_mm_adds_epu8(ranks, _mm_set1_epi8(96))) != 0 {
            return None;
        }
        ranks
    } else {
        let mask_0f = _mm_set1_epi8(0x0f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let lo = _mm_and_si128(v, mask_0f);
        let chk = _mm_and_si128(_mm_shuffle_epi8(hi_mask, hi), _mm_shuffle_epi8(lo_mask, lo));
        if _mm_movemask_epi8(_mm_cmpeq_epi8(chk, _mm_setzero_si128())) != 0 {
            return None;
        }
        _mm_add_epi8(v, _mm_shuffle_epi8(roll_tbl, hi))
    };
    let merged10 = _mm_maddubs_epi16(vals, _mm_set1_epi16(0x0120));
    let packed20 = _mm_madd_epi16(merged10, pack_weights());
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
    in_ptr: *const u8,
    out_ptr: *mut u8,
    chunks: usize,
    out_len: usize,
) -> usize {
    let wide_chunks = (out_len.saturating_sub(6) / 10).min(chunks);
    let decode = |i: usize| {
        debug_assert!(i < chunks);
        // SAFETY: Each complete chunk has 16 readable bytes.
        let v = unsafe { _mm_loadu_si128(in_ptr.add(i * 16).cast()) };
        decode_chunk_16::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(v)
    };
    for i in 0..wide_chunks {
        let Some(value) = decode(i) else {
            return i;
        };
        // SAFETY: The store fits within out_len and ends before the next unread chunk.
        unsafe { _mm_storeu_si128(out_ptr.add(i * 10).cast(), value) };
    }

    // Only the last chunk can lack space for a wide store.
    if wide_chunks < chunks {
        let Some(value) = decode(wide_chunks) else {
            return wide_chunks;
        };
        // SAFETY: The last input chunk was read and its exact output fits.
        unsafe { store_10_ssse3(out_ptr.add(wide_chunks * 10), value) };
    }
    chunks
}

#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
fn decode_ranks_32<const EXTENDED_HEX: bool, const UPPERCASE: bool, const STRICT_CASE: bool>(
    v: __m256i,
) -> __m256i {
    if EXTENDED_HEX {
        // Mixed-case Base32hex uses the two nibble tables instead.
        let (letter, bias, correction) = hex_correction::<UPPERCASE>();
        let shifted = _mm256_sub_epi8(v, _mm256_set1_epi8(letter));
        let key = _mm256_subs_epu8(shifted, _mm256_set1_epi8(bias));
        return _mm256_add_epi8(
            v,
            _mm256_shuffle_epi8(_mm256_set_m128i(correction, correction), key),
        );
    }

    let digits = _mm256_adds_epu8(
        _mm256_subs_epi8(v, _mm256_set1_epi8(b'2' as i8)),
        _mm256_set1_epi8(26),
    );
    let letter_input = if STRICT_CASE {
        v
    } else {
        _mm256_or_si256(v, _mm256_set1_epi8(0x20))
    };
    // Move the first allowed letter to 102, so that the last maps to i8::MAX.
    let first = if STRICT_CASE && UPPERCASE { b'A' } else { b'a' } as i8;
    let bias = 102 - first;
    let letters = _mm256_subs_epi8(
        _mm256_add_epi8(letter_input, _mm256_set1_epi8(bias)),
        _mm256_set1_epi8(102),
    );
    // Only a valid letter or digit has a rank below 32.
    _mm256_min_epu8(digits, letters)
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
/// AVX2 must be enabled and `out_ptr` must be writable for 26 bytes.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_wide_avx2(out_ptr: *mut u8, res: __m256i) {
    // SAFETY: The two 16-byte writes cover bytes 0..26. Only the first 20 bytes count as output.
    unsafe {
        _mm_storeu_si128(out_ptr.cast(), _mm256_castsi256_si128(res));
        _mm_storeu_si128(out_ptr.add(10).cast(), _mm256_extracti128_si256::<1>(res));
    }
}

/// # Safety
///
/// Requires AVX2, eight readable bytes per quantum and an output buffer of
/// `out_len` bytes with at least five bytes per quantum. The buffers must be
/// disjoint or start at the same address.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2<
    const EXTENDED_HEX: bool,
    const UPPERCASE: bool,
    const STRICT_CASE: bool,
    const BATCH: bool,
>(
    in_ptr: *const u8,
    out_ptr: *mut u8,
    quanta: usize,
    out_len: usize,
) -> usize {
    // Each full AVX2 block consumes four 8-character quanta and produces 20 bytes.
    // Count whole blocks until the tail, then report progress in quanta.
    let blocks = quanta / 4;
    let full_quanta = blocks * 4;
    if quanta >= 2 {
        // Only the last full block may lack the six extra bytes for a wide store.
        // With no full blocks, at least two quanta give us ten spare bytes.
        let spare = out_len - blocks * 20;
        let wide_blocks = blocks - usize::from(spare < 6);
        let (hi_128, lo_128, roll_128, shuf_128) =
            decode_128_tables::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>();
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
        let weights = pack_weights();
        let pack_weights = _mm256_set_m128i(weights, weights);

        let mixed_hex = |v| {
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let required = _mm256_shuffle_epi8(hi_mask, hi);
            let allowed = _mm256_shuffle_epi8(lo_mask, v);
            let vals = _mm256_add_epi8(v, _mm256_shuffle_epi8(roll_tbl, hi));
            (allowed, required, vals)
        };
        let pack = |vals| {
            let merged10 = _mm256_maddubs_epi16(vals, mul_0120);
            let packed20 = _mm256_madd_epi16(merged10, pack_weights);
            let q = _mm256_or_si256(packed20, _mm256_srli_epi64::<48>(packed20));
            _mm256_shuffle_epi8(q, pack_shuf)
        };
        let decode = |v| {
            let vals = if EXTENDED_HEX && !STRICT_CASE {
                let (allowed, required, vals) = mixed_hex(v);
                if _mm256_testc_si256(allowed, required) == 0 {
                    return None;
                }
                vals
            } else {
                let vals = decode_ranks_32::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(v);
                let invalid = if EXTENDED_HEX {
                    _mm256_testz_si256(vals, _mm256_set1_epi8(-32)) == 0
                } else {
                    _mm256_movemask_epi8(_mm256_adds_epu8(vals, _mm256_set1_epi8(96))) != 0
                };
                if invalid {
                    return None;
                }
                vals
            };
            Some(pack(vals))
        };

        let load = |block: usize| {
            debug_assert!(block < blocks);
            // SAFETY: Every full block contains 32 readable bytes.
            unsafe { _mm256_loadu_si256(in_ptr.add(block * 32).cast()) }
        };
        let store = |block: usize, value| {
            debug_assert!(block < wide_blocks);
            // SAFETY: Each wide block has 26 writable bytes. Load its 32 input bytes first
            // to keep the write behind unread input even when the buffers share a start.
            unsafe { store_wide_avx2(out_ptr.add(block * 20), value) }
        };
        let decode_wide = |block| {
            let Some(value) = decode(load(block)) else {
                return false;
            };
            store(block, value);
            true
        };
        let mut block = 0;
        if BATCH {
            // Reject early errors before loading a full batch.
            while block < wide_blocks.min(2) {
                if !decode_wide(block) {
                    return block * 4;
                }
                block += 1;
            }

            // Combine four validation masks before testing them. For rank-based decoding
            // the high three bits of each byte indicate an invalid symbol.
            let unpack = |v| {
                if EXTENDED_HEX && !STRICT_CASE {
                    let (allowed, required, vals) = mixed_hex(v);
                    (_mm256_andnot_si256(allowed, required), pack(vals))
                } else {
                    let vals = decode_ranks_32::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(v);
                    (vals, pack(vals))
                }
            };
            let invalid = |bits: __m256i| {
                if EXTENDED_HEX && !STRICT_CASE {
                    _mm256_testz_si256(bits, bits) == 0
                } else {
                    _mm256_testz_si256(bits, _mm256_set1_epi8(-32)) == 0
                }
            };
            while block + 4 <= wide_blocks {
                // Load all four blocks before writing in place.
                let lanes: [(__m256i, __m256i); 4] = array::from_fn(|i| unpack(load(block + i)));
                let first = _mm256_or_si256(lanes[0].0, lanes[1].0);
                let second = _mm256_or_si256(lanes[2].0, lanes[3].0);
                if invalid(_mm256_or_si256(first, second)) {
                    // Commit only the prefix before the first invalid block.
                    for (_, value) in lanes.into_iter().take_while(|(bits, _)| !invalid(*bits)) {
                        store(block, value);
                        block += 1;
                    }
                    return block * 4;
                }
                for (i, (_, value)) in lanes.into_iter().enumerate() {
                    store(block + i, value);
                }
                block += 4;
            }
        }
        while block < wide_blocks {
            if !decode_wide(block) {
                return block * 4;
            }
            block += 1;
        }
        if block < blocks {
            let Some(value) = decode(load(block)) else {
                return block * 4;
            };
            // SAFETY: The final block has 20 writable bytes and was loaded above.
            unsafe { store_20_avx2(out_ptr.add(block * 20), value) };
        }

        if quanta - full_quanta >= 2 {
            // SAFETY: The first and last two quanta of the tail each hold 16 bytes.
            let (a, b) = unsafe {
                (
                    _mm_loadu_si128(in_ptr.add(full_quanta * 8).cast()),
                    _mm_loadu_si128(in_ptr.add((quanta - 2) * 8).cast()),
                )
            };
            let Some(res) = decode(_mm256_set_m128i(b, a)) else {
                return full_quanta;
            };
            // SAFETY: Both inputs have been read. Overlapping output bytes are equal.
            unsafe {
                store_10_ssse3(out_ptr.add(full_quanta * 5), _mm256_castsi256_si128(res));
                store_10_ssse3(
                    out_ptr.add((quanta - 2) * 5),
                    _mm256_extracti128_si256::<1>(res),
                );
            }
            return quanta;
        }
    }

    if full_quanta < quanta {
        // SAFETY: One complete eight-byte quantum remains. Duplicate it to
        // reuse the sixteen-byte validator without reading past the input.
        let x = unsafe { _mm_loadl_epi64(in_ptr.add(full_quanta * 8).cast()) };
        let v = _mm_unpacklo_epi64(x, x);
        if let Some(res) = decode_chunk_16::<EXTENDED_HEX, UPPERCASE, STRICT_CASE>(v) {
            // SAFETY: This quantum has five output bytes and was loaded above.
            unsafe {
                let dst = out_ptr.add(full_quanta * 5);
                ptr::write_unaligned(dst.cast::<i32>(), _mm_cvtsi128_si32(res));
                dst.add(4).write(_mm_extract_epi16::<2>(res) as u8);
            }
            return quanta;
        }
    }
    full_quanta
}
