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

//! x86 / x86_64 SSSE3 and AVX2 Base64 kernels.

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
use x86_arch::_mm_and_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_blend_epi16;
use x86_arch::_mm_cmpeq_epi8;
use x86_arch::_mm_cmpgt_epi8;
use x86_arch::_mm_cvtsi128_si32;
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
use x86_arch::_mm_set1_epi32;
use x86_arch::_mm_setr_epi8;
use x86_arch::_mm_setzero_si128;
use x86_arch::_mm_shuffle_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm_slli_si128;
use x86_arch::_mm_srli_epi16;
use x86_arch::_mm_srli_si128;
use x86_arch::_mm_storel_epi64;
use x86_arch::_mm_storeu_si128;
use x86_arch::_mm_sub_epi8;
use x86_arch::_mm_subs_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_add_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_and_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_andnot_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_castsi256_si128;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_cmpgt_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_extracti128_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_loadu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_madd_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_maddubs_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_mulhi_epu16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_mullo_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_or_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_permutevar8x32_epi32;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set_m128i;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_set1_epi32;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_setr_epi32;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_shuffle_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_srli_epi16;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_storeu_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_sub_epi8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_subs_epu8;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_testc_si256;
#[cfg(any(feature = "std", target_feature = "avx2"))]
use x86_arch::_mm256_testz_si256;

use crate::backend::base64::HI_MASK;
use crate::backend::base64::LO_MASK_STD;
use crate::backend::base64::LO_MASK_URL;
use crate::backend::simd::X86Token;
use crate::backend::simd::simd_fn;

const ROLL_STD: [i8; 16] = [0, 0, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0];
const ROLL_URL: [i8; 16] = [0, 0, 17, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0];

#[cfg(any(feature = "std", target_feature = "avx2"))]
const REQUIRED_STD: [u8; 16] = [
    128, 128, 64, 32, 16, 8, 16, 8, 128, 128, 128, 128, 128, 128, 128, 128,
];
#[cfg(any(feature = "std", target_feature = "avx2"))]
const ALLOWED_STD: [u8; 16] = [
    40, 56, 56, 56, 56, 56, 56, 56, 56, 56, 25, 81, 17, 17, 17, 80,
];
#[cfg(any(feature = "std", target_feature = "avx2"))]
const DELTA_STD: [i8; 16] = [
    0, 0, 16, 19, -65, -65, -71, -71, 0, 0, 0, 4, -65, -65, -71, -71,
];
#[cfg(any(feature = "std", target_feature = "avx2"))]
const REQUIRED_URL: [u8; 16] = [
    128, 128, 64, 1, 32, 16, 32, 8, 128, 128, 128, 128, 128, 128, 128, 128,
];
#[cfg(any(feature = "std", target_feature = "avx2"))]
const ALLOWED_URL: [u8; 16] = [
    25, 57, 57, 57, 57, 57, 57, 57, 57, 57, 56, 32, 32, 96, 32, 48,
];
#[cfg(any(feature = "std", target_feature = "avx2"))]
const DELTA_URL: [i8; 16] = [
    0, 0, 17, 0, -65, -32, -71, 0, 0, 0, 0, 4, -65, -65, -71, -71,
];

#[inline]
pub fn encode<const URL_SAFE_ALPHABET: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    if input.len() < 12 || output.len() < 16 {
        return (0, 0);
    }

    match X86Token::detect() {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        Some(X86Token::Avx2(token)) => encode_avx2::<URL_SAFE_ALPHABET>(token, input, output),
        #[cfg(not(target_feature = "avx2"))]
        Some(X86Token::Ssse3(token)) => encode_ssse3::<URL_SAFE_ALPHABET>(token, input, output),
        None => (0, 0),
    }
}

#[inline]
pub fn decode<const URL_SAFE_ALPHABET: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize, bool) {
    let out_len = output.len();
    // SAFETY: The disjoint slices provide the specified readable and writable lengths.
    unsafe {
        decode_blocks::<URL_SAFE_ALPHABET>(
            input.as_ptr(),
            input.len(),
            output.as_mut_ptr().cast(),
            out_len,
        )
    }
}

#[inline]
pub fn decode_in_place<const URL_SAFE_ALPHABET: bool>(
    buf: &mut [u8],
    complete_len: usize,
    required: usize,
) -> (usize, usize, bool) {
    let in_len = complete_len.min(buf.len());
    let out_len = required.min(buf.len());
    let ptr = buf.as_mut_ptr();
    // SAFETY: Both ranges start at the same address and lie within the buffer.
    unsafe { decode_blocks::<URL_SAFE_ALPHABET>(ptr.cast_const(), in_len, ptr, out_len) }
}

/// # Safety
///
/// Provide `in_len` readable bytes and `out_len` writable bytes. The buffers must be
/// disjoint or share their start.
#[inline]
unsafe fn decode_blocks<const URL_SAFE_ALPHABET: bool>(
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
) -> (usize, usize, bool) {
    let chunks_16 = (in_len / 16).min(out_len / 12);
    if chunks_16 == 0 {
        return (0, 0, false);
    }

    let (done_16, had_invalid) = match X86Token::detect() {
        #[cfg(any(feature = "std", target_feature = "avx2"))]
        Some(X86Token::Avx2(_)) => {
            // Keep the four-vector validation loop out of the short-input path.
            // SAFETY: The token confirms AVX2 support. Each chunk has 16 readable bytes
            // and 12 writable bytes. Both loops check spare capacity for wide stores.
            unsafe {
                if chunks_16 < 24 {
                    decode_avx2::<URL_SAFE_ALPHABET, false>(in_ptr, out_ptr, chunks_16, out_len)
                } else {
                    decode_avx2::<URL_SAFE_ALPHABET, true>(in_ptr, out_ptr, chunks_16, out_len)
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        Some(X86Token::Ssse3(_)) => {
            // SAFETY: The token confirms SSSE3 support and the chunk count fits both buffers.
            unsafe { decode_ssse3::<URL_SAFE_ALPHABET>(in_ptr, out_ptr, chunks_16, out_len) }
        }
        None => (0, false),
    };

    (done_16 * 16, done_16 * 12, had_invalid)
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
fn encode_128_consts<const URL_SAFE_ALPHABET: bool>() -> (
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
) {
    let shuf = _mm_setr_epi8(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
    let mask0 = _mm_set1_epi32(0x0FC0_FC00);
    // Use powers of two plus one to keep LLVM from replacing PMULHUW with shifts and packing.
    // After masking, each power-of-two product is a multiple of 2^16, so adding the masked
    // input changes only the low 16 bits.
    let mul0 = _mm_set1_epi32(0x0401_0041);
    let mask1 = _mm_set1_epi32(0x003F_03F0);
    // Keep PMULLW for the low half too. The mask clears the low four bits,
    // so multiplying by the extra 2^12 contributes zero modulo 2^16.
    let mul1 = _mm_set1_epi32(0x0100_1010);
    let c51 = _mm_set1_epi8(51);
    let c25 = _mm_set1_epi8(25);
    let offset_lut = if URL_SAFE_ALPHABET {
        _mm_setr_epi8(
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 0, 0,
        )
    } else {
        _mm_setr_epi8(
            65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 0, 0,
        )
    };
    (shuf, mask0, mul0, mask1, mul1, c51, c25, offset_lut)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn encode_chunk_12<const URL_SAFE_ALPHABET: bool>(raw: __m128i) -> __m128i {
    let (shuf, mask0, mul0, mask1, mul1, c51, c25, offset_lut) =
        encode_128_consts::<URL_SAFE_ALPHABET>();
    let w = _mm_shuffle_epi8(raw, shuf);
    let t0 = _mm_mulhi_epu16(_mm_and_si128(w, mask0), mul0);
    let t1 = _mm_mullo_epi16(_mm_and_si128(w, mask1), mul1);
    let indices = _mm_or_si128(t0, t1);
    let result = _mm_subs_epu8(indices, c51);
    // Map A-Z to slot 0, a-z to slot 1, and the remaining symbols to slots 2-13.
    let key = _mm_sub_epi8(result, _mm_cmpgt_epi8(indices, c25));
    _mm_add_epi8(indices, _mm_shuffle_epi8(offset_lut, key))
}

simd_fn! {
    #[cfg(not(target_feature = "avx2"))]
    fn encode_ssse3<const URL_SAFE_ALPHABET: bool>(
        _token: Ssse3Token,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (usize, usize) {
        if input.len() < 16 {
            return (0, 0);
        }
        let chunks = ((input.len() - 4) / 12).min(output.len() / 16);
        if chunks == 0 {
            return (0, 0);
        }

        let (outputs, _) = output.as_chunks_mut::<16>();
        for (i, out) in outputs[..chunks].iter_mut().enumerate() {
            // SAFETY: The chunk count reserves four bytes beyond each twelve-byte group.
            let raw = unsafe { _mm_loadu_si128(input.as_ptr().add(i * 12).cast()) };
            let ascii = encode_chunk_12::<URL_SAFE_ALPHABET>(raw);
            // SAFETY: Each output array contains exactly sixteen writable bytes.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), ascii) };
        }
        (chunks * 12, chunks * 16)
    }
}

simd_fn! {
    #[cfg(any(feature = "std", target_feature = "avx2"))]
    fn encode_avx2<const URL_SAFE_ALPHABET: bool>(
        _token: Avx2Token,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> (usize, usize) {
        let groups = (input.len() / 3).min(output.len() / 4);
        let chunks = groups / 8;
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr().cast::<u8>();
        if chunks == 0 {
            if groups < 4 {
                return (0, 0);
            }
            // Each window covers exactly four complete groups, including the last one.
            let small = |q: usize| {
                let bytes = input[q * 3..].first_chunk::<12>().expect("four complete groups");
                // SAFETY: Both eight-byte loads fit within the twelve-byte window.
                let (low, high) = unsafe {
                    (_mm_loadl_epi64(bytes.as_ptr().cast()), _mm_loadl_epi64(bytes.as_ptr().add(4).cast()))
                };
                let raw = _mm_blend_epi16::<0x30>(low, _mm_slli_si128::<4>(high));
                let ascii = encode_chunk_12::<URL_SAFE_ALPHABET>(raw);
                // SAFETY: Both calls satisfy q + 4 <= groups, so the store fits.
                unsafe { _mm_storeu_si128(out_ptr.add(q * 4).cast(), ascii) };
            };
            small(0);
            if groups > 4 {
                small(groups - 4);
            }
        } else {
            let (sh_128, m0_128, ml0_128, m1_128, ml1_128, c51_128, c25_128, lut_128) =
                encode_128_consts::<URL_SAFE_ALPHABET>();
            let low_shuf = _mm_add_epi8(sh_128, _mm_set1_epi8(4));
            let shuf = _mm256_set_m128i(sh_128, low_shuf);
            let edge_shuf = _mm256_set_m128i(low_shuf, sh_128);
            let mask0 = _mm256_set_m128i(m0_128, m0_128);
            let mul0 = _mm256_set_m128i(ml0_128, ml0_128);
            let mask1 = _mm256_set_m128i(m1_128, m1_128);
            let mul1 = _mm256_set_m128i(ml1_128, ml1_128);
            let c51 = _mm256_set_m128i(c51_128, c51_128);
            let c25 = _mm256_set_m128i(c25_128, c25_128);
            let offset_lut = _mm256_set_m128i(lut_128, lut_128);

            let encode = |raw, layout| {
                let w = _mm256_shuffle_epi8(raw, layout);
                let t0 = _mm256_mulhi_epu16(_mm256_and_si256(w, mask0), mul0);
                let t1 = _mm256_mullo_epi16(_mm256_and_si256(w, mask1), mul1);
                let indices = _mm256_or_si256(t0, t1);
                let result = _mm256_subs_epu8(indices, c51);
                let key = _mm256_sub_epi8(result, _mm256_cmpgt_epi8(indices, c25));
                _mm256_add_epi8(indices, _mm256_shuffle_epi8(offset_lut, key))
            };
            // First and last blocks never read beyond their 24-byte inputs.
            let encode_edge = |q: usize| {
                debug_assert!(q <= groups - 8);
                // SAFETY: The two overlapping loads fit within eight complete groups.
                let (lo, hi) = unsafe {
                    let src = in_ptr.add(q * 3);
                    (_mm_loadu_si128(src.cast()), _mm_loadu_si128(src.add(8).cast()))
                };
                let ascii = encode(_mm256_set_m128i(hi, lo), edge_shuf);
                // SAFETY: Each caller passes q + 8 <= groups, so the store fits.
                unsafe { _mm256_storeu_si256(out_ptr.add(q * 4).cast(), ascii) };
            };

            encode_edge(0);
            if chunks > 1 {
                let last = chunks - 1;
                for chunk in 1..last {
                    // SAFETY: An interior load borrows four bytes from each adjacent block.
                    let raw = unsafe { _mm256_loadu_si256(in_ptr.add(chunk * 24 - 4).cast()) };
                    let ascii = encode(raw, shuf);
                    // SAFETY: Each complete chunk has 32 writable bytes.
                    unsafe { _mm256_storeu_si256(out_ptr.add(chunk * 32).cast(), ascii) };
                }
                encode_edge(last * 8);
            }

            if !groups.is_multiple_of(8) {
                encode_edge(groups - 8);
            }
        }
        (groups * 3, groups * 4)
    }
}

#[inline]
#[target_feature(enable = "ssse3")]
fn pack_shuffle() -> __m128i {
    _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1)
}

#[inline]
#[target_feature(enable = "ssse3")]
fn decode_chunk_16<const URL_SAFE_ALPHABET: bool>(v: __m128i) -> Option<__m128i> {
    let hi_mask = load_16(&HI_MASK);
    let lo_mask = load_16(if URL_SAFE_ALPHABET {
        &LO_MASK_URL
    } else {
        &LO_MASK_STD
    });
    let roll_tbl = load_16_i8(if URL_SAFE_ALPHABET {
        &ROLL_URL
    } else {
        &ROLL_STD
    });
    let pack_shuf = pack_shuffle();
    let special_ch = _mm_set1_epi8(if URL_SAFE_ALPHABET { b'_' } else { b'/' } as i8);
    let special_adj = _mm_set1_epi8(if URL_SAFE_ALPHABET { 33 } else { 3 });
    let mask_0f = _mm_set1_epi8(0x0f);
    let mul_0140 = _mm_set1_epi32(0x0140_0140);
    let mul_0001_1000 = _mm_set1_epi32(0x0001_1000);
    let zero = _mm_setzero_si128();

    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
    let lo = _mm_and_si128(v, mask_0f);
    let chk = _mm_and_si128(_mm_shuffle_epi8(hi_mask, hi), _mm_shuffle_epi8(lo_mask, lo));
    if _mm_movemask_epi8(_mm_cmpeq_epi8(chk, zero)) != 0 {
        return None;
    }

    let base = _mm_add_epi8(v, _mm_shuffle_epi8(roll_tbl, hi));
    let adj = _mm_and_si128(_mm_cmpeq_epi8(v, special_ch), special_adj);
    let vals = if URL_SAFE_ALPHABET {
        _mm_add_epi8(base, adj)
    } else {
        _mm_sub_epi8(base, adj)
    };
    let merged = _mm_maddubs_epi16(vals, mul_0140);
    let packed = _mm_madd_epi16(merged, mul_0001_1000);
    Some(_mm_shuffle_epi8(packed, pack_shuf))
}

/// # Safety
///
/// Caller must ensure `out_ptr` is valid for 12 writes and SSSE3 is enabled.
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn store_12_ssse3(out_ptr: *mut u8, res: __m128i) {
    let hi32 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(res));
    // SAFETY: Caller guarantees `out_ptr` is valid for 12 writes.
    unsafe {
        _mm_storel_epi64(out_ptr.cast(), res);
        ptr::write_unaligned(out_ptr.add(8).cast::<i32>(), hi32);
    }
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks * 16` reads, `out_ptr` is valid for
/// `out_len >= chunks * 12` writes, and SSSE3 is enabled. `out_ptr` must either not overlap
/// `in_ptr` or equal `in_ptr` (each iteration loads 16 input bytes before writing, and bounded
/// 16-byte stores satisfy `12k + 16 <= 16(k + 1)` so `out_ptr` never overtakes unread input).
#[cfg(not(target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn decode_ssse3<const URL_SAFE_ALPHABET: bool>(
    in_ptr: *const u8,
    out_ptr: *mut u8,
    chunks: usize,
    out_len: usize,
) -> (usize, bool) {
    let wide_chunks = (out_len.saturating_sub(4) / 12).min(chunks);
    let decode = |i: usize| {
        debug_assert!(i < chunks);
        // SAFETY: Each complete chunk has 16 readable bytes.
        let v = unsafe { _mm_loadu_si128(in_ptr.add(i * 16).cast()) };
        decode_chunk_16::<URL_SAFE_ALPHABET>(v)
    };
    for i in 0..wide_chunks {
        let Some(value) = decode(i) else {
            return (i, true);
        };
        // SAFETY: The store fits within out_len and ends before the next unread chunk.
        unsafe { _mm_storeu_si128(out_ptr.add(i * 12).cast(), value) };
    }

    // Only the last chunk can lack space for a wide store.
    if wide_chunks < chunks {
        let Some(value) = decode(wide_chunks) else {
            return (wide_chunks, true);
        };
        // SAFETY: The last input chunk was read and its exact output fits.
        unsafe { store_12_ssse3(out_ptr.add(wide_chunks * 12), value) };
    }
    (chunks, false)
}

/// # Safety
///
/// Requires AVX2 and 28 writable bytes. Only the first 24 bytes count as output.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_wide_avx2(dst: *mut u8, value: __m256i) {
    // SAFETY: The two 16-byte stores at offsets 0 and 12 fit in the caller's 28 bytes.
    unsafe {
        _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(value));
        _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256::<1>(value));
    }
}

/// # Safety
///
/// Caller must ensure `out_ptr` is valid for 24 writes and AVX2 is enabled.
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_24_avx2(out_ptr: *mut u8, res: __m256i) {
    let lo = _mm256_castsi256_si128(res);
    let hi = _mm256_extracti128_si256::<1>(res);
    // SAFETY: Caller guarantees `out_ptr` is valid for 24 writes.
    unsafe {
        _mm_storeu_si128(out_ptr.cast(), lo);
        _mm_storel_epi64(out_ptr.add(16).cast(), hi);
    }
}

/// # Safety
///
/// Caller must ensure `in_ptr` is valid for `chunks_16 * 16` reads, `out_ptr` is valid for
/// `out_len >= chunks_16 * 12` writes, and AVX2 is enabled. `out_ptr` must either not overlap
/// `in_ptr` or equal `in_ptr` (each iteration loads 32 or 16 input bytes before writing, and
/// wide stores satisfy `24k + 28 <= 32(k + 1)`. The last 16-byte block writes exactly 12 bytes).
#[cfg(any(feature = "std", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn decode_avx2<const URL_SAFE_ALPHABET: bool, const BATCH: bool>(
    in_ptr: *const u8,
    out_ptr: *mut u8,
    chunks_16: usize,
    out_len: usize,
) -> (usize, bool) {
    let chunks_32 = chunks_16 / 2;
    let mut done_16 = 0;
    // All full chunks have space for their exact output. The remainder covers the
    // overlap at the last full chunk and, when present, the final 16-byte input chunk.
    let spare = out_len - chunks_32 * 24;

    if chunks_32 > 0 {
        // Every earlier chunk has another full output block after it. Only the last
        // full chunk needs to check the remaining space for an overlapping store.
        let wide_32 = chunks_32 - usize::from(spare < 4);
        let (required, allowed, delta) = if URL_SAFE_ALPHABET {
            (&REQUIRED_URL, &ALLOWED_URL, &DELTA_URL)
        } else {
            (&REQUIRED_STD, &ALLOWED_STD, &DELTA_STD)
        };
        let required = load_16(required);
        let allowed = load_16(allowed);
        let delta = load_16_i8(delta);
        let hi_mask = _mm256_set_m128i(required, required);
        let lo_mask = _mm256_set_m128i(allowed, allowed);
        let roll_tbl = _mm256_set_m128i(delta, delta);
        let pack_shuf = _mm256_set_m128i(pack_shuffle(), pack_shuffle());
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mul_0140 = _mm256_set1_epi32(0x0140_0140);
        let mul_0001_1000 = _mm256_set1_epi32(0x0001_1000);
        // Each high nibble requires one bit from the low nibble's table entry.
        // Invalid rows require bit 7, which no column supplies. PSHUFB returns
        // zero for non-ASCII bytes. Reuse the column bits to choose the offset.
        let unpack = |v| {
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
            let required = _mm256_shuffle_epi8(hi_mask, hi);
            let allowed = _mm256_shuffle_epi8(lo_mask, v);
            let key = _mm256_or_si256(allowed, hi);
            let vals = _mm256_add_epi8(v, _mm256_shuffle_epi8(roll_tbl, key));
            let merged = _mm256_maddubs_epi16(vals, mul_0140);
            let packed = _mm256_madd_epi16(merged, mul_0001_1000);
            (allowed, required, _mm256_shuffle_epi8(packed, pack_shuf))
        };
        let decode = |v| {
            let (allowed, required, value) = unpack(v);
            (_mm256_testc_si256(allowed, required) != 0).then_some(value)
        };

        let store = |i: usize, value| {
            debug_assert!(i < wide_32);
            // SAFETY: Each wide block has 28 writable bytes and was loaded before this call.
            unsafe { store_wide_avx2(out_ptr.add(i * 24), value) };
        };
        let decode_wide = |i: usize| {
            // SAFETY: Both loops pass i < wide_32. The load precedes the overlapping
            // store and 24 * i + 28 <= 32 * (i + 1), including in-place decoding.
            let v = unsafe { _mm256_loadu_si256(in_ptr.add(i * 32).cast()) };
            let value = decode(v)?;
            store(i, value);
            Some(())
        };
        let mut done = 0;
        if BATCH {
            // Reject early errors before loading a full batch.
            while done < wide_32.min(4) {
                if decode_wide(done).is_none() {
                    return (done * 2, true);
                }
                done += 1;
            }

            let invalid = |bits| _mm256_testz_si256(bits, bits) == 0;
            while wide_32 - done >= 4 {
                // Load the whole batch before writing in place.
                let lanes: [(__m256i, __m256i); 4] = array::from_fn(|i| {
                    // SAFETY: The batch has only complete vectors.
                    let (allowed, required, value) =
                        unpack(unsafe { _mm256_loadu_si256(in_ptr.add((done + i) * 32).cast()) });
                    (_mm256_andnot_si256(allowed, required), value)
                });
                let first = _mm256_or_si256(lanes[0].0, lanes[1].0);
                let second = _mm256_or_si256(lanes[2].0, lanes[3].0);
                if invalid(_mm256_or_si256(first, second)) {
                    // Find the first invalid pair, then check its first block.
                    let prefix = if invalid(first) {
                        usize::from(!invalid(lanes[0].0))
                    } else {
                        2 + usize::from(!invalid(lanes[2].0))
                    };
                    for (_, value) in lanes.into_iter().take(prefix) {
                        store(done, value);
                        done += 1;
                    }
                    return (done * 2, true);
                }
                for (i, (_, value)) in lanes.into_iter().enumerate() {
                    store(done + i, value);
                }
                done += 4;
            }
        }
        while done < wide_32 {
            if decode_wide(done).is_none() {
                return (done * 2, true);
            }
            done += 1;
        }
        done_16 = done * 2;
        if wide_32 < chunks_32 {
            // SAFETY: There is one full 32-byte block left.
            let v = unsafe { _mm256_loadu_si256(in_ptr.add(done * 32).cast()) };
            let Some(shuf) = decode(v) else {
                return (done_16, true);
            };
            let lane_perm = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7);
            let res = _mm256_permutevar8x32_epi32(shuf, lane_perm);
            // SAFETY: The load precedes this exact 24-byte store.
            unsafe { store_24_avx2(out_ptr.add(done * 24), res) };
            done_16 += 2;
        }
    }

    if done_16 < chunks_16 {
        // SAFETY: There is one final 16-byte block and at least 12 writable bytes.
        let v = unsafe { _mm_loadu_si128(in_ptr.add(done_16 * 16).cast()) };
        let Some(res) = decode_chunk_16::<URL_SAFE_ALPHABET>(v) else {
            return (done_16, true);
        };
        // SAFETY: The final block has been read and only 12 output bytes are needed.
        unsafe { store_12_ssse3(out_ptr.add(done_16 * 12), res) };
        done_16 += 1;
    }
    (done_16, false)
}
