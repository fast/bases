# Changelog

All significant changes to this project will be documented in this file.

## v0.2.0 (2026-12-30)

### Breaking changes

* Remove implicit finalization on `Drop` from `io::EncoderWriter`. Call `finish()`, `try_finish()`, or opt into drop-time best-effort finalization with `auto_finish()`.

### Features

* Add `io::EncoderWriter::try_finish` for resumable finalization without consuming the adapter, and `io::EncoderWriter::auto_finish` (`io::AutoFinishEncoderWriter`) for opt-in best-effort finalization on drop.
* Add `bases::serde` adapters for fixed-size byte arrays and optional byte fields. `Array` and `OptionalArray` infer the length from the field type.
* Add `validate` to all profiles and the `Codec` trait for validating encoded input without allocating or writing decoded bytes, preserving `DecodeError` precedence and byte offsets.
* Add `policy::PaddedOptional` and `policy::UnpaddedOptional` for Base32 and Base64. Both accept complete padding or none when decoding and emit padded and unpadded output, respectively.
* Add `encode_into_uninit` and `decode_into_uninit` to all profiles and the `Codec` trait. They write into caller-provided `MaybeUninit<u8>` storage and return the initialized prefix.

### Improvements

* Clarify profile selection and custom profile aliases in the crate usage guide.

### Performance improvements

* Optimize Base32 bulk scalar encoding and decoding quanta.

## v0.1.1 (2026-11-17)

### Improvements

* Include a self-contained usage guide and architecture documentation in the crate package, and organize repository navigation for examples, benchmarks, and release notes.

### Performance improvements

* Avoid redundant initialization, copying, and UTF-8 validation when encoding or decoding owned results, appending to existing buffers, and decoding fixed-size arrays.
* Reuse decoded-length and padding analysis across decoding paths to avoid repeated validation.
* Reduce formatting and incremental streaming overhead by processing complete encoding quanta directly.
* Improve scalar and SIMD handling of short inputs and tails across Base16, Base32, and Base64, including simpler x86 Base64 character mapping and Base16 decoding.
* Let `io::EncoderWriter` process larger input chunks according to the encoding profile, and avoid redundant buffer initialization across short reads in the streaming example.

## v0.1.0 (2026-11-15)

This is the initial release.
