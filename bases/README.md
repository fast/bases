# Bases

Fast, strict RFC 4648 Base16, Base32, and Base64 codecs for Rust.

## Quick start

Add `bases` to your application:

```toml
[dependencies]
bases = "0.1"
```

The default configuration works in `no_std` without an allocator or dependencies. Encode into a caller-provided buffer, or decode into a fixed-size array when the decoded length is known:

```rust
use bases::{Base64, Base64UrlUnpadded};

let mut buffer = [0_u8; 8];
let encoded = Base64::encode_into(b"hello", &mut buffer).unwrap();
assert_eq!(encoded, "aGVsbG8=");

let decoded: [u8; 5] = Base64::decode_array(encoded).unwrap();
assert_eq!(&decoded, b"hello");

let cursor = Base64UrlUnpadded::encode_into(b"hello", &mut buffer).unwrap();
assert_eq!(cursor, "aGVsbG8");
```

## Choose a profile

| Task                                                | Profile                         | Format                                             |
| --------------------------------------------------- | ------------------------------- | -------------------------------------------------- |
| Decode hexadecimal                                  | `Base16Lower` or `Base16Upper`  | Accepts either letter case, including mixed case.  |
| Match `hex::encode` output                          | `Base16Lower`                   | Lowercase hexadecimal.                             |
| Read or write a [JWS][jws] Base64URL field          | `Base64UrlUnpadded`             | URL-safe Base64 without padding.                   |
| Read or write an [NSEC3][nsec3] hash in a zone file | [`Nsec3Hash`](#custom-profiles) | Unpadded Base32Hex with case-insensitive decoding. |

[jws]: https://www.rfc-editor.org/rfc/rfc7515.html#section-2
[nsec3]: https://www.rfc-editor.org/rfc/rfc5155.html#section-3.3

The [profile reference](https://docs.rs/bases/latest/bases/#profiles) lists the crate-root aliases and their decoding policies. Profiles expose inherent methods and implement the sealed `Codec` trait for generic callers.

### Custom profiles

To combine your own policies, give a configurable type from `base16`, `base32`, or `base64` a local alias. The NSEC3 Next Hashed Owner Name field accepts either letter case in zone-file text. In a DNS message, the field holds the binary hash. This example decodes a 20-byte SHA-1 hash from the zone file and encodes it in lowercase. [RFC 5155 §§3.2–3.3](https://www.rfc-editor.org/rfc/rfc5155.html#section-3.2) · [RFC 5155 Appendix A](https://www.rfc-editor.org/rfc/rfc5155.html#appendix-A)

```rust
use bases::base32::Base32;
use bases::base32::ExtendedHex;
use bases::policy::Lower;
use bases::policy::Mixed;
use bases::policy::Unpadded;

type Nsec3Hash = Base32<ExtendedHex, Unpadded, Lower, Mixed>;

let digest = Nsec3Hash::decode_array::<20>("0P9MHAVEQVM6T7VBL5LOP2U3T2RP3TOM").unwrap();
let mut output = [0; 32];
assert_eq!(
    Nsec3Hash::encode_into(&digest, &mut output).unwrap(),
    "0p9mhaveqvm6t7vbl5lop2u3t2rp3tom"
);
```

See the [API reference](https://docs.rs/bases) for the family types and their policy parameters.

For Base32 and Base64, the second type parameter selects the padding policy. The table shows how each policy handles the same byte with the standard Base64 alphabet.

| Padding policy             | Encodes `b"f"` as | Accepts for `b"f"` |
| -------------------------- | ----------------- | ------------------ |
| `policy::Padded`           | `Zg==`            | `Zg==`             |
| `policy::Unpadded`         | `Zg`              | `Zg`               |
| `policy::PaddedOptional`   | `Zg==`            | `Zg==`, `Zg`       |
| `policy::UnpaddedOptional` | `Zg`              | `Zg==`, `Zg`       |

For example, use `base64::Base64<base64::Standard, policy::UnpaddedOptional>` for gRPC binary metadata. Both optional policies reject partial padding such as `Zg=`, excess padding, and non-zero unused trailing bits.

## API layers and features

- **Sizing, validation, and caller buffers (`no_std`):** `encoded_len`, `max_decoded_len`, `validate`, `encode_into`, `decode_into`, `decode_in_place`, and `decode_array` operate without allocation. Concrete profiles provide `const fn` constructors and sizing methods.
- **Owned output (`alloc`):** `encode` and `decode` return `String` and `Vec<u8>`; `encode_append` and transactional `decode_append` extend existing buffers.
- **Streaming (`no_std` / `std`):** `Encoder<C>` and `Decoder<C>` process arbitrarily chunked input while retaining at most one partial quantum. The `std` feature adds `io::EncoderWriter` and `io::DecoderReader` for `std::io::Write` and `std::io::Read`.
- **Formatting (`no_std`):** `display` (`EncodedDisplay`) and `HexDisplay` (`{:x}` and `{:X}` only) write encoded text through `core::fmt` without an intermediate string.
- **Serde (`serde`):** Use `bases::serde::Array` for `[u8; N]` and `bases::serde::OptionalArray` for `Option<[u8; N]>`. Both infer `N` from the field. With `alloc`, use the profile directly for `Vec<u8>` or `bases::serde::OptionalVec` for `Option<Vec<u8>>`.

| Feature   | Effect                                                                                             |
| --------- | -------------------------------------------------------------------------------------------------- |
| Default   | No features or dependencies; caller-buffer, in-place, fixed-array, streaming, and formatting APIs. |
| `alloc`   | Adds owned and append helpers for `String` and `Vec<u8>`.                                          |
| `std`     | Enables `alloc`, I/O adapters, and runtime x86/x86_64 CPU feature detection.                       |
| `serde`   | Adds `serde_core` serialization and fixed-array deserialization, including without an allocator.   |

## Validation without decoding

Use `validate(input)` when an encoded field is stored or forwarded without materializing decoded bytes. It enforces the profile's complete alphabet, padding, case, and canonical trailing-bit rules, returning the same `DecodeError` and byte offset as decoding with sufficient output capacity. Calling `validate` immediately before decoding the same input duplicates validation work.

## Uninitialized output buffers

Use `encode_into_uninit` or `decode_into_uninit` when the destination is an uninitialized stack buffer or a vector's spare capacity. Use the returned slice to access the result. For padded Base64, it can be shorter than the decoding size estimate.

```rust
use core::mem::MaybeUninit;

use bases::Base64;

const WIRE: &[u8] = b"Zg==";
let mut output = [MaybeUninit::uninit(); Base64::max_decoded_len(WIRE.len())];
let decoded = Base64::decode_into_uninit(WIRE, &mut output).unwrap();
assert_eq!(decoded, b"f");
```

When passing `Vec::spare_capacity_mut()`, the returned slice borrows the new bytes and the vector keeps its original length. To append decoded bytes to a `Vec<u8>` with automatic length management, use `decode_append` with the `alloc` feature. A decoding error may leave partial writes and reports no initialized prefix.

## Streaming and errors

```rust
use bases::Base64;

let mut encoder = Base64::encoder();
let mut output = [0_u8; 4];
assert_eq!(encoder.update(b"fo", &mut output).unwrap(), "");
assert_eq!(encoder.update(b"o", &mut output).unwrap(), "Zm9v");
assert_eq!(encoder.finish(&mut output).unwrap(), "");
```

Successful updates consume the complete input chunk. Successful `finish()` consumes the stream and handles the final fragment. On failure, `FinishError::into_inner()` recovers the unchanged encoder or decoder for retrying with a larger output buffer. Callers that do not need recovery can use `?` to convert `FinishError` into the underlying `EncodeError`, `DecodeError`, or `DecodeSliceError`, discarding the stream.

With the `std` feature, `io::EncoderWriter` does not perform I/O on drop: call `finish()` to complete the stream and recover the underlying writer, call `try_finish()` followed by `into_inner()` when finalization must be retried on partial writes or `WouldBlock`, or opt into best-effort drop finalization with `auto_finish()` (`io::AutoFinishEncoderWriter`).

A decoding error can arrive after earlier output has been written. Treat a streamed destination as complete only after finalization or reading to EOF succeeds.

## Strictness and security

Decoders reject whitespace, bytes outside the selected alphabet, misplaced or forbidden padding, and non-zero unused trailing bits. Padded and unpadded protocols use different profile types; case handling follows the selected profile.

Base encoding is not encryption. Bases does not provide constant-time guarantees and uses data-dependent branches, table lookups, and private scalar or SIMD backends. The [architecture guide](ARCHITECTURE.md) describes backend dispatch and performance contracts.

## Minimum Supported Rust Version (MSRV)

This crate is built against the latest stable release, and its minimum supported rustc version is 1.88.0.

The policy is that the minimum Rust version required to use this crate can be increased in minor version updates. For example, if Bases 1.0 requires Rust 1.20.0, then Bases 1.0.z for all values of z will also require Rust 1.20.0 or newer. However, Bases 1.y for y > 0 may require a newer minimum version of Rust.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
