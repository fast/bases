# Additional encoding survey

## Summary

This draft evaluates additional encodings against deployed callers, existing libraries, and Bases' byte-oriented sizing and streaming contracts. It records a minimal interoperability example for each recurring conflict and keeps the adoption decision next to the evidence. [Issue #8](https://github.com/fast/bases/issues/8) · [Bases architecture](bases/ARCHITECTURE.md)

| Candidate                    | Decisive contract                                                                        | Current choice                                                                                | Evidence needed to revisit                                                                      |
| ---------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Base45                       | Exact size for all byte lengths, bounded streaming, and in-place decode.                 | Follow the upstream two-character range fix. Use an existing strict decoder for owned output. | A caller needs strict in-place or caller-buffer decoding with diagnostics.                      |
| Crockford, ULID, and Stacks  | Integer layout, fixed widths, or address checks.                                         | Use typed number, ULID, and address parsers.                                                  | A separately specified byte format with a deployed caller.                                      |
| Base32GNS and z-base-32      | Octet forms fit Base32. Aliases and explicit bit lengths depend on the format.           | Use data-encoding for byte fields and a bit-aware API for ZRTP.                               | A caller needs Bases in-place or streaming behavior for a specified octet profile.              |
| Geohash                      | Every bit refines the cell, and precision is part of the value.                          | Use a geographic API that returns bounds.                                                     | A deployed octet format with a specified byte layout for this alphabet.                         |
| Base2 and Base8              | Left-padding can change early output, and octal tail acceptance varies.                  | Use the existing Multibase adapter. Defer Bases profiles.                                     | Published acceptance rules and an unmet buffer or streaming requirement.                        |
| Z85                          | An encoder with a partial group needs more input at finish.                              | Use a fixed-size key or aligned caller-buffer API.                                            | A caller needs a public aligned-input API that existing libraries cannot provide.               |
| Other Base85 variants        | Python b85 accepts alternate tails. ASCII85 can expand. RFC 1924 encodes one IPv6 value. | Use the relevant protocol filter or typed API.                                                | A deployed b85 byte caller specifies its tail policy and has an unmet buffer or streaming need. |
| Base58, Base36, and Base62   | Exact size and stable output depend on the complete value.                               | Use bounded identifier parsers or a dedicated buffer-oriented radix library.                  | A caller has an unmet bounded or caller-workspace use case.                                     |
| Framing and checksum formats | Acceptance depends on boundaries, metadata, or checksums.                                | Reuse existing payload codecs in the protocol adapter.                                        | An adapter with defined validation and partial-output behavior fills a downstream gap.          |
| ECMA-426 source maps         | VLQ encodes integer deltas. Inline data URLs use standard Base64.                        | Keep VLQ in the source map library and reuse Base64 for the data URL.                         | A measured case for writing the outer payload directly to caller storage.                       |
| W3C Trace Context            | Canonical IDs use fixed-width lowercase hex.                                             | Use the existing Base16 profile for IDs and keep header rules in the propagator.              | An SDK change passes conformance checks and helps a deployed workload.                          |

The clearest local wins came from moving work at the caller boundary. Reusing an owned Claim 169 string removes one allocation. A lightweight Z85 decoder plus the existing binary options path shortened local CURVE setup. Batching MIME body writes saved sink calls with a measurable first-output tradeoff. The OpenTelemetry comparison isolated the cost of hex ID parsing from the allocation used to split the header. The draft proposes no new public codec or API changes.

## Evaluation process

1. Identify a caller, its transport constraints and input sizes, and the gap in existing implementations.
2. For new non-cryptographic candidates, identify a published standard that defines the wire format and its acceptance rules. Record any choices the standard leaves to implementations and check the proposed policy against an independent reference. Describe canonical output, accepted input, exact encoded sizing, decoded capacity, streaming state, and in-place decoding. Specify which invariants the API can express in types, what it checks at runtime, and what callers can recover after a failure.
3. Check wire bytes with specification vectors or an independent implementation. Exercise malformed input, chunk boundaries, output capacity, and error consistency across equivalent entry points. Analyze worst-case time and additional memory for valid and malformed input.
4. Compare codec-only and end-to-end costs on representative inputs. Record per-call P50, P99, and the gap between them. For streaming workloads, compare reads, writes, flushes, relevant system calls, and time to first output under matched buffering.
5. Choose the smallest change that meets the use case. Compare an existing profile, a documentation example, a protocol adapter, a new Codec profile, and a standalone API against compatibility and maintenance costs.

## Base45

### 1. Caller and alternatives

Base45 allows binary payloads to pass through text-based QR interfaces using QR alphanumeric mode. For a 120-byte payload, Base45 produces 180 characters that occupy 990 payload bits in alphanumeric mode. Base64 produces 160 characters that occupy 1280 payload bits when stored in QR byte mode. Base45 uses about 23% fewer bits in that comparison. Direct binary QR byte mode uses 960 payload bits when the interface can carry bytes. These figures exclude QR mode and length headers, padding, and error correction. [RFC 9285 §4](https://www.rfc-editor.org/rfc/rfc9285.html#section-4)

The WHO HCERT specification requires QR alphanumeric mode and an HC1: prefix before the Base45 payload. Claim 169 is a separate QR workflow with a Rust call site to inspect. Its decoder takes ownership of a String and consumes itself when decoding, so it can convert the String to bytes and pass the same allocation to an in-place decoder. That would let the existing decompressor borrow the decoded prefix. A caller that needs to retain borrowed QR text can instead supply an output buffer. The six Claim 169 fixtures in this survey contain 91–771 compressed bytes. [HCERT specification](https://smart.who.int/trust/v1.7.4/hcert_spec.html) · [Claim 169 constructor](https://docs.rs/claim169-core/latest/src/claim169_core/decode.rs.html#103-119) · [Claim 169 decode path](https://docs.rs/claim169-core/latest/src/claim169_core/decode.rs.html#415-433) · [Rust String conversion](https://doc.rust-lang.org/std/string/struct.String.html#method.into_bytes)

Claim 169 currently calls base45 and passes the returned Vec to decompression. The qr-base45 0.1.1 crate offers strict checks with owned output. Baserator 0.1.0 offers allocation-free iteration with error indexes, which a caller can collect into its own buffer. The property to compare for this call site is strict decoding from owned input to a contiguous byte slice in the same storage. [Claim 169 adapter](https://github.com/idpass/claim-169/blob/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/core/claim169-core/src/pipeline/base45.rs) · [qr-base45 source](https://docs.rs/qr-base45/0.1.1/src/qr_base45/lib.rs.html) · [baserator](https://docs.rs/crate/baserator/latest)

- In ordinary ASCII storage or transport, Base45 expands complete groups by 50%, compared with roughly 33% for Base64. Its compactness depends on how the transport packs its alphabet. [RFC 9285 §4](https://www.rfc-editor.org/rfc/rfc9285.html#section-4)
- Space, plus, percent, and slash are data. Trimming leading spaces can corrupt a payload, and URL components may require escaping. [RFC 9285 §4.2](https://www.rfc-editor.org/rfc/rfc9285.html#section-4.2)

### 2. Wire format and API fit

The RFC defines one alphabet and one unpadded output for arbitrary byte slices. Each pair of bytes is a big-endian 16-bit value written as three Base45 digits, least significant first. A final byte uses two digits. One zero-sized profile can select those rules at compile time. Length shape, alphabet membership, and group range remain runtime checks. A triplet may represent up to 65535 and a final pair up to 255. A length with remainder one after division by three is invalid. [RFC 9285 §4](https://www.rfc-editor.org/rfc/rfc9285.html#section-4) · [RFC 9285 §6](https://www.rfc-editor.org/rfc/rfc9285.html#section-6)

Encoded length is three times the number of complete byte pairs plus two for an odd input length, with checked arithmetic. Decoded capacity is two bytes per complete triplet plus one for a two-character tail. That bound is exact for valid input and fits every input length representable by usize. The two-byte, three-character quantum fits the existing stream and I/O buffers. The encoder holds at most one byte and starts emitting after two bytes. The decoder holds at most two characters and starts emitting after three characters. Finish handles any shorter final group. A forward in-place decoder reads a full group before overwriting its shorter output prefix. [Sizing and caller-buffer contracts](bases/src/codec.rs) · [Streaming contracts](bases/src/stream.rs) · [I/O adapters](bases/src/io.rs)

One-shot validation and decoding with enough capacity should share error precedence. Check length shape first, then consume groups in order. Within each group, report the first invalid byte before checking its numeric range. A new group-range error could point at the group's final digit, with streaming translating it to an absolute byte offset. For example, GGW0 is a length error in one shot, while a stream with enough output capacity can detect the out-of-range GGW at offset 2 before EOF. Alphabet-only bulk validation cannot enforce group ranges. [Bases error types](bases/src/error.rs) · [Validation contract](bases/src/codec.rs) · [Stream offsets](bases/src/stream.rs)

The profile can keep existing recovery semantics. Capacity can be reported before full validation. Failed updates preserve stream state and failed finishes return it, so insufficient-capacity calls can be retried with larger storage. A recovered stream still holds the previously accepted fragment. For example, a caller can supply the second character after attempting to finish with only one. Caller output and in-place contents are unspecified after an error. An append failure preserves the original visible contents and length. [Caller-buffer contracts](bases/src/codec.rs) · [Streaming contracts](bases/src/stream.rs)

#### Minimal examples

- The byte for “A” encodes as “K1” in Base45 and “QQ==” in padded Base64. A Base45 stream receiving “K” and then “1” holds the two-character tail until finish, which emits “A”. [RFC 9285 §4](https://www.rfc-editor.org/rfc/rfc9285.html#section-4) · [RFC 4648 §4](https://www.rfc-editor.org/rfc/rfc4648.html#section-4)
- “FGW” decodes to the two bytes FF FF. “GGW” contains three valid alphabet characters and represents 65536, beyond the two-byte range. The single character “0” fails the length check, and “fgw” fails the alphabet check. [RFC 9285 §6](https://www.rfc-editor.org/rfc/rfc9285.html#section-6)
- A stream that has buffered “BB” requires two output bytes when the next update supplies “8”. A one-byte buffer is too small. Retrying that same “8” with two bytes of capacity emits “AB”. [RFC 9285 examples](https://www.rfc-editor.org/rfc/rfc9285.html#section-4.3) · [Streaming contracts](bases/src/stream.rs)
- “ 00” decodes to the two bytes 00 24. Trimming the leading space leaves “00”, which decodes successfully to a single zero byte. In a URL form field, “+0” can likewise become “ 0”, changing the decoded byte from 40 to 36. Escaping the plus as “%2B0” preserves that digit. [RFC 9285 §6](https://www.rfc-editor.org/rfc/rfc9285.html#section-6) · [URL form decoding](https://url.spec.whatwg.org/#concept-urlencoded-parser)
- In “HC1:BB8”, “HC1:” is the HCERT prefix and “BB8” is an illustrative Base45 payload. The parser must remove the prefix explicitly because every character in it also belongs to the Base45 alphabet. [HCERT specification](https://smart.who.int/trust/v1.7.4/hcert_spec.html) · [RFC 9285 alphabet](https://www.rfc-editor.org/rfc/rfc9285.html#section-4.2)

### 3. Correctness and complexity

A scratch scalar probe passed the four RFC examples, all 2,025 alphabet pairs and 91,125 alphabet triplets, and all 211 non-alphabet byte values at each position of a complete group and a tail. For each valid triplet, the expected wire bytes also matched the published encoder. The in-place probe matched decoded fixture bytes and the output of inflation. It exercised a bad group after a valid group and a dangling single character. [RFC 9285 examples](https://www.rfc-editor.org/rfc/rfc9285.html#section-4.3) · [Published base45 3.2.0 source](https://static.crates.io/crates/base45/base45-3.2.0.crate)

The published base45 3.2.0 decoder accepted all 1,769 out-of-range pairs. U5 decodes to 255, and that version truncates V5, which represents 256, to zero. It rejects the out-of-range triplet GGW. The two-character bound follows from the RFC's single-octet inverse operation, and an upstream issue tracks the truncation. The Claim 169 adapter turns the peer's opaque error into a string, so switching to strict checks fixes acceptance and can improve diagnostics if the caller preserves the error details. [RFC 9285 decoding limits](https://www.rfc-editor.org/rfc/rfc9285.html#section-6) · [Published base45 3.2.0 source](https://static.crates.io/crates/base45/base45-3.2.0.crate) · [Upstream Base45 issue](https://github.com/opendevtools/base45/issues/7) · [Claim 169 adapter](https://github.com/idpass/claim-169/blob/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/core/claim169-core/src/pipeline/base45.rs)

Scalar encoding, decoding, and validation each take linear time in the worst case. Valid input and malformed data near the end require visiting every group. An impossible one-shot length can be rejected before reading any bytes. In-place, caller-buffer, and validation paths need constant additional workspace. Owned results allocate storage proportional to the output length. Numeric checks are required even for validation that writes no output. [RFC 9285 §4](https://www.rfc-editor.org/rfc/rfc9285.html#section-4) · [RFC 9285 §6](https://www.rfc-editor.org/rfc/rfc9285.html#section-6)

If a profile is added, use RFC or independent wire bytes for one-shot, streamed, and formatted output. Exercise the reported capacity and a one-byte-short buffer, every chunk split for representative valid and malformed messages, out-of-range groups on both sides of an update boundary, retry after failed update and finish, and matching errors across one-shot validation and decoding entry points with the same capacity and shape. Include length queries at usize limits. These checks exercise the integration contracts beyond the scratch probe. [Caller-buffer contracts](bases/src/codec.rs) · [Streaming contracts](bases/src/stream.rs)

### 4. Measurements

#### QR size and whitespace

Each fixture's QR text went into one alphanumeric segment. The same compressed bytes went into one byte-mode segment directly and one byte-mode segment as standard padded Base64. Nayuki QR Code Generator 1.8.0 selected the smallest version for each segment at error correction level M with boosting disabled. [Pinned test vectors](https://github.com/idpass/claim-169/tree/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/test-vectors/valid) · [QR generator](https://github.com/nayuki/QR-Code-generator/tree/v1.8.0) · [DENSO WAVE version reference](https://www.qrcode.com/en/about/version.html)

| Fixture             | Compressed bytes | Raw QR version | Base45 version | Base64 version |
| ------------------- | ---------------- | -------------- | -------------- | -------------- |
| Minimal             | 91               | 6              | 6              | 8              |
| Ed25519 signed      | 165              | 9              | 9              | 11             |
| All biometrics      | 207              | 10             | 10             | 12             |
| Encrypted signed    | 217              | 11             | 11             | 13             |
| Full demographics   | 281              | 12             | 13             | 15             |
| Claim 169 example   | 771              | 22             | 23             | 26             |

Base45 saved 2–3 QR versions, or 8–12 modules per side, against the Base64 byte-mode comparison on all six fixtures. It matched raw bytes on four fixtures and needed one additional version on two.

ZBar 0.23.93 returned all six Base45 strings byte for byte from generated PNG images and preserved the spaces in the valid controls “ 00” and “0 0”. It also preserved the trailing space in the QR text control “00 ”. A trailing space represents a most significant digit of 36, which exceeds the range of either kind of final Base45 group. Mobile camera and application text handling remain unverified. [RFC 9285 alphabet and digit order](https://www.rfc-editor.org/rfc/rfc9285.html#section-4)

#### Buffer reuse

A local Rust probe used the same strict scalar decoder and output capacity in both paths. One allocated and dropped a Vec per call, and the other cleared and reused a preallocated Vec. The combined path also called system zlib with a preallocated decompression output buffer in both cases. Decoded bytes matched the published crate on all six fixtures, and decompressed bytes matched Python zlib. The timed path began with an in-memory QR string and ended after Base45 decoding or inflation. The probe ran on x86-64 macOS 15.8.3 with Rust 1.100.0 at optimization level 3. It used three unpinned runs of 30,000 single-call observations per fixture and path after warm-up, alternating the order of the two paths. Each cell gives the median of the three run-level percentiles, in nanoseconds.

| Compressed bytes | Decode P50 owned → reuse | Decode P99 owned → reuse | Decode and inflate P50 owned → reuse | Decode and inflate P99 owned → reuse |
| ---------------- | ------------------------ | ------------------------ | ------------------------------------ | ------------------------------------ |
| 91               | 491 → 411                | 958 → 787                | 720 → 639                            | 1010 → 910                           |
| 165              | 808 → 684                | 1398 → 1211              | 1006 → 936                           | 1894 → 1745                          |
| 207              | 961 → 840                | 1375 → 1210              | 6411 → 6170                          | 13656 → 12270                        |
| 217              | 998 → 879                | 1611 → 1433              | 1205 → 1134                          | 2475 → 2283                          |
| 281              | 1312 → 1131              | 2460 → 2089              | 8330 → 7901                          | 21939 → 24905                        |
| 771              | 3201 → 2960              | 6983 → 5100              | 3514 → 3321                          | 5805 → 5301                          |

Reuse saved 80–241 ns at P50 for decode alone and 70–429 ns with inflation, roughly 8–16% and 4–11% respectively. Timer overhead was about 55 ns at P50. For the 281-byte fixture with inflation, the gap between the reported P50 and P99 rose from 13,609 to 17,004 ns with reuse. For the 771-byte fixture, owned decode P99 ranged from 3,765 to 17,643 ns across runs. The measurements leave tail-latency improvement, variation across different payloads of the same length, and performance on other targets unresolved.

#### Reusing the owned QR string

A second probe compared the published base45 3.2.0 decoder, a strict decoder that allocates its result, and a strict decoder that converts an owned QR string to bytes and decodes in place. The strict paths share the same alphabet, range, and error-offset checks. Their loops and writes differ. Each sample starts with an owned String prepared outside the timer. The timer includes decoding, optional inflation into the same preallocated destination, and freeing the input and decoded storage. The input and output allocation remain separate in the first two paths. The original input allocation also holds the output in the in-place path. Each cell shows P50 / P99 in nanoseconds, using the median of three run-level percentiles from the same machine, Rust version, and sample count as above. Path order rotated between samples.

| Compressed bytes | Published decode | Strict owned decode | Strict in-place decode | Published + inflate | Strict owned + inflate | Strict in-place + inflate |
| ---------------- | ---------------- | ------------------- | ---------------------- | ------------------- | ---------------------- | ------------------------- |
| 91               | 674 / 729        | 763 / 837           | 587 / 658              | 910 / 975           | 996 / 1089             | 838 / 901                 |
| 165              | 1023 / 1140      | 1210 / 1355         | 937 / 1053             | 1267 / 1366         | 1461 / 1627            | 1202 / 1293               |
| 207              | 1307 / 1422      | 1524 / 1734         | 1194 / 1325            | 6658 / 7432         | 6934 / 7387            | 6551 / 6890               |
| 217              | 1378 / 1512      | 1593 / 1802         | 1252 / 1376            | 1638 / 1765         | 1854 / 2049            | 1504 / 1598               |
| 281              | 1883 / 2077      | 2186 / 2433         | 1564 / 1720            | 8707 / 10433        | 8948 / 9524            | 8324 / 8883               |
| 771              | 10551 / 12977    | 5161 / 5907         | 3865 / 4335            | 11066 / 13811       | 5521 / 6294            | 4291 / 4613               |

Against the strict owned probe, in-place P50 saved 176–1296 ns for decode alone and 158–1230 ns with inflation. The 771-byte fixture showed the largest difference against the published decoder. That comparison includes differences in decoder implementation as well as storage. The Claim 169 caller supplies complete text and this timing ends at inflation. The later follow-up measured local PNG scanning and independently verified one signed fixture through its CWT claims. [Follow-up measurements](#follow-up-measurements)

#### Same-length inputs

A separate probe timed in-place decoding on four valid inputs of 1157 encoded bytes (771 decoded bytes) containing zeros, 0xFF bytes, seeded pseudorandom bytes, and the largest Claim 169 fixture. It used three runs with 30,000 observations per input and rotated their order. The four P50 values were within one nanosecond of one another within each run. Their median run-level P99 values ranged from 8045 to 8144 ns, while the fixture's P99 across runs ranged from 5400 to 9235 ns. Changing one character in the fixture gave P50 values of 74 ns for an invalid first character and 5286 ns for an invalid final character. The preparation and disposal of the input buffer were outside the timer for this comparison.

#### Claim 169 Rust decoder

The [replay and benchmark](benchmarks/base45_claim169.py) downloads three public fixtures and the pinned Claim 169 source, then replaces only the Base45 call in a temporary checkout. Both paths use the same alphabet, range checks, and diagnostic offsets. One writes to a new Vec and the other reuses the Decoder's String allocation. The preflight checks RFC examples, all alphabet pairs and triplets, the published V5 result, errors returned through Claim 169, compressed bytes, allocation reuse, and the claims produced by the original decoder. The signed fixture verifies with its published Ed25519 public key. The unsigned fixtures allow skipped signature verification, and timestamp validation is disabled for the dated fixtures.

The timed samples use fixed rounds and alternate peer order. Every round consumes a prepared Decoder and drops its result. Both paths run the same zlib decompression, CBOR envelope processing, and CWT parsing. Fixture loading, decoder setup, and QR scanning are outside the timed interval. The script reports batch medians, ranges, and individual samples. [Bases benchmark methodology](benchmarks/README.md) · [Claim 169 decode path](https://github.com/idpass/claim-169/blob/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/core/claim169-core/src/decode.rs#L415-L433)

Five batches per path ran on an Intel Core i5-8279U, x86-64 macOS 15.8.3, and Rust 1.100.0 with thin LTO and one codegen unit. The temporary lockfile resolved version 1.1.11 of the Rust zlib adapter, miniz_oxide 0.9.1, and ed25519-dalek 2.2.0. Each cell is the batch median and full range in milliseconds. [Rust zlib adapter](https://docs.rs/flate2/1.1.11/flate2/)

| Fixture           | Compressed bytes | Rounds per batch | Strict owned   | Strict in-place |
| ----------------- | ---------------- | ---------------- | -------------- | --------------- |
| Minimal           | 91               | 40,000           | 308 [303–312]  | 304 [302–317]   |
| Ed25519 signed    | 165              | 8,000            | 299 [297–305]  | 299 [296–305]   |
| Claim 169 example | 771              | 16,000           | 288 [287–290]  | 287 [284–293]   |

The original allocation is reused and the sampled ranges overlap for all three fixtures. This run establishes allocation reuse at the Rust call site. A repeatable latency improvement across the full decoder remains unverified.

### 5. Adoption decision

Fixing the upstream two-character range check is the smallest change for the observed interoperability defect. Track the fix in the existing upstream issue. An existing strict decoder can already satisfy a caller that accepts an allocated result. The iterator API is an option when callers are willing to collect the decoded bytes themselves. A protocol adapter remains responsible for HCERT framing or Claim 169 decompression, and an example could document how those layers fit together if needed.

Defer adding a public Base45 profile until a downstream caller wants strict decoding into a caller-owned slice or in-place decoding with diagnostics. The replay demonstrates that Claim 169 can reuse its owned input at the Rust call site. Downstream adoption remains unconfirmed. If those requirements emerge, one scalar Codec profile can reuse the existing sizing, formatting, streaming, and I/O entry points. The additional maintenance is a new wire format, a group-range diagnostic, and tests for precedence and recovery. A standalone API would duplicate the caller-buffer and streaming contracts that Base45 can already satisfy. [Base45 evaluation discussion](https://github.com/fast/bases/issues/24)

## Base32 and power-of-two variants

### Crockford Base32, ULID, and Base32GNS

#### 1. Caller and alternatives

Crockford's original scheme makes numbers easier to transcribe. It emits uppercase symbols, accepts either case, treats O as 0 and I or L as 1, ignores hyphens, and offers a modulo-37 check symbol. ULID uses the same output alphabet for a 128-bit identifier consisting of a 48-bit timestamp and 80 bits of randomness. Its text is 26 characters and sorts by timestamp. A ULID caller needs to recover the identifier and enforce its range. The ulid crate already parses to a u128-backed type and can encode to fixed storage. [Crockford specification](https://www.crockford.com/base32.html) · [ULID specification](https://github.com/ulid/spec) · [ulid Rust API](https://docs.rs/ulid/3.0.0/ulid/struct.Ulid.html)

The GNU Name System uses Base32GNS to encode a zone type and public key in a name suffix. The RFC's 36-byte zone identifier takes 58 characters and fits into one DNS label. GNU Taler uses the same byte layout and aliases for REST fields such as 16-byte salts, 32-byte public keys, and 64-byte hashes. Its wallet backup design documents a mismatch between JavaScript and native decoders on nonzero trailing bits. The restore path decodes and re-encodes the value to check its spelling before retaining it. [RFC 9498 §4.1](https://www.rfc-editor.org/rfc/rfc9498.html#section-4.1) · [GNU Taler REST conventions](https://docs.taler.net/core/api-common.html#binary-data) · [GNU Taler wallet backup design](https://docs.taler.net/design-documents/092-incremental-backup-sync.html)

The c32 crate provides caller-buffer APIs for the Stacks-style format. It preserves each leading zero byte as one zero digit and groups the remaining value from the low end. Stacks addresses also require a version and a four-byte checksum. For Base32GNS, data-encoding can use the RFC alphabet and aliases through an input translation table and check the trailing bits directly in a caller-owned buffer. [c32 source](https://docs.rs/c32/0.6.1/src/c32/lib.rs.html#1906-2004) · [Stacks address format](https://github.com/stacks-network/c32check) · [data-encoding specification](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Specification.html)

#### 2. Wire format and API fit

Crockford's integer representation zero-extends on the left. The number 1 needs one symbol, and extra leading zero digits leave the numeric value unchanged. ULID fixes the width to 26 symbols, so the first digit must be 0–7. Base32GNS represents a byte string and zero-extends on the right. The single byte with value 1 becomes 04. For the same sixteen bytes representing 1, ULID ends in 1 and Base32GNS ends in 4. The first and last symbol checks therefore protect different layouts. [Crockford specification](https://www.crockford.com/base32.html) · [ULID overflow rule](https://github.com/ulid/spec#overflow-errors-when-parsing-base32-strings) · [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C)

A Base32GNS profile would emit uppercase without padding characters. It would decode the Crockford aliases plus U as V, in either case. Hyphens and check symbols belong to the human-entry number format. RFC 9498 specifies zero fill on encoding. A strict Bases profile would also reject nonzero unused bits on decoding, while accepting the alphabet aliases required by Base32GNS. Taler's backup spelling check additionally requires the canonical uppercase symbols. [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C) · [GNU Taler REST conventions](https://docs.taler.net/core/api-common.html#binary-data) · [GNU Taler wallet backup design](https://docs.taler.net/design-documents/092-incremental-backup-sync.html)

Base32GNS fits the current five-byte, eight-symbol quantum. Checked encoding size is the bit length divided by five and rounded up. The decoded capacity bound is five bytes per complete group plus the byte count implied by the tail. Valid encoded lengths have remainders 0, 2, 4, 5, or 7 modulo eight. For valid input the count is exact. The generic stream can buffer at most four bytes or seven symbols, then handle the partial group at finish. An in-place decoder can read each group before overwriting its shorter output. A hyphen-skipping byte profile would need to account for the number of symbols actually consumed when planning output. [Base32 sizing and profile contracts](bases/src/base32.rs) · [Streaming contracts](bases/src/stream.rs)

For the strict byte profile, reuse the existing invalid-length, invalid-byte, and noncanonical tail errors, with a byte index for an invalid symbol or nonzero unused bits. With sufficient output, one-shot validation and decoding should agree on error order. A stream translates group-local offsets to offsets from the start of the stream and checks a terminal fragment at finish. Capacity errors leave stream state recoverable for retry, with output contents unspecified on failure. Selecting a third alphabet would require changing the private selectors, which currently distinguish the two RFC 4648 alphabets with a Boolean. [Bases error types](bases/src/error.rs) · [Base32 profile selection](bases/src/base32.rs) · [Base32 backend tables](bases/src/backend/base32.rs)

##### Minimal examples

- The single byte FF encodes as “74” in standard unpadded Base32, “VS” in unpadded Base32hex, and “ZW” in Base32GNS. The ambiguity also works in reverse. “J0” decodes to byte 98 in Base32hex and byte 90 in Base32GNS, in hexadecimal. [RFC 4648 §§6–7](https://www.rfc-editor.org/rfc/rfc4648.html#section-6) · [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C)
- A 26-character string of 25 zeros followed by “1” represents the value 1 in ULID. A strict Base32GNS decoder rejects it because the low two bits of the last digit must be zero. Encoding the same 16 bytes in Base32GNS ends in “4”, giving the final digit the bit pattern 00100. [ULID specification](https://github.com/ulid/spec) · [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C)
- Base32GNS decodes “U0” and “V0” to the same byte, hexadecimal D8. A spelling check that compares against canonical output accepts only “V0” in that pair. Padded Base32hex accepts “00======” for a zero byte, while Base32GNS uses “00” and rejects the equals signs. [RFC 4648 §7](https://www.rfc-editor.org/rfc/rfc4648.html#section-7) · [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C)
- An unpadded Base32hex stream given “00000000” emits five bytes on update and rejects “000-0000”. A hypothetical byte format that skips hyphens would accept both eight-byte inputs. The second contains only seven digits, so it would emit four bytes at finish. Counting raw input bytes alone would give the wrong update size. [Crockford separator rule](https://www.crockford.com/base32.html) · [Streaming contracts](bases/src/stream.rs)
- Crockford's checked number “10*” has value 32 and a modulo-37 check symbol of “*”. The final character is extra metadata. The Base32GNS byte payload “10” decodes to hexadecimal 08, and “10*” is rejected. Stacks-style c32 also differs on the payload alone. A single zero byte is “0” in c32 and “00” in Base32GNS. [Crockford check symbol](https://www.crockford.com/base32.html#check) · [c32 source](https://docs.rs/c32/0.6.1/src/c32/lib.rs.html#1906-2004) · [RFC 9498 Appendix C](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-C)

#### 3. Correctness and complexity

A scratch decoder and data-encoding 2.11.1 agreed on RFC 9498's two text vectors and 36-byte zone identifier, including the U alias. The probe compared all 65,536 possible two-byte spellings, checked each possible final symbol on the four partial group lengths, and tried all split points for representative valid and malformed inputs. It also exercised reported capacity, a short buffer, retry, and absolute byte offsets. For an all-zero byte, 00 is canonical, OO is an accepted alias spelling, and 01 has nonzero unused bits. The configured strict decoder rejected 01, while the same decoder with tail checking disabled returned zero. [RFC 9498 test vectors](https://www.rfc-editor.org/rfc/rfc9498.html#appendix-D) · [data-encoding specification](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Specification.html)

The decoder source from ulid v3.0.0 passed the published maximum ULID. In a local test with an all-zero suffix, it also accepted all 24 first symbols outside 0–7, losing the excess high bits during accumulation. For example, a leading 8 followed by 25 zeros produced the nil ULID. Checking the first digit after verifying the 26-character length addresses this gap in the identifier parser. An upstream pull request tracks the fix. [ULID overflow rule](https://github.com/ulid/spec#overflow-errors-when-parsing-base32-strings) · [ulid v3.0.0 decoder](https://github.com/dylanhart/ulid-rs/blob/v3.0.0/src/base32.rs#L91-L112) · [Upstream ULID fix](https://github.com/dylanhart/ulid-rs/pull/101)

A follow-up probe tested the fixed-width field contract. For a 32-byte destination, check for 52 input characters before calling data-encoding's decode_mut. A 50-character zero string is a valid 31-byte payload and must be rejected at this field. Replacing the first character in a string of 52 zeros with O preserves the decoded value under Base32GNS and fails an exact-spelling check. Replacing the last character with 1 sets an unused bit, so both strict policies reject it. With an uppercase alphabet, translations disabled, and trailing-bit checks enabled, the one-pass decoder agreed with the decode, re-encode, and compare model on all 65,536 two-byte spellings and on the fixed-width boundary cases. With translations enabled, the same library can accept the REST aliases. [data-encoding caller buffers](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.decode_mut) · [GNU Taler wallet backup design](https://docs.taler.net/design-documents/092-incremental-backup-sync.html)

An in-place scratch decoder copied at most eight symbols to the stack before writing the shorter decoded group back. It matched the independent decoder on the two-byte spellings and produced the expected bytes for payload lengths 0 through 129 with alias spellings. It reported the absolute position of an invalid byte in a later group and of a nonzero tail. The stream model receiving chunks of one, seven, and four zero symbols emitted five bytes on the second update and two at finish. [In-place contract](bases/src/codec.rs) · [Streaming contracts](bases/src/stream.rs)

Base32GNS takes linear worst-case time and constant additional workspace for caller-buffer, in-place, validation, and streaming paths. An invalid symbol early can stop decoding early, while a noncanonical tail can require reading the full input. ULID validation inspects at most 26 symbols after the length check, and the value fits in a u128. A Bases implementation would still need integration tests for formatted and streamed wire output, in-place decoding, and the ordering of competing errors. [Base32 contracts](bases/src/codec.rs) · [Streaming contracts](bases/src/stream.rs)

#### 4. Measurements

A local probe timed valid canonical inputs at sizes taken from the GNS and Taler formats. It compared a scalar decoder with byte offsets, strict data-encoding, and a model of the backup spelling check using lenient data-encoding followed by re-encoding and equality. All paths reused output buffers, and the comparison path also reused its encoded scratch buffer. The probe used 512 seeded synthetic payloads at each size, 30,000 observations per path after warm-up, and rotated the path order. It ran three times on x86-64 macOS 15.8.3 with Rust 1.100.0 at optimization level 3. Each cell gives the median run-level P50 / P99 in nanoseconds.

| Decoded bytes | Text symbols | Scalar probe | Strict data-encoding | Decode, re-encode, compare |
| ------------- | ------------ | ------------ | -------------------- | -------------------------- |
| 16            | 26           | 61 / 72      | 63 / 76              | 99 / 110                   |
| 32            | 52           | 83 / 107     | 76 / 88              | 118 / 128                  |
| 36            | 58           | 87 / 111     | 77 / 89              | 119 / 129                  |
| 64            | 103          | 131 / 180    | 99 / 112             | 161 / 174                  |

Strict data-encoding saved 36–62 ns at P50 compared with the modeled spelling check, with P99–P50 gaps of 12–13 ns. The scalar probe showed no consistent advantage over the strict library. The strict column accepts aliases, while the comparison column requires the encoder's exact spelling. These measurements use canonical inputs. [GNU Taler wallet backup design](https://docs.taler.net/design-documents/092-incremental-backup-sync.html)

The follow-up compared two paths with the same exact-spelling policy. Both checked the expected field length and reused caller buffers. With the same sampling setup, single-pass canonical decoding saved 36–63 ns at P50 across the four sizes. For a 32-byte field it measured 88 / 91 ns at P50 / P99, compared with 129 / 135 ns for decode, re-encode, and compare. The timed boundary was a complete field to decoded bytes. A later [follow-up](#follow-up-measurements) measured JSON field framing in a synthetic restore model. Whole-wallet restore and name resolution remain unmeasured.

#### 5. Adoption decision

Keep Crockford's human-entry rules with the number parser, Stacks framing with its address parser, and the first-digit overflow check with the ULID parser. For GNS or Taler byte fields, the existing data-encoding configurations cover both acceptance policies. Use input translation at fields that accept Base32GNS aliases and the uppercase alphabet alone at fields that require canonical spelling. Check the field's expected length before calling decode_mut. The measured benefit comes from removing the second pass, which the existing library already supports. [data-encoding caller buffers](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.decode_mut)

Defer a public profile. For these complete, small fields, adding Bases would mainly provide a common caller-buffer contract, including a recoverable insufficient-capacity error. The existing library already returns positions for malformed data. Bases could additionally decode in place for a caller that owns mutable input, or manage partial quanta and retry state for a caller that reads chunks. The inspected GNS and Taler field paths provide no demonstrated need for either. If such a use case emerges, Base32GNS is the specific profile to evaluate. Its uppercase output, aliases, and zero-tail rule have a concrete interoperability target. [data-encoding errors and buffer contracts](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.decode) · [Bases caller-buffer and stream contracts](bases/ARCHITECTURE.md)

### z-base-32

#### 1. Caller and alternatives

OpenPGP Web Key Directory (WKD) uses z-base-32 to place an email local-part hash in a lookup URL. The inspected Sequoia path encodes a complete 20-byte digest as 32 lowercase characters, stores the resulting string, and incorporates it into the URL. It uses the z-base-32 crate. The caller needs the encoding operation on a fixed-size digest. A configurable data-encoding encoder can produce the same bytes in a fixed buffer or append them to a string. The Multibase base32z entry also uses the octet alphabet and adds an h prefix. [WKD draft §3.1](https://datatracker.ietf.org/doc/html/draft-koch-openpgp-webkey-service-22#section-3.1) · [Sequoia source](https://docs.rs/sequoia-net/latest/src/sequoia_net/wkd.rs.html#133-151) · [Multibase test vectors](https://github.com/multiformats/multibase/blob/master/tests/basic.csv) · [data-encoding API](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html)

Tahoe-LAFS specifies lowercase, unpadded RFC Base32. Its implementation uses the RFC alphabet, even though the Multibase registry associates Tahoe-LAFS with base32z. The published Tahoe-LAFS CHK capability contains a 2, which belongs to the RFC alphabet and falls outside the z-base-32 alphabet. ZRTP is a separate z-base-32 caller. It displays the most significant 20 bits of an authentication value as four characters. The bit-oriented libzbase32 crate supports explicit lengths and caller-provided storage. [Tahoe-LAFS implementation](https://github.com/tahoe-lafs/tahoe-lafs/blob/master/src/allmydata/util/base32.py) · [Tahoe-LAFS lease specification](https://tahoe-lafs.readthedocs.io/en/latest/specifications/lease.html) · [CHK capability example](https://github.com/tahoe-lafs/tahoe-lafs/blob/master/docs/specifications/file-encoding.rst) · [Multibase registry](https://github.com/multiformats/multibase/blob/master/multibase.csv) · [ZRTP §5.1.6](https://www.rfc-editor.org/rfc/rfc6189.html#section-5.1.6) · [libzbase32](https://docs.rs/libzbase32/2.0.1/libzbase32/)

#### 2. Wire format and API fit

The octet form groups bits most significant first, emits the z-base-32 lowercase alphabet, and fills a partial last symbol with zero bits. It omits equals-sign padding. A strict lowercase byte profile can validate the alphabet, legal encoded lengths, and unused tail bits. Case-insensitive input needs an explicit acceptance policy. For instance, libzbase32 accepts uppercase letters on decoding and emits lowercase. [Original format](https://philzimmermann.com/docs/human-oriented-base-32-encoding.txt) · [libzbase32](https://docs.rs/libzbase32/2.0.1/libzbase32/)

The octet form fits the existing five-byte, eight-symbol quantum. Encoded size is the bit length divided by five and rounded up. Decoded capacity can be computed by counting full groups and the bytes in the terminal fragment. A stream can buffer at most four input bytes or seven symbols between updates. Each group shrinks on decode, so it can be read before writing back to the same buffer. The existing length, invalid-byte, and noncanonical-tail errors fit, along with the capacity retry contract. Explicit bit lengths need a way to carry the bit count in both sizing and finalization. [Base32 contracts](bases/src/base32.rs) · [Streaming contracts](bases/src/stream.rs)

##### Minimal examples

- One zero byte becomes “aa” in Tahoe-LAFS and “yy” in z-base-32. Conversely, the text “yy” decodes to hexadecimal 00 in z-base-32 and C6 in lowercase RFC Base32. The alphabet choice changes the result even when both decoders accept the input. [Tahoe-LAFS implementation](https://github.com/tahoe-lafs/tahoe-lafs/blob/master/src/allmydata/util/base32.py) · [RFC 4648 alphabet](https://www.rfc-editor.org/rfc/rfc4648.html#section-6) · [Original z-base-32 alphabet](https://philzimmermann.com/docs/human-oriented-base-32-encoding.txt)
- Given the three hexadecimal bytes 00 00 10, the 20-bit ZRTP rendering uses the first 20 bits and emits “yyyb”. Encoding all 24 bits as octets emits “yyyby”. A strict octet decoder treats the last four bits of “yyyb” as unused and rejects their nonzero value. “yyyy” can represent either 16 or 20 zero bits, so the encoded text alone cannot recover the intended bit count. [Original format](https://philzimmermann.com/docs/human-oriented-base-32-encoding.txt) · [ZRTP §5.1.6](https://www.rfc-editor.org/rfc/rfc6189.html#section-5.1.6)
- As a Multibase z-base-32 token, one zero byte is “hyy”. The first h is a format marker and is itself a valid z-base-32 symbol, so the protocol has to consume it before decoding the payload. [Multibase framing](https://github.com/multiformats/multibase#format) · [Original z-base-32 alphabet](https://philzimmermann.com/docs/human-oriented-base-32-encoding.txt)
- “yy” is the canonical encoding of one zero byte. The tested z-base-32 0.1.4 decoder also returns a zero byte for “yb” and an empty result for “y”. A strict byte decoder rejects “yb” for nonzero unused bits and “y” for its length. [z-base-32 0.1.4 source](https://docs.rs/z-base-32/0.1.4/src/zbase32/lib.rs.html#60-85)

#### 3. Correctness and complexity

The independent octet codec and the published z-base-32 0.1.4 encoder agreed on the two 24-bit examples in the original design, the WKD draft's Joe.Doe example, Sequoia's test1 fixture, and samples of every length from 0 through 129 bytes. The probe recovered the expected bytes in place from those samples. It tried every split of the published vectors, checked the absolute error offset for nonzero unused bits across splits, and retried a failed update with a larger buffer. A separate 20-bit check reproduced the design's “tqre” vector. [Original vectors](https://philzimmermann.com/docs/human-oriented-base-32-encoding.txt) · [WKD example](https://datatracker.ietf.org/doc/html/draft-koch-openpgp-webkey-service-22#section-3.1) · [Sequoia WKD tests](https://docs.rs/sequoia-net/latest/src/sequoia_net/wkd.rs.html)

The octet form can run in linear time with constant workspace for validation, caller buffers, in-place decoding, and incremental processing. A terminal-bit error can require scanning the entire token. In the fixed WKD input there are four complete quanta and no unused tail bits. ZRTP renders four symbols from a fixed-width value. [Base32 contracts](bases/src/codec.rs) · [ZRTP §5.1.6](https://www.rfc-editor.org/rfc/rfc6189.html#section-5.1.6)

#### 4. Measurements

A local Rust probe compared z-base-32 0.1.4 with data-encoding 2.11.1 using an owned result or a caller's 32-byte stack buffer. It timed encoding a precomputed 20-byte digest and generating a direct WKD URL from the ASCII local part, including ASCII case normalization, SHA-1, and building and dropping the URL string. All URL paths used the same digest computation and final string capacity. Eight synthetic local parts ran in rotating order with 30,000 observations per path after warm-up. The three runs used x86-64 macOS 15.8.3 and Rust 1.100.0 at optimization level 3. Each cell gives the median run-level P50 / P99 in nanoseconds.

| Operation               | z-base-32 0.1.4 owned | data-encoding owned | data-encoding stack buffer |
| ----------------------- | --------------------- | ------------------- | -------------------------- |
| Encode a 20-byte digest | 250 / 283             | 108 / 127           | 60 / 75                    |
| Build a direct WKD URL  | 539 / 629             | 400 / 464           | 347 / 404                  |

Within data-encoding, the stack buffer saved 48 ns at P50 for encoding and 53 ns for local URL construction. The URL construction gap between P99 and P50 fell from 64 to 57 ns. The larger difference against z-base-32 0.1.4 also includes different encoding code. The probe measures local construction for the inspected input size. HTTPS lookup, certificate parsing, and other versions of the peer library remain unmeasured. The inspected callers process complete values, so there is no streaming adapter workload to compare.

#### 5. Adoption decision

Use the current lowercase, unpadded RFC Base32 profile for Tahoe-LAFS. For WKD, a configured existing byte encoder can write the 32 symbols directly to caller storage or append them to the URL string. For ZRTP, keep the 20-bit count at the protocol boundary and use a bit-aware implementation. The observed decoder acceptance difference concerns the tested byte decoder and does not affect the WKD encoding path. [Bases Base32 policies](bases/src/base32.rs) · [data-encoding append API](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.encode_append) · [libzbase32 bit APIs](https://docs.rs/libzbase32/2.0.1/libzbase32/)

Defer a Bases z-base-32 profile. The explicit byte subset fits Codec and would share Base32 sizing, streaming, and in-place behavior. The callers examined already have suitable byte or bit-oriented APIs. An octet profile becomes relevant if a caller needs the common Bases interfaces for this alphabet. [Bases architecture](bases/ARCHITECTURE.md)

### Geohash

#### 1. Caller and alternatives

Qdrant groups stored locations into rectangular Geohash cells. For a polygon query it finds cells that could intersect the polygon, then tests the original locations in those cells against the polygon. Its index packs up to twelve five-bit digits and a four-bit length into a u64. The inspected cell-to-box helper converts that packed value to text and calls the Rust geohash crate to compute the bounds. The library already returns a typed rectangle. The packed input makes the text conversion a candidate for removal at this call site. [Qdrant geo index](https://qdrant.tech/blog/geo-polygon-filter-gsoc/) · [Qdrant 1.19.1 source](https://fossies.org/linux/qdrant/lib/segment/src/index/field_index/geo_hash.rs) · [Rust geohash decoder](https://docs.rs/geohash/0.13.2/geohash/fn.decode_bbox.html)

#### 2. Wire format and API fit

CTA-5009-A encodes longitude and latitude bits alternately, starting with longitude. A precision of n characters determines an exact output size of n ASCII bytes. Every character contributes five significant bits, with longitude receiving half rounded up and latitude half rounded down. The encoder emits lowercase without padding. The standard recommends accepting uppercase on decode. The inspected GeoRust decoder accepts lowercase and digits from its table and requires one to twelve characters. The standard also uses the empty string to represent the whole world. [CTA-5009-A §§7–9](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [GeoRust source](https://raw.githubusercontent.com/georust/geohash/master/src/core.rs)

A geographic API can use a validated packed cell that retains the length, accept a coordinate and requested precision for encoding, and return a bounding box by value on decode. Coordinate ranges, precision, and incoming symbols need runtime checks when constructing these values. A box represented by four f64 values takes 32 bytes, while the supported text occupies at most twelve bytes. That exceeds the storage guaranteed by the current in-place decode contract. Encoding into caller storage can check for n available bytes before writing and let the caller retry with a larger buffer. [CTA-5009-A §§7–8](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [Bases Codec contracts](bases/src/codec.rs)

Each complete symbol can refine the previous cell immediately. A parser bounded to twelve characters can retain the digits and precision in one word. A caller that expects a specific precision needs external length or framing to recognize premature EOF. An invalid symbol can report its position and leave the last valid prefix useful as a coarser cell if the caller explicitly requests it. This model emits cell refinements where Bases streaming emits reversible byte quanta. [CTA-5009-A §8.4](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [Bases streaming contracts](bases/src/stream.rs)

##### Minimal examples

- “s” represents the cell bounded by 0° and 45° on both axes. The points at 1° N, 1° E and 2° N, 2° E both encode to “s” at that precision. The original point cannot be recovered. A Base32 byte decoder also rejects this one-symbol input on length alone. [CTA-5009-A §8](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [Bases Base32](bases/src/base32.rs)
- “s0” and “s1” both span 0°–11.25° E. The former spans 0°–5.625° N and the latter 5.625°–11.25° N. With the Geohash alphabet configured, a strict byte decoder returns one hexadecimal C0 byte for “s0” and rejects “s1” for nonzero unused bits. Disabling the tail check maps both cells to C0 and loses their spatial distinction. [CTA-5009-A §§7.4 and 8](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [data-encoding trailing-bit policy](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Specification.html#structfield.check_trailing_bits)
- The digit bits of Qdrant's packed “s” and “s0” are identical after zero-filling. The length distinguishes the 45° × 45° parent cell from its 11.25° × 5.625° child. If “s0” loses its last symbol, the resulting “s” is a valid coarser cell. An expected precision of two characters makes that truncation detectable. [Qdrant packed representation](https://fossies.org/linux/qdrant/lib/segment/src/index/field_index/geo_hash.rs) · [CTA-5009-A §8.4](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf)
- Following the standard's case recommendation, “S” resolves to the same cell as “s”. The inspected GeoRust decoder rejects “S”. It also rejects the empty string, which the standard uses for the whole world. The caller has to choose the case and root-cell policies. [CTA-5009-A §§8.1 and 9](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf) · [GeoRust source](https://raw.githubusercontent.com/georust/geohash/master/src/core.rs)

#### 3. Correctness and complexity

A Python interval-bisection implementation reproduced the 16 encoding vectors in the original CTA-5009 annex and the four published bounds for “9vc0de0nx” in CTA-5009-A. A separate Rust probe used integer bit deinterleaving to check bounds for 1,304 inputs, including 1,280 sampled cells at precisions 1, 2, 6, 9, and 12. Both Rust paths agreed with the bisection oracle. Every nonempty proper prefix covered its full cell. The probe rejected empty and 13-character inputs under the inspected library's length policy, checked the error offset for out-of-alphabet symbols, whitespace, non-ASCII bytes, and uppercase, and verified the strict and permissive byte-decoding results for “s0” and “s1” with data-encoding 2.11.1. [Original CTA-5009 Annex A](https://cdn.cta.tech/cta/media/media/pdfs/cta-5009-final.pdf) · [CTA-5009-A §8.5](https://cdn.cta.tech/cta/media/media/resources/standards/cta-5009-a-final.pdf)

With a twelve-digit bound, a parser can reject oversize input by length and use constant storage. Time is linear in the number of digits. A malformed in-range token can require scanning to the final byte. A packed cell and its bounding box fit in fixed-size values, and a text encoder can write into a caller's twelve-byte buffer. [Qdrant packed representation](https://fossies.org/linux/qdrant/lib/segment/src/index/field_index/geo_hash.rs) · [GeoRust source](https://raw.githubusercontent.com/georust/geohash/master/src/core.rs)

#### 4. Measurements

A local Rust probe timed text-to-packed conversion on its own and modeled the complete packed-cell-to-bounds helper in two forms. The text path rendered to a stack buffer, reparsed it, and computed the bounds. The direct path computed the same bounds from the packed word. Both used the same bounds routine. At each precision, 256 generated cells ran in rotating path order with 30,000 observations per path after warm-up. The three runs used x86-64 macOS 15.8.3 and Rust 1.100.0 at optimization level 3. Each cell gives the median run-level P50 / P99 in nanoseconds.

| Characters | Text to packed | Bounds via text | Bounds from packed |
| ---------- | -------------- | --------------- | ------------------ |
| 6          | 43 / 84        | 80 / 93         | 63 / 75            |
| 9          | 45 / 47        | 93 / 103        | 73 / 75            |
| 12         | 47 / 56        | 103 / 107       | 81 / 84            |

The direct path saved 17–22 ns at P50 in this model. At twelve characters the P99–P50 gap went from 4 ns to 3 ns. The probe uses its own bounds routine and models a single helper call on an already packed cell. A later [follow-up](#follow-up-measurements) included cell selection and exact point filtering in a rectangle model. Qdrant's actual helper and query latency remain unmeasured. The inspected helper takes a complete value, so it supplies no streaming I/O workload. [Qdrant 1.19.1 source](https://fossies.org/linux/qdrant/lib/segment/src/index/field_index/geo_hash.rs)

#### 5. Adoption decision

Keep geographic Geohash in the geospatial layer. GeoRust already provides coordinate and bounds APIs. For Qdrant's packed caller, the modeled improvement belongs in a packed-cell-to-bounds helper that retains precision. A configurable byte codec can express an octet format using the same alphabet if such a format has a caller. The inspected use needs all five bits of each symbol and a geographic result, so defer a Bases Codec profile and a new public API. [GeoRust decoder](https://docs.rs/geohash/0.13.2/geohash/fn.decode_bbox.html) · [Bases architecture](bases/ARCHITECTURE.md)

### Binary and octal

#### 1. Caller and alternatives

In Kubo, the IPFS CID format command lets a user select Base2 for CIDv1 text. Its Go Multibase backend implements Base2 and leaves Base8 out of its dispatch and supported names. The Rust cid crate can explicitly render a CIDv1 using either variant from rust-multibase. Its string parser decodes the Multibase value into an owned byte vector and then parses the CID. Its default CIDv1 display uses lowercase Base32. These are complete text identifiers. A raw CIDv1 carrying a 32-byte SHA-256 digest takes 36 bytes and renders as 289 Base2 or 97 Base8 characters, including the marker. A caller that already owns scratch storage could avoid the intermediate allocation. Configured data-encoding supports strict decoding into a caller buffer for both alphabets. [Kubo CID command](https://github.com/ipfs/kubo/blob/master/core/commands/cid.go) · [Go Multibase dispatch](https://github.com/multiformats/go-multibase/blob/master/multibase.go) · [Rust CID text conversion](https://github.com/multiformats/rust-cid/blob/master/src/cid.rs) · [Rust Multibase variants](https://docs.rs/multibase/0.9.3/multibase/enum.Base.html) · [data-encoding caller buffers](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.decode_mut)

#### 2. Wire format and API fit

Canonical Base2 writes eight most-significant-bit-first digits per byte. Canonical unpadded Base8 writes the same bit sequence as three-bit digits and fills the last digit with zero bits as needed. Its exact length is eight times the byte count divided by three, rounded up. Base2 accepts whole groups of eight digits. Strict unpadded Base8 accepts groups of eight plus a possible three- or six-digit final group with zero unused bits. Valid inputs decode to one byte per eight binary digits or three bytes per eight octal digits, rounded down for an octal fragment. The Multibase marker adds one character to both formats. The Base2 proposal also permits left-padding short payloads on input. The Base8 draft permits optional padding and describes discarding a final incomplete byte. Those acceptance policies must be chosen before sizing and streaming can be specified. The registry lists Base2 as experimental and Base8 as draft. [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md) · [Base8 draft](https://github.com/multiformats/multibase/blob/master/rfcs/Base8.md) · [Multibase registry](https://github.com/multiformats/multibase/blob/master/multibase.csv)

The strict payloads fit the existing Codec shape. Fixed types can identify the alphabet and acceptance policy. At runtime an encoder checks for size overflow and available capacity, and a decoder checks length, symbols, and terminal bits. Eight input digits produce one or three bytes, so reading each group before overwriting it permits forward in-place decoding. A stream can retain at most seven undecoded digits and an octal encoder at most two input bytes. With the current contracts, a caller can retry a short-buffer update or finish with more space. A failed in-place decode leaves the input contents unspecified. Multibase requires a separate marker dispatch and the CID parser still checks the resulting bytes. [Bases Codec contracts](bases/src/codec.rs) · [Bases stream contracts](bases/src/stream.rs) · [Rust CID text parsing](https://github.com/multiformats/rust-cid/blob/master/src/cid.rs)

##### Minimal examples

- The byte 01 in hexadecimal gives binary payload “00000001” and octal payload “002”. Adding the markers produces “000000001” and “7002”. Both markers can also occur as payload digits, so a parser must consume exactly one marker. As an octal integer, “002” means two. As a Base8 byte payload, it encodes one. [Multibase framing](https://github.com/multiformats/multibase#format) · [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md) · [Base8 draft](https://github.com/multiformats/multibase/blob/master/rfcs/Base8.md)
- The short Base2 token “011010” can be normalized to “000011010”, which yields hexadecimal 1A. The strict payload decoder rejects its five digits. With left-padding, a stream that sees eight digits “10000000” cannot safely emit hexadecimal 80. If one more digit “1” arrives, the nine digits left-pad to “0000000100000001” and the first byte becomes 01. Safe early output requires the total length in advance, replay, or buffering through the end. [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md)
- Discarding the last incomplete byte, as described in the Base8 draft, gives hexadecimal 01 for both “002” and “003”. A strict decoder accepts “002” and rejects “003” because its unused bit is one. The same “003” followed by “000” is a valid encoding of the two hexadecimal bytes 01 80. The bit is meaningful until the end of the token establishes the final length. [Base8 draft](https://github.com/multiformats/multibase/blob/master/rfcs/Base8.md) · [data-encoding trailing-bit policy](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Specification.html#structfield.check_trailing_bits)
- The Base8 draft mentions optional padding without specifying a pad character. A strict unpadded configuration rejects “002=====”. An adapter for a padded peer needs that peer's padding rules. [Base8 draft](https://github.com/multiformats/multibase/blob/master/rfcs/Base8.md)
- Selecting Base8 for a valid CIDv1 works through Rust's to_string_of_base API. Selecting the name base8 in Kubo's CID format command fails its encoding lookup before CID conversion. A registry entry alone does not establish support at both ends. [Rust CID text conversion](https://github.com/multiformats/rust-cid/blob/master/src/cid.rs) · [Kubo CID command](https://github.com/ipfs/kubo/blob/master/core/commands/cid.go) · [Go Multibase names](https://github.com/multiformats/go-multibase/blob/master/multibase.go)
- A complete token consisting of just “0” or “7” carries an empty payload. The CID parser cannot read even the version from zero decoded bytes. The codec check and the CID check therefore serve different parts of the format. [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md) · [Base8 draft](https://github.com/multiformats/multibase/blob/master/rfcs/Base8.md) · [Rust CID binary parser](https://github.com/multiformats/rust-cid/blob/master/src/cid.rs)

#### 3. Correctness and complexity

A bit-by-bit oracle and strict data-encoding 2.11.1 configurations matched the published Multibase vector for both formats. The probe also checked the Base2 proposal's XYZ and AB examples, every single-byte value, and samples of each length from zero through 129 bytes. It verified the calculated decoding capacity, forward in-place output, and every two-chunk split for the sampled inputs. For isolated malformed lengths, symbols, and octal tails, the owned, caller-buffer, in-place, and modeled streaming paths agreed on the error kind and payload offset. The modeled stream retried an insufficient output buffer during update and octal finish, and recovered from a malformed update with unchanged state. [Multibase test vectors](https://github.com/multiformats/multibase/blob/master/tests/basic.csv) · [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md) · [data-encoding length and decode APIs](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html)

Strict processing is linear in the byte or digit count, with constant workspace apart from input and output storage. A bad final digit can require reading the entire token. Base2 left-padding can also run in linear time on a complete slice, where the length is available at the start. On an unframed, nonseekable stream it can require storage proportional to the token before any byte can be emitted. [Base2 proposal](https://github.com/multiformats/multibase/blob/master/rfcs/Base2.md) · [Bases streaming contracts](bases/src/stream.rs)

#### 4. Measurements

A local Rust probe compared strict data-encoding decode with owned output and reusable caller storage. It timed the payload decode by itself and modeled CIDv1 text-to-identifier conversion, including marker dispatch, parsing the version, codec, hash code and digest length, and copying the digest into a fixed-size result. At each size it used 64 generated CIDs with 32- or 64-byte digests, 40,000 observations per path after warm-up, and rotating path order. The three runs used x86-64 macOS 15.8.3 and Rust 1.100.0 at optimization level 3. Each cell gives the median run-level P50 / P99 in nanoseconds.

| Format | CID bytes | Text chars | Payload owned | Payload reused | CID owned | CID reused |
| ------ | --------- | ---------- | ------------- | -------------- | --------- | ---------- |
| Base2  | 36        | 289        | 249 / 344     | 196 / 271      | 262 / 364 | 215 / 300  |
| Base2  | 68        | 545        | 375 / 498     | 325 / 423      | 390 / 530 | 345 / 446  |
| Base8  | 36        | 97         | 164 / 256     | 114 / 176      | 179 / 280 | 134 / 209  |
| Base8  | 68        | 183        | 220 / 327     | 169 / 254      | 235 / 357 | 189 / 286  |

Reusing the buffer saved 45–47 ns at P50 on the modeled CID path. For the 36-byte CID, the P99–P50 gap decreased from 102 to 85 ns for Base2 and from 101 to 75 ns for Base8. The probe used its own CID parser and covers complete tokens already in memory. A later [follow-up](#follow-up-measurements) processed complete CID lists. Kubo CLI overhead, upstream Rust CID parser timings, and streaming I/O remain unmeasured. Kubo can read a list through stdin and passes one complete CID at a time to its decoder. [Kubo CID argument iterator](https://github.com/ipfs/kubo/blob/master/core/commands/cid.go) · [Rust CID text parsing](https://github.com/multiformats/rust-cid/blob/master/src/cid.rs)

#### 5. Adoption decision

Use existing Multibase support for complete CID strings. Where a caller needs to reuse output storage, a small adapter can consume the marker, select a strict data-encoding configuration, and pass the decoded bytes to the CID parser. The compatibility policy belongs at that boundary, including whether short Base2 tokens may be left-padded. Both strict payloads fit Codec. Defer new Bases profiles while those acceptance rules are unsettled. The measured caller-buffer benefit is already available, and the inspected CID path has no demonstrated need for per-token streaming or in-place decode. [Rust Multibase variants](https://docs.rs/multibase/0.9.3/multibase/enum.Base.html) · [data-encoding caller buffers](https://docs.rs/data-encoding/2.11.1/data_encoding/struct.Encoding.html#method.decode_mut) · [Bases architecture](bases/ARCHITECTURE.md)

## Base85 formats

### Z85

#### 1. Caller and alternatives

The ZeroMQ CURVE server-key option takes a 32-byte binary key or 40 Z85 characters, with an optional C string terminator. In libzmq 4.3.5 the 40-byte path already uses a stack buffer for the terminator and performs strict alphabet and range checks. A Rust caller with text can also decode into its own 32-byte array and pass that array to the binary setter. The dedicated tpt-zero-base85 crate offers no-alloc caller-buffer conversion. The z85 3.x crate adds its own padding scheme for unaligned input. GNU Coreutils basenc is a second caller. It encodes or decodes file or stdin data and adds line handling around the Z85 groups. [ZeroMQ socket options](https://zeromq.github.io/libzmq/zmq_setsockopt.html) · [libzmq 4.3.5 option implementation](https://github.com/zeromq/libzmq/blob/v4.3.5/src/options.cpp) · [libzmq decoder](https://github.com/zeromq/libzmq/blob/v4.3.5/src/zmq_utils.cpp) · [tpt-zero-base85](https://docs.rs/crate/tpt-zero-base85/0.1.0) · [z85 padding extension](https://docs.rs/crate/z85/3.0.7) · [GNU basenc](https://www.gnu.org/software/coreutils/manual/html_node/basenc-invocation.html)

#### 2. Wire format and API fit

Z85 maps each four-byte big-endian integer to five digits, most significant first, with no codec padding. An aligned n-byte input needs exactly five times n divided by four text bytes. A complete m-character token needs exactly four times m divided by five decoded bytes. Four bytes per full five-character group also gives a capacity bound before validation. The C encoder needs one additional byte for its terminator. Decoding checks length, alphabet, and the value of each group against the maximum unsigned 32-bit integer. Reading each group before writing its four bytes permits forward in-place decode. [Z85 specification](https://rfc.zeromq.org/spec/32/) · [libzmq C API implementation](https://github.com/zeromq/libzmq/blob/v4.3.5/src/zmq_utils.cpp)

The four-byte and five-character quanta fit the existing streaming buffers. At most three input bytes or four text characters remain pending. The API conflict is finalization. On a one- to three-byte encoder remainder, increasing output capacity cannot make the input encodable. The caller needs to extend the input or apply a padding rule from the enclosing protocol. Bases currently gives infallible owned encoding and an encoder finish size for every slice length, and its formatting wrapper accepts any byte slice. A fixed-size key input or a validated aligned slice would express the requirement before those operations. A general slice API would need a distinct alignment error, in addition to size overflow and recoverable insufficient capacity. A decode overflow identifies a five-character group and can occur anywhere in the input. The existing noncanonical-tail error is documented for unused bits in a final symbol. A short-buffer stream update can be retried with the same input. A failed in-place decode can leave earlier groups overwritten. [Bases Codec contracts](bases/src/codec.rs) · [Encoder finish contract](bases/src/stream.rs) · [Bases error definitions](bases/src/error.rs)

##### Minimal examples

- Four zero bytes encode as “00000”. One zero byte has no strict Z85 encoding, including at the end of a stream. Three more zero bytes complete the group. The z85 3.x crate instead emits a final group beginning with “#” for unaligned input. No valid strict group can start with “#”, because the first digit alone would exceed the 32-bit limit. [Z85 specification](https://rfc.zeromq.org/spec/32/) · [Rust z85 tail handling](https://docs.rs/z85/latest/src/z85/lib.rs.html)
- “%nSc0” decodes to four FF bytes. “%nSc1” uses five legal digits and represents 4,294,967,296, one above the maximum. The decoder rejects the whole group. For “00000%nSc1”, the bad group starts at byte offset five. Validation needs the value of each group. [Z85 digit table](https://rfc.zeromq.org/spec/32/) · [libzmq overflow checks](https://github.com/zeromq/libzmq/blob/v4.3.5/src/zmq_utils.cpp)
- The C buffer for “00000” needs six bytes. The sixth is a NUL terminator consumed by the C API. Passing that terminator as part of a raw six-byte Z85 slice makes its length invalid. An empty frame is aligned and the probe maps it to empty output. The libzmq 4.3.5 C decoder explicitly rejects an empty string. Neither is a valid CURVE key. [libzmq C API implementation](https://github.com/zeromq/libzmq/blob/v4.3.5/src/zmq_utils.cpp) · [ZeroMQ socket options](https://zeromq.github.io/libzmq/zmq_setsockopt.html)
- In a basenc-style file, placing a newline after the second digit of “00000” still gives four zero bytes once the newline is removed. A strict Z85 payload decoder rejects the six-byte slice. A file adapter has to carry any partial group across line breaks. [GNU basenc](https://www.gnu.org/software/coreutils/manual/html_node/basenc-invocation.html) · [GNU Z85 decoder](https://github.com/coreutils/coreutils/blob/master/src/basenc.c)

#### 3. Correctness and complexity

A standalone Rust probe reproduced the ZeroMQ “HelloWorld” vector and GNU's “@.FaC” example. It compared output bytes with libzmq 4.3.5 for 64 generated key-sized inputs and a sample of each four-byte-aligned length from zero to 256 bytes. It checked calculated capacities, both directions at every two-chunk split, and forward in-place decode. Tests covered the maximum group and its successor, invalid ASCII and non-ASCII bytes, and incomplete groups. The probe checked error kinds and offsets across its slice and stream paths and exercised retry after a short buffer and finishing again after supplying missing input. [ZeroMQ vector](https://rfc.zeromq.org/spec/32/#test-case) · [GNU vector](https://www.gnu.org/software/coreutils/manual/html_node/basenc-invocation.html) · [libzmq reference path](https://github.com/zeromq/libzmq/blob/v4.3.5/src/zmq_utils.cpp)

Valid and malformed inputs take at most linear time and constant workspace beyond input and output. Slice length checks can reject misalignment before decoding. A malformed final group can require reading the entire token, and stream misalignment becomes known at EOF. When converting an encoding length, checking the multiplication after dividing by four catches size overflow. [Z85 specification](https://rfc.zeromq.org/spec/32/) · [Bases sizing contracts](bases/src/codec.rs)

#### 4. Measurements

The probe compared caller-buffer decode and the full local CURVE server-key setting operation on the same unconnected libzmq 4.3.5 socket. The direct text paths passed either 40 characters or those characters plus a NUL. Both binary paths passed 32 bytes, with the Rust path decoding into caller storage first. Reading the option back outside timing verified each path set the same key. The three runs used 64 generated keys in rotating order, with 40,000 observations per path after warm-up, on x86-64 macOS 15.8.3 and Rust 1.100.0 at optimization level 3. Each row gives the median run-level P50 and P99 in nanoseconds. [libzmq option implementation](https://github.com/zeromq/libzmq/blob/v4.3.5/src/options.cpp)

| Operation                              | P50 | P99 | Gap |
| -------------------------------------- | --- | --- | --- |
| Decode with libzmq into caller storage | 285 | 308 | 23  |
| Decode with Rust into caller storage   | 107 | 116 | 9   |
| Set option from 40-character text      | 317 | 340 | 23  |
| Set option from NUL-terminated text    | 385 | 429 | 44  |
| Decode with Rust and set binary option | 144 | 153 | 9   |
| Set option from predecoded binary      | 101 | 110 | 9   |

The Rust decode plus binary setter saved 173 ns at P50 and 187 ns at P99 versus the 40-character text setter. The measurements cover local option setting on an existing socket. Socket creation, network handshakes, and the performance of published Rust Z85 crates remain unmeasured.

A separate file probe modeled basenc-style newline handling. It decoded a cached local file of 331,992 bytes wrapped at 76 columns to 256 KiB of binary output directed to /dev/null. Both paths used 16 KiB reads, identical newline filtering, and the same write policy. One decoded each chunk through libzmq and the other through the Rust probe. Three runs used 250 observations per path after warm-up. Both issued 22 POSIX read calls including EOF, 21 POSIX write calls with full writes, and one flush with no underlying sync call. First output is measured through the first completed write. The table reports medians of the run-level percentiles. Total P99 for the Rust path varied from 0.974 to 1.591 ms across the three runs. This measures two file adapters. GNU basenc itself remains unmeasured. [GNU line wrapping and input rules](https://www.gnu.org/software/coreutils/manual/html_node/base64-invocation.html)

| File decode path | Total P50 / P99 (ms) | Total gap (ms) | First write P50 / P99 (µs) |
| ---------------- | -------------------- | -------------- | -------------------------- |
| libzmq chunks    | 2.027 / 3.002        | 0.975          | 99.5 / 160.2               |
| Rust chunks      | 0.636 / 1.577        | 0.941          | 31.5 / 56.3                |

#### 5. Adoption decision

Use libzmq's existing setter for complete CURVE keys. Where a Rust caller needs a reusable typed key or earlier error reporting, use the existing strict caller-buffer API to decode into a 32-byte array and pass the binary key. Handle basenc line wrapping at the file boundary. Defer a general Bases Codec profile. A future aligned-input API could expose Z85 without changing total encoded sizing, formatting, and stream finalization for existing codecs. The local option timings show a potential saving for existing callers, and the caller-buffer interface already exists independently of Bases. [ZeroMQ socket options](https://zeromq.github.io/libzmq/zmq_setsockopt.html) · [tpt-zero-base85 API](https://docs.rs/crate/tpt-zero-base85/0.1.0) · [Bases architecture](bases/ARCHITECTURE.md)

### Python b85, Git binary patches, Adobe ASCII85, and RFC 1924

#### 1. Caller and alternatives

CPython exposes unpadded b85 for byte strings and can also emit full groups when explicitly asked to pad. Git uses the same digit alphabet for binary patches. Its actual patch reader uses a line count, decodes whole groups, and passes the indicated compressed bytes to zlib. PDF readers use a different alphabet and an ASCII85Decode stream filter, which can be followed by the PDF DEFLATE filter. RFC 1924 specifies a 20-character representation of one IPv6 address. The surveyed applications already have their own decoding entry points. [CPython 3.12](https://github.com/python/cpython/blob/v3.12.0/Lib/base64.py) · [Git binary patch parser](https://github.com/git/git/blob/master/apply.c) · [PDF ASCII85Decode](https://pdf-issues.pdfa.org/32000-2-2020/clause07.html) · [RFC 1924](https://www.rfc-editor.org/rfc/rfc1924.html#section-4)

#### 2. Wire format and API fit

Python b85 writes five digits per four bytes and two, three, or four digits for a one-, two-, or three-byte tail. The canonical unpadded length follows from byte count. Its decoder fills a short group with the highest digit and truncates reconstructed bytes. This accepts some spellings the encoder never emits. A strict profile could enforce the canonical image, use a fixed 4-to-5 quantum, and decode forward in place. A checked range is required for each complete group. Exactness on a short group needs its own rule. The reprobe uses decode, re-encode, and compare to test exactness. [CPython implementation](https://github.com/python/cpython/blob/v3.12.0/Lib/base64.py) · [Bases sizing and buffer API](bases/src/codec.rs)

Git's line prefix determines how many decoded bytes to keep, from one through 52, and the literal or delta header has its own size. Parse and validate these before passing compressed blocks to the next stage. A decoder can use a fixed 52-byte line buffer. A streaming encoder must buffer a line before emitting its count unless it already knows how much data belongs on that line. Earlier output from a streaming patch parser may belong to a patch that later fails inflation or size validation. [Git binary patch reader](https://github.com/git/git/blob/master/apply.c) · [Git binary diff writer](https://github.com/git/git/blob/master/diff.c)

Adobe ASCII85 replaces a zero group with one character. The largest ordinary output is five symbols per four input bytes, plus framing or a partial group. An upper bound for raw decode is four bytes per input symbol because of the shorthand. Decoded output can outrun unread input. The PDF filter needs a pending group, whitespace policy, and end marker state. In a PDF pipeline the following filter can expand the data further. RFC 1924 can instead use a 16-byte address type and a 20-byte result, with a runtime check that the entire numeral fits in 128 bits. Per-group byte streaming would change that representation. [PDF ASCII85Decode](https://pdf-issues.pdfa.org/32000-2-2020/clause07.html) · [RFC 1924 conversion](https://www.rfc-editor.org/rfc/rfc1924.html#section-4)

##### Minimal examples

- CPython encodes one zero byte as “00”, also decodes “01” to one zero byte, and decodes one dangling “0” to empty output. A strict b85 profile can reject the latter two forms. The full group “~~~~~” uses legal digits and still overflows a four-byte result. [CPython 3.12 source](https://github.com/python/cpython/blob/v3.12.0/Lib/base64.py)
- Git lines “A00000” and “B00000” carry one and two compressed bytes respectively. The five-character group is identical and the prefix tells the framing parser how many bytes to keep. [Git binary patch parser](https://github.com/git/git/blob/master/apply.c)
- Four zero bytes encode as “z” in Adobe ASCII85. The same input length with value one encodes as four exclamation points followed by a double quote. The PDF text “z~>” needs four decoded bytes, more than its three input bytes. A line break inserted into an ordinary group can be ignored, while the end marker closes the filter. [PDF ASCII85Decode](https://pdf-issues.pdfa.org/32000-2-2020/clause07.html)
- For IPv6 address “::1:0:0”, RFC 1924 ends in “1”. Python b85 applied to the same 16 bytes ends in “0”. Both strings have 20 characters in the same alphabet. Their placement of the 128 bits makes them different formats. [RFC 1924](https://www.rfc-editor.org/rfc/rfc1924.html#section-4) · [CPython b85](https://github.com/python/cpython/blob/v3.12.0/Lib/base64.py)

#### 3. Correctness and complexity

The replay reproduced CPython b85 for every sampled byte count from zero through 128 with an independent integer-group encoder. It checked canonical decoding at each two-chunk split, including the incomplete group carried across the split. It tested the permissive tails, invalid digits, overflow, and the RFC 1924 address vector. Git generated and applied a 21,329-byte patch for a synthetic 16 KiB file. The model independently recovered the declared literal and Git's output matched the original file. Ghostscript's ASCII85Decode filter reproduced an eight-byte shorthand fixture, while the replay also checked PDF-style whitespace, missing end markers, and invalid or overflowing groups. These checks use real engines and modeled framing. None of the models introduces a public caller-buffer or retry API. [CPython 3.12](https://github.com/python/cpython/blob/v3.12.0/Lib/base64.py) · [Git apply](https://git-scm.com/docs/git-apply) · [PDF filter rules](https://pdf-issues.pdfa.org/32000-2-2020/clause07.html)

Fixed group conversion takes linear time and constant codec workspace with caller storage. A late invalid digit, bad end marker, or incorrect declared size can require processing the full frame. The 128-bit RFC 1924 case has a fixed conversion bound. Git and PDF decompression, allocation, and output limits are separate from the base encoding.

#### 4. Measurements

The replay measured CPython 3.12.0 on a generated 16 KiB payload, a modeled literal patch reader on the actual Git patch, and a modeled PDF filter on two 4 KiB streams. Git 2.44.0 also ran its real apply check in a fresh fixture directory, including process launch. That step validates the patch without timing file replacement. Ghostscript 9.27 served as an independent filter check. The first two rows have different acceptance rules. The PDF chains used separately encoded inputs that decode to the same output.

| Path                                | P50 / P99 (ms)  | Gap (ms) |
| ----------------------------------- | --------------- | -------- |
| Python b85, standard library        | 2.284 / 3.131   | 0.848    |
| Python b85, strict re-encode check  | 3.680 / 5.039   | 1.360    |
| Git line decode model               | 2.581 / 3.524   | 0.943    |
| Git line decode and inflation model | 2.619 / 3.513   | 0.894    |
| Git apply check process             | 10.736 / 13.460 | 2.723    |
| PDF ASCII85, zero-heavy             | 0.070 / 0.156   | 0.086    |
| PDF ASCII85 and DEFLATE, zero-heavy | 0.015 / 0.033   | 0.018    |
| PDF ASCII85, mixed                  | 0.840 / 1.351   | 0.511    |
| PDF ASCII85 and DEFLATE, mixed      | 0.845 / 1.328   | 0.483    |

The zero-heavy DEFLATE case processes much less ASCII85 text. The mixed input changes little at P50. These results describe the selected inputs and filter chains. The models work on complete in-memory frames, so the timing excludes streaming disk I/O. For the RFC 1924 vector, converting the 128-bit value took 3.86 / 6.38 µs at P50 / P99 with a 2.53 µs gap. Including parsing of the colon-delimited IPv6 input took 8.24 / 23.80 µs with a 15.56 µs gap. This uses Python’s address parser and a positional conversion model.

#### 5. Adoption decision

Keep Git's line framing and PDF's filter chain in their parsers. Keep RFC 1924 conversion with a fixed-size IPv6 API. Defer a Python-compatible b85 profile until a downstream caller specifies the short-tail acceptance it needs and demonstrates an unmet buffer or streaming requirement. Even a strict b85 profile would not provide the Git or PDF format by itself.

## Whole-input radix conversion

### Base58, Base36, and Base62

#### 1. Caller and alternatives

Solana's address parser accepts Bitcoin-style Base58 and uses five8 to recover a fixed 32-byte array. Bitcoin Core and bs58 are alternatives for Bitcoin-style byte strings, and bs58 offers caller-supplied buffers. IPFS uses lowercase Multibase Base36 for selected CID and IPNS representations, including DNS-safe labels. A CID parser consumes the marker and examines the decoded header. Segment's KSUID uses 27 Base62 characters for a 20-byte value containing a time field and a random payload. The reference implements fixed-size conversion. [Solana address parser](https://github.com/anza-xyz/solana-sdk/blob/master/address/src/lib.rs) · [bs58 buffers](https://docs.rs/bs58/latest/bs58/#decoding-into-an-existing-buffer) · [IPFS CID specification](https://github.com/ipfs/specs/blob/main/src/cid.md) · [KSUID reference](https://github.com/segmentio/ksuid)

#### 2. Wire format and API fit

Generic Bitcoin Base58, Multibase Base36, and unpadded whole-value Base62 convert a single positional value. Exact encoded length depends on its magnitude and the leading-zero rule. Base58 and Multibase Base36 preserve leading zero bytes as leading zero digits. Uppercase and lowercase Base36 have separate markers in Multibase. Base62 needs an explicit alphabet order and zero-preservation rule. Fixed widths hide variable sizing in special cases such as KSUID, whose representation is zero-extended to 27 characters. [Bitcoin Core Base58](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp) · [Multibase Base36](https://github.com/multiformats/multibase/blob/master/rfcs/Base36.md) · [Multibase registry](https://github.com/multiformats/multibase/blob/master/multibase.csv) · [KSUID Base62](https://github.com/segmentio/ksuid/blob/master/base62.go)

A bound based on length can reserve caller storage. A fixed address or identifier type can know its expected decoded capacity before conversion. Symbol, numeric overflow, and fixed-length checks are runtime rules. A failed size check can be retried with sufficient storage if the source was retained. Each new digit changes the whole accumulated number. A forward in-place group loop or a bounded stream that emits stable leading output cannot provide the generic conversion. A separate API can use a caller workspace of a size proportional to the value or small stack storage for a fixed-size type. [Bases streaming contract](bases/src/stream.rs) · [Bitcoin Core implementation](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp)

##### Minimal examples

- Bitcoin Base58 encodes byte 01 as “2” and byte FF as “5Q”. Appending a zero byte to 01 gives “5R” for 01 00. Prepending zero instead gives “12” for 00 01. Input length alone does not determine the output length, and seeing the first byte does not establish the first output digit. [Bitcoin Core tests](https://github.com/bitcoin/bitcoin/blob/master/src/test/data/base58_encode_decode.json)
- In lowercase Multibase Base36, the byte 01 gives “k1” and 01 00 gives “k74”. A zero byte prefixed to 01 gives “k01”. Uppercase “K” also changes the outer format selection. An ordinary number parser loses the leading zero byte. [Multibase Base36 rules](https://github.com/multiformats/multibase/blob/master/rfcs/Base36.md)
- Two Base62 alphabets can both accept “A” and give values 10 and 36. In KSUID, the 27-character value “aWgEPTl1tmebfsQzFP4bxwgy80V” fits 20 bytes exactly. Changing its last digit to “W” exceeds that width. [KSUID alphabet and bounds](https://github.com/segmentio/ksuid)

#### 3. Correctness and complexity

The replay verified published Bitcoin Base58 examples for empty input, ordinary digits, preserved zero bytes, and a nonzero value with a leading zero. It checked a modeled Solana address at its 32-byte width, rejected short and overflowing values, validated KSUID's minimum and maximum and rejected the successor, and verified the fields in a synthetic Base36 CID. It round-tripped generated inputs at byte counts through 128 for the three selected alphabets. Fixed-width and variable-width tests distinguish shape from alphabet and magnitude errors. [Bitcoin Core vectors](https://github.com/bitcoin/bitcoin/blob/master/src/test/data/base58_encode_decode.json) · [Solana address parser](https://github.com/anza-xyz/solana-sdk/blob/master/address/src/lib.rs) · [KSUID spec and range](https://github.com/segmentio/ksuid)

A conventional repeated multiply or divide conversion scans a growing integer and takes quadratic worst-case work and linear additional storage for unconstrained inputs. Checking a fixed caller's size bound first caps the work for malformed input. Leading-zero preservation can be handled in a single scan. Whole-input streaming would need the framing bound and buffered conversion state.

#### 4. Measurements

CPU timings use a Python arbitrary-precision conversion model and the actual widths taken from the three callers. The bounded paths include each modeled type or header check. The larger Base58 inputs show growth on the same implementation. They are synthetic sizing points. These numbers do not benchmark five8, a live IPFS gateway, or the Go KSUID library.

| Path                                    | P50 / P99 (µs)   | Gap (µs) |
| --------------------------------------- | ---------------- | -------- |
| Base58 digits for 32 bytes              | 9.56 / 27.41     | 17.85    |
| 32-byte address model                   | 9.67 / 27.20     | 17.53    |
| Base58 digits for 256 bytes             | 89.23 / 171.68   | 82.46    |
| Base58 digits for 1,024 bytes           | 724.60 / 1131.20 | 406.60   |
| Base36 digits for 36 bytes              | 12.00 / 31.30    | 19.30    |
| Base36 text through CID fields          | 13.42 / 32.73    | 19.30    |
| Base62 digits for 20 bytes              | 5.59 / 5.72      | 0.14     |
| Base62 text through fixed KSUID payload | 5.70 / 5.84      | 0.15     |

The generic Base58 P50 rose from 9.56 to 724.60 µs across a 32-fold increase in binary input. The bounded formats process complete values. They offer no representative workload that can deliver an output prefix before knowing the value.

#### 5. Adoption decision

Use five8 for the Solana caller, a CID implementation for Base36 labels, the KSUID implementation for KSUID text, and a buffer-oriented Base58 library where a generic byte string is needed. Consider a separate bounded or caller-workspace API only if those interfaces leave a concrete downstream gap. A fixed-quantum Bases profile cannot provide the same size and streaming contract.

## Protocol framing and checksums

### PHC strings and IMAP mailbox names

#### 1. Caller and alternatives

PHC strings carry the algorithm, version, parameters, salt, and output consumed by a password-hash parser. Argon2id is a concrete caller. Its B64 fields use the standard unpadded Base64 alphabet. IMAP4rev1 clients and servers use modified UTF-7 for legacy mailbox names. IMAP4rev2 uses UTF-8 names. These operations live at their respective parser boundaries. [PHC format](https://c2sp.org/phc-strings#b64) · [Rust PasswordHash](https://docs.rs/password-hash/latest/password_hash/struct.PasswordHash.html) · [IMAP4rev1](https://www.rfc-editor.org/rfc/rfc3501.html#section-5.1.3) · [IMAP4rev2](https://www.rfc-editor.org/rfc/rfc9051.html#section-5.1)

#### 2. Wire format and API fit

PHC fields already fit the current unpadded Base64 profile, including sizing, caller buffer checks, and canonical tail validation. The PHC parser selects the algorithm and validates field lengths and parameters. A modified UTF-7 adapter needs to distinguish direct ASCII, escaped ampersands, and shifted unpadded Base64 with comma for slash. It then decodes UTF-16BE and handles character boundaries. Wire length depends on the mix of direct and shifted text. A streaming adapter needs shift, partial-digit, and partial UTF-16 state and to report unterminated runs. An invalid input must be corrected before a retry. Reusing or writing into a caller buffer depends on the adapter's chosen output type and sizing policy. [PHC B64](https://c2sp.org/phc-strings#b64) · [Modified UTF-7 rules](https://www.rfc-editor.org/rfc/rfc3501.html#section-5.1.3)

##### Minimal examples

- In the illustrative PHC string “$example$c2FsdA$Zg”, the B64 field “Zg” decodes to “f”. Passing the complete string to a Base64 decoder includes the delimiter and algorithm name. A canonical field decoder also rejects “Zh” for its nonzero unused bits. [PHC B64](https://c2sp.org/phc-strings#b64)
- “A&-B” names “A&B”. “&U,BTFw-” names “台北” and the comma is a shifted digit. “&Jjo!” lacks the character that closes the shift and must fail. An alphabet-only profile cannot interpret those boundaries. [IMAP4rev1 examples](https://www.rfc-editor.org/rfc/rfc3501.html#section-5.1.3)

#### 3. Correctness and complexity

The replay parsed the published PHC Argon2id example, recovered the salt and parameters, and verified the digest with OpenSSL 3.6.3. It rejected a malformed parameter and a noncanonical Base64 tail. For IMAP it decoded the RFC's example containing Chinese and Japanese, plus the escaped ampersand, and verified the bad-shift cases. The model handles these fixtures. A production mailbox parser also needs its protocol's full acceptance rules. Framing and base conversion are linear in the input with bounded bit and delimiter state. Argon2's work and memory are governed by the selected parameters. [PHC example](https://c2sp.org/phc-strings#example) · [OpenSSL Argon2](https://docs.openssl.org/3.2/man7/EVP_KDF-ARGON2/) · [IMAP4rev1 examples](https://www.rfc-editor.org/rfc/rfc3501.html#section-5.1.3)

#### 4. Measurements

| Path                     | P50 / P99 (µs) | Gap (µs) |
| ------------------------ | -------------- | -------- |
| PHC digest field         | 1.11 / 1.22    | 0.10     |
| PHC field parsing model  | 3.42 / 5.06    | 1.64     |
| IMAP one shifted run     | 1.56 / 1.81    | 0.25     |
| IMAP whole mailbox model | 4.77 / 6.14    | 1.37     |

OpenSSL recomputed the digest from the published salt, parameters, password, and secret. Its local process including Argon2id took 165.00 / 170.82 ms at P50 / P99, with a 5.82 ms gap and 50 observations per run. This sets the scale of the KDF for this one example. It does not measure an authentication service or a live IMAP exchange.

#### 5. Adoption decision

Reuse the existing unpadded Base64 profile for PHC fields. Keep algorithm checks with the password-hash parser. An IMAP4rev1 compatibility adapter belongs with the mailbox parser. Use UTF-8 directly for IMAP4rev2.

### MIME, PEM, and OpenPGP armor

#### 1. Caller and alternatives

A MIME parser decodes a content-transfer-encoded body. PEM readers such as OpenSSL select the type from matching boundary labels and decode the body before reading its DER structure. An OpenPGP reader recognizes armor headers, body, and an optional legacy CRC24 footer before parsing packets. Existing parsers implement those surrounding rules. Each can reuse standard Base64 once it has identified and normalized the body. [MIME Base64](https://www.rfc-editor.org/rfc/rfc2045.html#section-6.8) · [PEM textual encodings](https://www.rfc-editor.org/rfc/rfc7468.html) · [OpenPGP armor](https://www.rfc-editor.org/rfc/rfc9580.html#section-6)

#### 2. Wire format and API fit

Line breaks, labels, optional metadata, and checksums affect envelope length. Payload sizing can use the number of body symbols after parsing. A streaming adapter can retain a partial line, an unfinished Base64 group, and footer state, with any line length and allocation limits chosen at that boundary. An in-place body decoder can contract normalized Base64 within the input buffer, while a parser that needs original labels or error locations may keep the envelope. A bad end label or invalid typed object can be discovered after earlier bytes were emitted. Whole-object validation needs either a transactional output boundary or documented partial output. OpenPGP RFC 9580 forbids rejecting the object solely because the optional CRC footer is absent, malformed, or mismatched. [RFC 7468 boundaries](https://www.rfc-editor.org/rfc/rfc7468.html#section-2) · [RFC 9580 CRC24 policy](https://www.rfc-editor.org/rfc/rfc9580.html#section-6.1) · [Bases I/O semantics](bases/src/io.rs)

##### Minimal examples

- In MIME, “Zm9v” followed by a line break and “YmFy” yields “foobar”. The line break is accepted at the transport boundary and rejected by a strict RFC 4648 Base64 decoder. [MIME Base64](https://www.rfc-editor.org/rfc/rfc2045.html#section-6.8) · [RFC 4648 §3.3](https://www.rfc-editor.org/rfc/rfc4648.html#section-3.3)
- A PEM body can decode to the same DER bytes even if a “PUBLIC KEY” opening label is followed by a “CERTIFICATE” end label. A matching-label parser rejects that envelope. [RFC 7468 labels](https://www.rfc-editor.org/rfc/rfc7468.html#section-2)
- The OpenPGP body “YWJj” yields three bytes. A following “=uhx7” line carries the optional CRC24 of those bytes. Joining the two lines as Base64 misinterprets the marker as padding. The body still decodes with a footer of “=uhx6”, which differs from its computed CRC. [OpenPGP optional checksum](https://www.rfc-editor.org/rfc/rfc9580.html#section-6.1)

#### 3. Correctness and complexity

CPython's email parser decoded a wrapped 4 KiB MIME body. A separate file adapter verified both per-line and batched writes against the same 64 KiB source. OpenSSL's public-key reader reproduced a 44-byte Ed25519 SubjectPublicKeyInfo, and the model rejected a mismatched PEM label. The armor model verified the published CRC algorithm against “abc” and checked absent, correct, incorrect, and malformed footer handling. The armor test covers framing and body bytes. It carries no claim about OpenPGP packet or signature validity. Each adapter can run in linear time, and earlier output or partial state may exist when a later boundary fails. [OpenSSL pkey](https://docs.openssl.org/master/man1/openssl-pkey/) · [Ed25519 SubjectPublicKeyInfo](https://www.rfc-editor.org/rfc/rfc8410.html#section-4) · [OpenPGP CRC24](https://www.rfc-editor.org/rfc/rfc9580.html#section-6.1)

#### 4. Measurements

| Path                                      | P50 / P99 (µs)  | Gap (µs) |
| ----------------------------------------- | --------------- | -------- |
| MIME Base64 body, 4 KiB                   | 9.11 / 25.32    | 16.20    |
| MIME message through CPython email parser | 126.90 / 250.89 | 123.99   |
| PEM Base64 body                           | 0.77 / 0.99     | 0.22     |
| PEM labels and body model                 | 1.52 / 17.29    | 15.77    |
| OpenPGP Base64 body                       | 0.44 / 0.50     | 0.06     |
| OpenPGP armor model                       | 1.74 / 1.92     | 0.17     |
| OpenPGP armor model plus CRC computation  | 5.44 / 6.16     | 0.72     |

The file probe read the same CRLF-wrapped 64 KiB MIME body in 16 KiB chunks and sent decoded bytes to the null device. Each path made seven POSIX reads including EOF. Per-line output made 1,150 writes. Batching complete lines within each read made six writes. These paths use unbuffered writes and make zero flush or sync calls. Decoded contents were also verified through a real output file outside timing.

| Path                                   | P50 / P99 (µs)    | Gap (µs) |
| -------------------------------------- | ----------------- | -------- |
| Write each line, total                 | 1641.02 / 2311.88 | 670.85   |
| Batch each read, total                 | 336.97 / 547.60   | 210.63   |
| Write each line, first completed write | 30.61 / 72.53     | 41.91    |
| Batch each read, first completed write | 57.97 / 108.82    | 50.84    |

Batching increased first-output P50 from 30.61 to 57.97 µs and reduced total P50 from 1.641 to 0.337 ms for the cached-file fixture. PEM and OpenPGP model timings end at the decoded bytes or CRC. Certificate validation, packet verification, and network transport remain outside the measured scope.

#### 5. Adoption decision

Keep line wrapping, labels, and the optional OpenPGP footer in protocol adapters. Reuse the existing Base64 codecs for the body. The MIME replay shows how write batching changes the number of sink calls using the same encoding. It provides an adapter optimization without changing wire or validation policy.

### Base58Check, Bech32, and Bech32m

#### 1. Caller and alternatives

Bitcoin uses Base58Check for several versioned payloads. The Bitcoin Core implementation handles radix conversion and verifies a four-byte checksum. SegWit address readers use Bech32 for version 0 and Bech32m for versions 1 through 16. Both have a human-readable network prefix, a separator, 5-bit data, and a checksum. Existing address libraries already validate those fields together. [Bitcoin Core Base58Check](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp) · [BIP 173](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki) · [BIP 350](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki)

#### 2. Wire format and API fit

Base58Check encodes the entire version, payload, and checksum. Length depends on the combined value and leading zeros. Bech32 and Bech32m can compute the exact output size from the human-readable prefix and the count of 5-bit values. Address decoders also constrain the separator, case, network, witness version, program size, unused bits, and checksum variant at runtime. The Bech32 checksum can be accumulated as input arrives. A successful address must wait for the full check and applicable version rules. Decode capacity for fixed witness types comes from their payload size, and a bounded parser can fill a small temporary buffer before returning a typed result. A failed checksum requires corrected input. [Base58Check](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp) · [BIP 173 format](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#bech32) · [BIP 350 validation](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki)

##### Minimal examples

- The illustrative Base58Check token “18AV53K” gives hexadecimal bytes 00 01 18 40 1E 66. Changing its last digit to “L” preserves the version and payload but changes the checksum. Plain Base58 still produces bytes, while the envelope validator rejects it. [Bitcoin Core Base58Check](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp)
- The generic vectors “A12UEL5L” and “A1LQFN3A” carry the same human-readable prefix and empty data, with Bech32 and Bech32m checksums respectively. Both lack a witness version. A valid mainnet witness address can also fail the same parser when a testnet prefix is required. [BIP 173 vectors](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#test-vectors) · [BIP 350 vectors](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki#test-vectors-for-bech32m)

#### 3. Correctness and complexity

The replay checked the sample Base58Check token and a known versioned 21-byte payload, and detected the checksum mutation. It reproduced the two generic Bech32 vectors and BIP 350 witness programs for versions 0 and 1, rejected a mixed-case token, and checked incorrect network and checksum. Base58 conversion dominates the unconstrained radix complexity. The Bech32 checksum is linear and uses fixed state, with a maximum input length of 90 under the address standard. [Base58Check source](https://github.com/bitcoin/bitcoin/blob/master/src/base58.cpp) · [BIP 173 vectors](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki#test-vectors) · [BIP 350 vectors](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki#test-vectors-for-bech32m)

#### 4. Measurements

| Path                        | P50 / P99 (µs) | Gap (µs) |
| --------------------------- | -------------- | -------- |
| Base58 digits only          | 1.81 / 17.24   | 15.43    |
| Base58Check envelope        | 3.52 / 21.95   | 18.43    |
| Bech32m prefix and checksum | 56.69 / 148.39 | 91.70    |
| Bech32m witness fields      | 73.04 / 173.10 | 100.06   |

These Python probes time complete tokens and include no file or network I/O. The Base58Check increment includes two SHA-256 invocations. The Bech32m witness row adds reconstruction of the program and version-specific checks. Cross-language speed comparisons are outside this baseline.

#### 5. Adoption decision

Use a protocol-specific address API. It can return versioned or typed values and enforce network and checksum policy. The fixed-quantum codec interface would expose only a subset of the required checks.

## ECMA-426 source maps

### 1. Caller and wire format

Vite 8 uses the Rust bundler Rolldown, whose source map crate uses oxc_sourcemap. The published first edition of ECMA-426 defines the mappings field as groups of Base64 VLQ integers with comma-separated segments and semicolon-separated generated lines. A VLQ digit uses the standard Base64 alphabet, with one continuation bit per digit and a sign bit in the first digit. The specification gives “iB” as the representation of the integer 17. For an inline map, oxc_sourcemap separately encodes the complete UTF-8 JSON document with standard padded Base64 and adds a data URL prefix. [Vite 8](https://vite.dev/blog/announcing-vite8) · [Rolldown dependencies](https://docs.rs/crate/rolldown_sourcemap/1.3.1) · [ECMA-426 first edition](https://tc39.es/ecma426/2024/) · [oxc_sourcemap data URL](https://docs.rs/oxc_sourcemap/latest/src/oxc_sourcemap/sourcemap.rs.html#88-92) · [RFC 2397](https://www.rfc-editor.org/rfc/rfc2397.html#section-2)

### 2. API fit and correctness

Inner encoded size depends on each integer's magnitude. A streaming parser can retain the partial integer and the previous mapping fields, with the generated-column accumulator reset at each new generated line. It must account for the specified 32-bit VLQ limit and incomplete integers as well as the segment grammar. In the outer layer, JSON byte length determines the exact padded Base64 size, and the existing byte codec supports caller buffers and incremental writes. [ECMA-426 first edition](https://tc39.es/ecma426/2024/) · [Bases sizing and streaming contracts](bases/ARCHITECTURE.md)

An independent check with Node.js 24.1.0 used a version 3 map with one source named “input.js”, no names, and mappings “AAAA,iBAAA”. It recovered the JSON bytes from the padded Base64 data URL payload and used Node's SourceMap to confirm generated columns 0 and 17 on line 0, both mapping to original column 0. The check covers a published VLQ example in a complete mapping. A compatibility comparison should also exercise the 32-bit boundary, an unterminated continuation, a delimiter within a value, and the generated-column reset across lines. [ECMA-426 first edition](https://tc39.es/ecma426/2024/)

### 3. Adoption decision

Keep VLQ and mapping state in the source map library. Reuse the existing standard Base64 profile for the data URL body. The inspected helper builds the JSON, a Base64 string, and the final URL. A follow-up can compare that path with appending Base64 directly to the prefixed output string, using identical JSON bytes and measuring the complete URL construction. [oxc_sourcemap data URL](https://docs.rs/oxc_sourcemap/latest/src/oxc_sourcemap/sourcemap.rs.html#88-92) · [Bases caller-buffer and append APIs](bases/src/codec.rs)

## W3C Trace Context

### 1. Caller and wire format

The W3C version 00 traceparent header carries a version, a trace ID, a parent span ID, and flags. The IDs occupy 32 and 16 lowercase hex characters respectively, decoding to exactly 16 and 8 bytes. The propagator remains responsible for header structure, version, flags, and the rule that an all-zero ID is invalid. The Rust OpenTelemetry SDK 0.33.1 collects the hyphen-separated fields in a Vec, then checks each ID for uppercase before parsing it as an integer. The existing strict lowercase Base16 profile can decode each canonical ID directly into its fixed-size array. [W3C Trace Context](https://www.w3.org/TR/trace-context/#traceparent-header) · [OpenTelemetry Rust SDK 0.33.1](https://docs.rs/crate/opentelemetry_sdk/0.33.1/source/src/propagation/trace_context.rs) · [Bases Base16 policies](bases/src/base16.rs)

### 2. SDK compatibility experiment

The temporary SDK build measured a faster path for canonical IDs while preserving the released SDK's behavior. It tried strict Base16 first and fell back to the original parser on failure. The fallback kept accepting short IDs such as “00-1-2-01”, which violate the W3C version 00 field widths. A separate change took four fields directly from the split iterator and retained the original version check for extra fields. The preflight compared the resulting SpanContext with the unmodified release on the W3C example, 512 generated valid headers, 330 single-position substitutions of the example, and explicit checks including a zero parent ID, short IDs, and a future version with an extension. [W3C field widths](https://www.w3.org/TR/trace-context/#traceparent-header-field-values) · [OpenTelemetry Rust SDK 0.33.1](https://docs.rs/crate/opentelemetry_sdk/0.33.1/source/src/propagation/trace_context.rs)

Four paths ran in the same release executable on an Intel Core i5-8279U with macOS 15.8.3 and Rust 1.100.0, thin LTO, and one codegen unit. Each path ran five batches of one million extractions with rotated peer order. A borrowed header carrier supplied the same inputs to every path. The timer covered SDK extraction from the carrier, creation of the resulting Context, and its drop. Network I/O and HTTP header parsing were outside the timed interval. Cells report the median and full range of batch elapsed time in milliseconds.

| Path                                 | Traceparent only | With two tracestate members |
| ------------------------------------ | ---------------- | --------------------------- |
| Published OpenTelemetry SDK          | 411 [408–429]    | 1221 [1215–1244]            |
| Bases for fixed-width hex IDs        | 293 [291–301]    | 1086 [1084–1163]            |
| Split fields without a temporary Vec | 327 [325–371]    | 1141 [1134–1190]            |
| Both changes                         | 211 [211–220]    | 1023 [1016–1053]            |

The hex change alone reduced the batch median by about 29% for traceparent alone and 11% with the two tracestate members. The combined changes reduced the medians by about 49% and 16% respectively. These local SDK measurements show the effect of changing ID parsing separately from field splitting.

To reproduce the input corpus, multiply each integer from 1 through 512 by the hexadecimal constant 9e3779b97f4a7c15 with 64-bit wrapping. Use the result as the span ID and concatenate it with its 29-bit left rotation to form the trace ID. Alternate flags 01 and 00. Cycle through the headers in order, first with an absent tracestate and then with “vendor1=opaqueValue1,vendor2=opaqueValue2”.

### 3. Adoption decision

Use the existing strict lowercase Base16 profile for canonical IDs and keep header structure, version, flags, and the nonzero ID rule in the propagator. A conforming version 00 parser rejects IDs with the wrong width. Retaining the fallback is a separate SDK compatibility decision. Evaluate any SDK change against its conformance tests and deployment workloads. [W3C field widths](https://www.w3.org/TR/trace-context/#traceparent-header-field-values)

## Cryptographic use cases

These cases illustrate encoding requirements in Rust cryptographic software. Bases defines byte layout, validation, sizing, and buffer behavior. Its public API provides no constant-time or side-channel guarantee. Where key material is secret, choose a codec and surrounding parser with an execution and memory-handling contract appropriate to that use. The existing throughput benchmarks compare codecs on matched wire bytes. Timing leakage requires a separate evaluation. [Bases security scope](bases/README.md#strictness-and-security) · [Benchmark scope](benchmarks/README.md)

### Private-key PEM

RustCrypto's pem-rfc7468 uses base64ct for the Base64 body. The same standard Base64 payload representation is used for public certificates and unencrypted private keys. For fixed input length, base64ct documents best-effort constant-time behavior with respect to content. The PEM envelope and DER key parser have their own behavior to assess. Keep the existing PEM path for private-key callers with side-channel requirements. [RustCrypto PEM body codec](https://docs.rs/pem-rfc7468/latest/src/pem_rfc7468/lib.rs.html#101-105) · [base64ct timing scope](https://docs.rs/base64ct/1.8.3/base64ct/#implementation) · [RFC 7468 private-key format](https://www.rfc-editor.org/rfc/rfc7468.html#section-10)

### bcrypt and SHA-crypt Base64

The Rust bcrypt implementation uses a custom alphabet with standard most-significant-bit-first grouping and no padding. It encodes 16 salt bytes as 22 characters and 23 hash bytes as 31 characters, then places the two fields next to each other. Each field has its own terminal bits. The combined 53-character text has an impossible length for a single unpadded Base64 payload. The password-hash parser checks the field widths and version and parses the cost. [rust-bcrypt implementation](https://github.com/Keats/rust-bcrypt/blob/master/src/lib.rs)

SHA-crypt uses a different alphabet, emits the low six bits of each packed value first, and serializes digest bytes in an algorithm-specific order. The RustCrypto sha-crypt crate handles the complete hash format, and Base64ShaCrypt provides the payload conversion. Use these existing implementations. A bcrypt alphabet could fit the byte codec contract if a downstream caller identifies a gap. SHA-crypt interoperability also depends on bit order and digest layout. [libxcrypt SHA-512-crypt reference](https://github.com/besser82/libxcrypt/blob/develop/lib/crypt-sha512.c) · [RustCrypto sha-crypt](https://docs.rs/sha-crypt/0.6.0/sha_crypt/) · [Base64ShaCrypt](https://docs.rs/base64ct/1.8.3/base64ct/struct.Base64ShaCrypt.html)

### JWK integer and coordinate fields

RFC 7518 uses unpadded Base64url for RSA Base64urlUInt fields and elliptic-curve coordinates. An RSA modulus or exponent uses the minimum number of unsigned big-endian octets. P-256 coordinates occupy exactly 32 octets, including any leading zero octet needed for that width. A decoder can recover either octet sequence with the existing Base64url profile and let the key parser enforce the corresponding width, minimality, and key validity rules. The Rust jsonwebtoken crate exposes separate RSA and EC component constructors. [RFC 7518 Base64urlUInt](https://www.rfc-editor.org/rfc/rfc7518.html#section-2) · [RFC 7518 key fields](https://www.rfc-editor.org/rfc/rfc7518.html#section-6) · [jsonwebtoken constructors](https://docs.rs/jsonwebtoken/latest/jsonwebtoken/struct.DecodingKey.html)

### EIP-55 address checksums

EIP-55 derives the capitalization of hexadecimal letters from Keccak-256 of the lowercase address text without the prefix. Changing the case of a letter in a checksummed address preserves the 20 decoded bytes and changes the checksum spelling. A case-insensitive Base16 codec and a typed, checksum-validating address parser therefore enforce different properties. Alloy already exposes the latter through its Address API. [EIP-55 specification and vectors](https://eips.ethereum.org/EIPS/eip-55) · [Alloy Address](https://docs.rs/alloy/latest/alloy/primitives/struct.Address.html)

## Follow-up measurements

These follow-ups extend the earlier codec measurements to additional local boundaries. The replay uses Python 3.12.0 on the same x86-64 macOS 15.8.3 machine. The named models use synthetic inputs. The ZBar rows include process launch and PNG input. For the 91- and 771-byte examples, the scan text and compressed bytes matched the fixture references. For the 165-byte signed example, the probe reconstructed the CBOR signing input, verified Ed25519 with the published public key, checked the issuer, time claims, identifier, and full name against the fixture, and rejected a changed signature. It used a fixture-specific CBOR reader and the cryptography library. [Claim 169 fixtures](https://github.com/idpass/claim-169/tree/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/test-vectors/valid) · [CBOR signature verification](https://www.rfc-editor.org/rfc/rfc9052.html#section-4.4) · [CWT claims](https://www.rfc-editor.org/rfc/rfc8392.html#section-3)

| Path                                                | P50 / P99 (µs)      | Gap (µs) |
| --------------------------------------------------- | ------------------- | -------- |
| Claim 169 minimal, Base45 only                      | 56.92 / 131.62      | 74.71    |
| Claim 169 minimal, Base45 and inflate               | 57.48 / 133.63      | 76.15    |
| Claim 169 minimal, PNG through inflation            | 30825.54 / 33764.15 | 2938.61  |
| Claim 169 example, Base45 only                      | 484.45 / 819.28     | 334.83   |
| Claim 169 example, Base45 and inflate               | 485.97 / 811.85     | 325.88   |
| Claim 169 example, PNG through inflation            | 59701.28 / 63047.91 | 3346.64  |
| Claim 169 signed, Base45 and inflate                | 103.19 / 183.12     | 79.92    |
| Claim 169 signed, text through signature and claims | 224.43 / 423.58     | 199.16   |
| Claim 169 signed, PNG through signature and claims  | 33660.39 / 51125.03 | 17464.64 |
| Crockford integer, 26 digits                        | 5.32 / 5.56         | 0.24     |
| ULID width and range check plus conversion          | 5.52 / 7.85         | 2.33     |
| Wallet model, 36 fields with decode and compare     | 739.22 / 1269.63    | 530.41   |
| Wallet model, 36 fields with explicit tail checks   | 479.57 / 768.12     | 288.55   |
| Geohash query model, 192 cells via text             | 800.99 / 1329.17    | 528.19   |
| Geohash query model, 192 cells, direct bounds       | 500.98 / 884.11     | 383.13   |
| CID list model, 64 Base2 lines                      | 993.93 / 1471.92    | 477.99   |
| CID list model, 64 Base8 lines                      | 448.02 / 749.73     | 301.71   |

The wallet model parses synthetic JSON records with 16-, 32-, and 64-byte fields and compares two exact-spelling policies. Both decoded the same records and rejected incorrect field widths and nonzero tail bits. The rectangle query model checks bounding boxes and original points for 1,536 generated locations and agrees with a direct point scan. The CID list model includes line framing, marker dispatch, decoding, and header checks, and both variants recovered identical CIDs. The ULID replay also rejects every first symbol outside 0–7. [Taler backup design](https://docs.taler.net/design-documents/092-incremental-backup-sync.html) · [Qdrant geographic filtering](https://qdrant.tech/blog/geo-polygon-filter-gsoc/) · [CID specification](https://github.com/ipfs/specs/blob/main/src/cid.md) · [ULID range rule](https://github.com/ulid/spec#overflow-errors-when-parsing-base32-strings)

## Reproduction and limits

### Environment

Measurements ran on x86-64 macOS 15.8.3. The Rust probes used rustc 1.100.0 at optimization level 3. The Python comparisons used CPython 3.12.0 with zlib 1.2.12. External checks used Git 2.44.0, Ghostscript 9.27, OpenSSL 3.6.3 with Argon2id, ZBar 0.23.93, and cryptography 49.0.0 for the Ed25519 fixture. The ZeroMQ probes linked against libzmq 4.3.5.

### Procedure

Run python3 benchmarks/base45_claim169.py --test for the Base45 and Claim 169 preflight, or python3 benchmarks/base45_claim169.py for timing. The script requires Python 3.12 or newer, curl, and Rust with Cargo. It pins the Claim 169 revision and base45 3.2.0, generates a fresh dependency lockfile for each run, and prints the compiler and selected dependency versions. Both timed paths share that run's lockfile. The script reproduces the correctness checks and timing procedure. Repeating the recorded build requires the original lockfile because other dependency versions can change between runs. Use --rounds to size a batch and then hold the counts fixed. The earlier scratch and model measurements use the procedures below.

1. Run cargo x test for the workspace checks. For each survey candidate, start with the published vectors and malformed cases linked in its correctness section. Compare decoded bytes against the reference before timing. Where the probe exposes chunked or caller-buffer operations, exercise each two-chunk split, the exact output capacity, a one-byte-short buffer, retry, and finalization.
2. For Python b85, seed Python's random.Random with 1985. Generate one sample at every size from zero through 128 bytes, then generate a 16 KiB file as one zero byte followed by 16,383 bytes from the same generator. In a temporary directory, generate its patch with git diff --no-ext-diff --binary --no-index -- /dev/null sample.bin. Remove the file, run git apply --check, then apply the patch and compare bytes. Time the apply check separately from the in-memory line decode with and without inflation. For the Python b85 comparison append one ASCII exclamation point to the fixture to exercise an unpadded tail. For the PDF comparison use 4 KiB of zeros and the first 4 KiB of the generated file. Encode each directly as ASCII85 and separately after zlib compression. Check the eight-byte ASCII85 shorthand example with Ghostscript's ASCII85Decode filter.
3. For Claim 169, take the qr_data fields from minimal.json, claim169-example.json, and ed25519-signed.json at the pinned upstream revision. Decode the original text as the compressed-byte reference. Generate PNG images in alphanumeric mode with QR error correction M, boosting disabled, a four-module quiet zone, and five pixels per module. Scan with zbarimg --quiet --raw. Remove only the scanner's final newline, compare the text byte for byte, and then decode Base45 and inflate. For the signed case, reconstruct the Sign1 signature input with empty external associated data, verify using the fixture's public key, compare the CWT claims with the expected values, and repeat after flipping a signature bit. [Claim 169 fixtures](https://github.com/idpass/claim-169/tree/5bd8f24d1e131e379bccbae524bd01b75d09e7e2/test-vectors/valid) · [QR encoder](https://github.com/nayuki/QR-Code-generator/tree/v1.8.0) · [CBOR signature verification](https://www.rfc-editor.org/rfc/rfc9052.html#section-4.4)
4. For the follow-up models, use Python random.Random with seed 7258 for the radix corpus and 7259 for the wallet, Geohash, and CID corpus. Generate the 12 wallet records first with 16-, 32-, and 64-byte fields. Then sample 192 distinct three-character Geohash cells and generate eight uniform points in each. Use the rectangle from longitude −42.7° to 19.5° and latitude −12.5° to 47.1°, and confirm both query paths against an exact point scan. Generate the 64 raw CIDs last using 32 generated digest bytes per CID and encode the same list as Base2 and Base8. Confirm equality after parsing both line lists.
5. For streaming MIME, repeat byte values 0 through 255 until the body is 64 KiB, wrap its Base64 text at 76 characters with CRLF, and use 16 KiB reads. Compare a write per decoded line with a single write for all complete lines in each read. Verify the output with a real file, then time both paths against the null device. For Z85, repeat the same measurement boundaries in its measurement section. Count read, write, and flush calls and measure through the first completed write separately from total elapsed time.
6. For the Python readings, prepare inputs outside the timer. Time each path with a monotonic nanosecond clock, rotating the order between observations. Use three runs with 800 observations per path per run by default. Use 400 for the CPython MIME message comparison, 300 for wallet and CID lists, 250 for the Geohash query, 240 for the in-memory Base85 cases, 180 for the MIME file comparison, 75 for the Git subprocess, 55 for the ZBar subprocess, and 50 for the OpenSSL KDF subprocess. Warm up each path for one fifth of its sample count, rounded down. Sort each run's observations, take its nearest-rank P50 and P99, then report the median of each percentile across the three runs and their difference. The Rust measurement sections give their own sample counts and warm-up details.

### Limits

The measurements cover local tools, the instrumented Claim 169 Rust decoder, and modeled boundaries. Phone camera capture, deployed trust policy, production wallet restore, GNS resolution, WKD HTTPS and certificate parsing, a live Qdrant index, Kubo, and GNU basenc itself remain outside those timings. The local sandbox rejected a loopback bind for a WKD HTTP test. The Git check measures the real patch parser, and the Z85 key probe exercises the real libzmq socket option.

Workspace tests passed in debug and release configurations, and the workspace benchmark preflight passed. A sandboxed cargo x lint run stopped at Taplo startup when macOS SystemConfiguration returned a null object. The complete lint workflow passed outside the sandbox. These workspace checks cover the existing library. The survey replay checks the Base45 variants and Claim 169 path separately.
