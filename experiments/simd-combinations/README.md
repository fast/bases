# SIMD combination experiment

This is a preliminary experiment on the x86 SIMD kernels, based on fast/bases commit 197c8f89c20e38bcdf42d2041abb93805a0affea. The branch contains the bounded encoding and output-capacity decoding changes, the strict Base32Hex decoder, and overlapping blocks for Base32 tails. The pull request explains the selection and compares the earlier 7-optimization and 11-optimization versions. Some changes in 11-optimization need a separate security review.

## Reproduce

- From this checkout, run python3 experiments/simd-combinations/check_math.py. It checks the finite character and word domains, 40-bit packing, and the overlapping load geometry. Python 3.12 or later can also run the benchmark driver.
- Run python3 experiments/simd-combinations/run.py /tmp/bases-simd-results with a new output directory. It builds the checked-out library and two copies of the pinned baseline with cargo x bench, checks their public APIs against one another and against data-encoding, then records timings. On Linux, pass --core p:2 and --core e:4 to bind to cores on the original host, or substitute the CPU IDs for your own machine.
- To compare Base32 encoding with the previous bounded-load encoder, pass --comparison-ref 4f9b1721fab84c4ca0b3990bbb947a3eee131ba3. The matrix covers short inputs, block boundaries, and streaming.
- For the strict Base32Hex follow-up, pass --strict-base32hex. It compares strict uppercase and lowercase decoding against the pinned output-capacity commit at 1 KiB, 16 KiB, 1 MiB, and 64 MiB plus 13 bytes. It also measures immediate readback of the large output. Pass --comparison-ref to select another baseline commit, such as ce57f6367b30c3a1b3466af361a4d3f835d6a221 for 7-optimization.
- Pass --verify-only to skip timing. On an x86 CPU that supports SSSE3, add --static-ssse3 to disable the runtime SIMD feature flags for the compared crates and exercise the compile-time SSSE3 path without AVX2.
- Run cargo x test and cargo x check from the repository root. For the Ubuntu x86-64 AddressSanitizer run, install the nightly rust-src component and run sh experiments/simd-combinations/check_asan.sh. This runs the library and integration tests. The workspace command covers documentation tests separately.

The benchmark rotates each variant through the timing order and discards one warm-up round. A positive percentage means higher throughput. The median is calculated from the same-round baseline time divided by candidate time, minus one. The second baseline measures how much two builds of the same source differ. A slowdown is flagged when it reaches 4%, reaches the size of the baseline-to-baseline difference, and appears in at least three quarters of the rounds. Individual results can change with the benchmark binary and compiler layout.

## Measurements

- [Base32 encoding measurements](data/base32-encode-rounds.tsv.gz). Pair the timings by host, workload, profile, size, offset, seed, and round. The aa variant repeats the baseline. The mixed workload uses 512 messages of 1–40 bytes per seed. Size is the total input length. Time is per message.
- [Strict Base32Hex paired measurements](data/strict-base32hex-rounds.tsv.gz). These are the original separate-binary timings for fixed sizes, mixed lengths, forced SSSE3, and large buffers with and without immediate readback. Pair by suite, workload, host, and round. The aa variant is a second measurement of the output-capacity baseline. The reproduction driver builds the variants into one benchmark binary.
- [7-optimization summary](data/reviewed-summary.tsv) and [paired measurements](data/reviewed-rounds.tsv.gz). Columns identify the run, CPU, profile, operation, buffer size, address offset, and first invalid byte when applicable. A fresh build was used for the second Intel Mac run.
- [Historical screening summary](data/historical-screen.tsv.gz). This includes the 33 single changes and 19 combinations from the first screen. [Candidate index](data/candidates.tsv) maps the names in that summary to the cases shown in the PR.
- [Earlier combination and ablation summaries](data/earlier-combinations.tsv.gz). These include the high-throughput 11-optimization version, the two short Base32 ablations that led to it, and the Base64 short-path and table ablations.

Input size is in original bytes, before encoding or after successful decoding. The rejection cases store the index of a mutated byte in the encoded input. Profile zero is the standard alphabet with default padding. Profile one uses Base32Hex or Base64 URL-safe, and Base64 profile three uses unpadded URL-safe. Profile ten is strict lowercase Base32Hex with padding. The offset field records the tested address offset.
