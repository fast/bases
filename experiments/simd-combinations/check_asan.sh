#!/bin/sh
# Run the Ubuntu x86-64 ASan configuration with a nightly rust-src component.
set -eu

cd "$(dirname "$0")/../.."
test "$(uname -s)" = Linux
test "$(uname -m)" = x86_64
export RUSTFLAGS=-Zsanitizer=address
exec cargo +nightly test -Zbuild-std --package bases --package tests-integration \
    --lib --tests --locked --all-features --target x86_64-unknown-linux-gnu
