# Copyright 2026 FastLabs Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Replay the Base45 checks and benchmark the production Claim 169 decoder."""

import argparse
from pathlib import Path
import subprocess
import tarfile
import tempfile
import tomllib


REVISION = "5bd8f24d1e131e379bccbae524bd01b75d09e7e2"

BENCHMARK = r"""
use std::env;
use std::hint::black_box;
use std::mem;
use std::time::Duration;
use std::time::Instant;

use claim169_core::pipeline::DetectedCompression;
use claim169_core::Claim169Error;
use claim169_core::Decoder;
use claim169_core::Result;
use claim169_core::VerificationStatus;
use serde_json::Value;

const ALPHABET: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";
type Decode = fn(&mut String) -> Result<Vec<u8>>;
const PATHS: [(&str, Decode); 2] = [("strict owned", owned), ("strict in-place", in_place)];

fn decoded_len(input_len: usize) -> Result<usize> {
    if input_len % 3 == 1 {
        return Err(Claim169Error::Base45Decode("invalid length".into()));
    }
    Ok(input_len / 3 * 2 + input_len % 3 / 2)
}

fn group(input: &[u8], offset: usize) -> Result<([u8; 2], usize)> {
    let digits = &input[offset..usize::min(offset + 3, input.len())];
    let mut value = 0;
    for (index, (&byte, weight)) in digits.iter().zip([1, 45, 2025]).enumerate() {
        let digit = base45::alphabet::decode(byte).ok_or_else(|| {
            Claim169Error::Base45Decode(format!("invalid byte at {}", offset + index))
        })?;
        value += u32::from(digit) * weight;
    }
    let out_of_range = || {
        Claim169Error::Base45Decode(format!(
            "group out of range at {}",
            offset + digits.len() - 1
        ))
    };
    if digits.len() == 2 {
        return Ok(([u8::try_from(value).map_err(|_| out_of_range())?, 0], 1));
    }
    Ok((
        u16::try_from(value)
            .map_err(|_| out_of_range())?
            .to_be_bytes(),
        2,
    ))
}

fn owned(text: &mut String) -> Result<Vec<u8>> {
    let mut output = Vec::with_capacity(decoded_len(text.len())?);
    for offset in (0..text.len()).step_by(3) {
        let (bytes, len) = group(text.as_bytes(), offset)?;
        output.extend_from_slice(&bytes[..len]);
    }
    Ok(output)
}

fn in_place(text: &mut String) -> Result<Vec<u8>> {
    let mut bytes = mem::take(text).into_bytes();
    let len = decoded_len(bytes.len())?;
    let mut written = 0;
    for offset in (0..bytes.len()).step_by(3) {
        let (decoded, count) = group(&bytes, offset)?;
        bytes[written..written + count].copy_from_slice(&decoded[..count]);
        written += count;
    }
    bytes.truncate(len);
    Ok(bytes)
}

fn check_base45() {
    assert_eq!(base45::decode("V5").unwrap(), [0]);
    for (_, decode) in PATHS {
        for (wire, expected) in [
            ("BB8", &b"AB"[..]),
            ("%69 VD92EX0", &b"Hello!!"[..]),
            ("UJCLQE7W581", &b"base-45"[..]),
            ("QED8WEX0", &b"ietf!"[..]),
            ("U5", &[255][..]),
            ("FGW", &[255, 255][..]),
        ] {
            assert_eq!(decode(&mut wire.to_owned()).unwrap(), expected);
        }
        for (wire, expected) in [
            ("0", "invalid length"),
            ("V5", "group out of range at 1"),
            ("000GGW", "group out of range at 5"),
            ("000?00", "invalid byte at 3"),
        ] {
            assert!(matches!(
                Decoder::new(wire).decode_for_survey(decode),
                Err(Claim169Error::Base45Decode(message)) if message == expected
            ));
        }
        for value in 0..45_u32.pow(3) {
            let mut wire = String::from(char::from(ALPHABET[(value % 45) as usize]));
            wire.push(char::from(ALPHABET[(value / 45 % 45) as usize]));
            if value < 45_u32.pow(2) {
                assert_eq!(
                    decode(&mut wire.clone()).ok(),
                    u8::try_from(value).ok().map(|byte| vec![byte])
                );
            }
            wire.push(char::from(ALPHABET[(value / 2025) as usize]));
            assert_eq!(
                decode(&mut wire).ok(),
                u16::try_from(value)
                    .ok()
                    .map(|number| number.to_be_bytes().to_vec())
            );
        }
    }
    println!("ok  RFC 9285 vectors, all pairs and triplets, and Base45 errors through Claim 169");
}

fn compare(name: &str, fixture: &str, rounds: usize, repeat: usize, verify_only: bool) {
    let fixture: Value = serde_json::from_str(fixture).unwrap();
    let text = fixture["qr_data"].as_str().unwrap();
    let public_key = fixture["signing_key"]["public_key_hex"]
        .as_str()
        .map(|key| hex::decode(key).unwrap());
    let decoder = || {
        let decoder = Decoder::new(text)
            .without_timestamp_validation()
            .strict_compression();
        match &public_key {
            Some(public_key) => decoder.verify_with_ed25519(public_key).unwrap(),
            None => decoder.allow_unverified(),
        }
    };

    let compressed = base45::decode(text).unwrap();
    let reference = decoder().decode().unwrap();
    assert!(reference.claim169.id.as_deref() == fixture["expected_claim169"]["id"].as_str());
    assert!(
        reference.claim169.full_name.as_deref()
            == fixture["expected_claim169"]["fullName"].as_str()
    );
    assert_eq!(reference.detected_compression, DetectedCompression::Zlib);
    if public_key.is_some() {
        assert_eq!(reference.verification_status, VerificationStatus::Verified);
    }
    for (label, decode) in PATHS {
        assert!(decode(&mut text.to_owned()).unwrap() == compressed);
        let result = decoder().decode_for_survey(decode).unwrap();
        assert!(result.claim169 == reference.claim169);
        assert!(result.cwt_meta == reference.cwt_meta);
        assert_eq!(result.verification_status, reference.verification_status);
        assert_eq!(result.detected_compression, reference.detected_compression);
        // Warm up the same path before sampling.
        drop(black_box(
            decoder().decode_for_survey(black_box(decode)).unwrap(),
        ));
        println!("ok  {name} / {label}");
    }
    let mut text = text.to_owned();
    let input_address = text.as_ptr();
    let reused = in_place(&mut text).unwrap();
    assert_eq!(reused.as_ptr(), input_address);
    drop(reused);
    if verify_only {
        return;
    }

    let mut samples = [Vec::with_capacity(repeat), Vec::with_capacity(repeat)];
    let mut inputs = Vec::with_capacity(rounds);
    for repetition in 0..repeat {
        for offset in 0..PATHS.len() {
            let index = (repetition + offset) % PATHS.len();
            let decode = black_box(PATHS[index].1);
            inputs.extend((0..rounds).map(|_| decoder()));
            let start = Instant::now();
            for input in inputs.drain(..) {
                drop(black_box(
                    black_box(input).decode_for_survey(decode).unwrap(),
                ));
            }
            samples[index].push(start.elapsed());
        }
    }
    println!(
        "{name}  ({} compressed bytes, {rounds} rounds per sample)",
        compressed.len()
    );
    for ((label, _), times) in PATHS.into_iter().zip(samples) {
        let mut sorted = times.clone();
        sorted.sort_unstable();
        let lower = sorted[(repeat - 1) / 2];
        let median = lower + (sorted[repeat / 2] - lower) / 2;
        println!(
            "  {label:15} {:4} ms  [{}..{} ms]  {:?}",
            median.as_millis(),
            sorted[0].as_millis(),
            sorted[repeat - 1].as_millis(),
            times.iter().map(Duration::as_millis).collect::<Vec<_>>(),
        );
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let verify_only = args.next().unwrap() == "test";
    let rounds = args.next().unwrap().parse().unwrap();
    let repeat = args.next().unwrap().parse().unwrap();
    check_base45();
    for (name, fixture, default_rounds) in [
        (
            "minimal",
            include_str!("../../../test-vectors/valid/minimal.json"),
            40_000,
        ),
        (
            "ed25519-signed",
            include_str!("../../../test-vectors/valid/ed25519-signed.json"),
            8_000,
        ),
        (
            "claim169-example",
            include_str!("../../../test-vectors/valid/claim169-example.json"),
            16_000,
        ),
    ] {
        compare(
            name,
            fixture,
            if rounds == 0 { default_rounds } else { rounds },
            repeat,
            verify_only,
        );
    }
}
"""


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"expected exactly one match for {old!r} in {path}")
    path.write_text(text.replace(old, new, 1))


def prepare(root):
    archive = root / "upstream.tar.gz"
    url = f"https://codeload.github.com/idpass/claim-169/tar.gz/{REVISION}"
    download = ["curl", "--fail", "--silent", "--show-error", "--location"]
    subprocess.run([*download, "--output", str(archive), url], check=True)
    with tarfile.open(archive) as source:
        prefix = source.getmembers()[0].name.split("/")[0]
        source.extractall(root, filter="data")
    checkout = root / prefix
    workspace = checkout / "Cargo.toml"
    members = workspace.read_text().split("members = [", 1)[1].split("]", 1)[0]
    replace_once(workspace, f"members = [{members}]", 'members = ["core/claim169-core"]')
    replace_once(workspace, 'base45 = "3.2"', 'base45 = "=3.2.0"')
    with workspace.open("a") as manifest:
        manifest.write("\n[profile.release]\ncodegen-units = 1\nlto = \"thin\"\n")

    core = checkout / "core/claim169-core"
    with (core / "Cargo.toml").open("a") as manifest:
        manifest.write('\n[[bench]]\nname = "survey_base45"\nharness = false\n')
    decoder = core / "src/decode.rs"
    replace_once(decoder, "    pub fn decode(self) -> Result<DecodeResult> {", """    pub fn decode(self) -> Result<DecodeResult> {
        self.decode_for_survey(|text| pipeline::base45_decode(text))
    }

    #[doc(hidden)]
    pub fn decode_for_survey(
        mut self,
        decode: impl FnOnce(&mut String) -> Result<Vec<u8>>,
    ) -> Result<DecodeResult> {""")
    replace_once(decoder, "pipeline::base45_decode(&self.qr_text)?", "decode(&mut self.qr_text)?")
    benches = core / "benches"
    benches.mkdir(exist_ok=True)
    (benches / "survey_base45.rs").write_text(BENCHMARK.lstrip())
    return checkout


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="check correctness without timing")
    parser.add_argument("--repeat", type=positive, default=5, help="samples per path")
    parser.add_argument(
        "--rounds", type=positive, help="override the rounds per sample for all fixtures"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bases-claim169-") as folder:
        checkout = prepare(Path(folder))
        subprocess.run(["rustc", "--version"], check=True)
        subprocess.run(["cargo", "generate-lockfile"], cwd=checkout, check=True)
        packages = tomllib.loads((checkout / "Cargo.lock").read_text())["package"]
        core = next(package for package in packages if package["name"] == "claim169-core")
        dependencies = {item.split()[0] for item in core["dependencies"]}
        dependencies.update(("claim169-core", "miniz_oxide"))
        versions = [
            f"{package['name']} {package['version']}"
            for package in packages
            if package["name"] in dependencies
        ]
        print(", ".join(versions), flush=True)
        bench = ["cargo", "bench", "--locked", "-p", "claim169-core", "--bench", "survey_base45"]
        mode = "test" if args.test else "measure"
        subprocess.run(
            [*bench, "--", mode, str(args.rounds or 0), str(args.repeat)], cwd=checkout, check=True
        )


if __name__ == "__main__":
    main()
