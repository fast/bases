"""Check and time the current tree against two copies of the pinned baseline."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASELINE = "197c8f89c20e38bcdf42d2041abb93805a0affea"
OUTPUT_CAPACITY_BASELINE = "e61c329caf9de5170f6ddbf384e3a051a7079157"
VERSIONS = ("stock", "twin", "reviewed")
PROFILES = {"b32": ("B32", 11), "b64": ("B64", 6)}
MODES = {"encode": "Encode", "decode": "Decode", "validate": "Validate",
         "in-place": "InPlace", "format": "Format"}


def change_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one instance of {old!r} in {path}")
    path.write_text(source.replace(old, new, 1))


def prepare(work, source_archive, comparison_ref, static_ssse3):
    if source_archive is None:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{comparison_ref}^{{commit}}"],
            cwd=REPO, text=True,
        ).strip()
        archive = subprocess.check_output(["git", "archive", commit], cwd=REPO)
    else:
        archive = source_archive.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(archive)) as base:
        base.extractall(work, filter="data")
    for version in VERSIONS:
        crate = work / f"bases-{version}"
        shutil.copytree(work / "bases", crate)
        if version == "reviewed":
            shutil.rmtree(crate / "src")
            shutil.copytree(REPO / "bases/src", crate / "src")
        change_once(crate / "Cargo.toml", 'name = "bases"', f'name = "bases-{version}"')
    crates = ", ".join(f'"bases-{version}"' for version in VERSIONS)
    change_once(work / "Cargo.toml", 'members = ["bases",', f'members = ["bases", {crates},')
    dispatch = 'default-features = false' if static_ssse3 else 'features = ["std"]'
    dependencies = "\n".join(
        f'bases-{name} = {{ path = "../bases-{name}", {dispatch} }}' for name in VERSIONS
    )
    change_once(work / "benchmarks/Cargo.toml", "[dev-dependencies]", f"[dev-dependencies]\n{dependencies}")
    modules = "\n".join(f"implementation!({name}, bases_{name});" for name in VERSIONS)
    groups = []
    for codec, (symbol, count) in PROFILES.items():
        for mode in MODES.values():
            for profile in range(count):
                peers = ", ".join(f'("{name}", {name}::{symbol}[{profile}])' for name in VERSIONS)
                groups.append(f'    group("{codec}", {profile}, Mode::{mode}, &[{peers}], true);')
    probe = (HERE / "probe.rs.in").read_text()
    probe = probe.replace("@@MODULES@@", modules).replace("@@GROUPS@@", "\n".join(groups))
    (work / "benchmarks/benches/throughput/main.rs").write_text(probe)


def build(work, output, env):
    for tag, args in [("help", ["--help"]), ("bench-help", ["bench", "--help"]),
                      ("build", ["bench", "--no-run", "--json"])]:
        with (output / f"{tag}.log").open("w") as stdout:
            subprocess.run(["cargo", "x", *args], cwd=work, env=env, stdout=stdout, check=True)
    for line in (output / "build.log").read_text().splitlines():
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item["target"]["name"] == "throughput":
            return Path(item["executable"])
    raise RuntimeError("Cargo produced no throughput benchmark")


def case_env(case, chunk):
    def values(key):
        return ",".join(map(str, case[key]))

    env = {"BASES_ONLY": f'{case["group"]}-{case["mode"]}', "BASES_PEERS": "reviewed",
           "BASES_SKIP_CHECK": "1", "BASES_SIZES": values("sizes"),
           "BASES_PROFILES": values("profiles"), "BASES_OFFSETS": values("offsets")}
    for setting in ("reject", "reject_only", "pattern", "consume"):
        if case.get(setting):
            env[f"BASES_{'INPUT_PATTERN' if setting == 'pattern' else setting.upper()}"] = (
                "1" if case[setting] is True else case[setting]
            )
    if chunk is not None:
        env.update(BASES_STREAM="1", BASES_STREAM_CHUNK=str(chunk))
    return env


def run(exe, prefix, env, output, name, verify=False):
    args = ["--verify-only"] if verify else []
    with (output / f"{name}.tsv").open("w") as stdout, (output / f"{name}.log").open("w") as stderr:
        subprocess.run([*prefix, str(exe), *args], env=env, stdout=stdout, stderr=stderr, check=True)


def summarize(output, names):
    fields = ("codec", "profile", "mode", "size", "offset", "stage")
    for tag in names:
        with (output / f"{tag}-summary.tsv").open("w") as file:
            writer = csv.writer(file, delimiter="\t", lineterminator="\n")
            writer.writerow(("scenario", *fields, "stock_pct", "twin_pct", "aa_pct", "pairs", "slower"))
            for path in sorted(output.glob(f"{tag}-case-*.tsv")):
                grouped = {}
                with path.open() as raw:
                    for row in csv.DictReader(raw, delimiter="\t"):
                        shape = tuple(row[key] for key in fields)
                        group = grouped.setdefault(shape, {})
                        group.setdefault(row["repetition"], {})[row["variant"]] = float(row["ns"])
                if not grouped:
                    raise RuntimeError(f"No benchmark rows in {path}")
                for shape, rounds in grouped.items():
                    trials = list(rounds.values())
                    stock = median(100 * (row["stock"] / row["reviewed"] - 1) for row in trials)
                    twin = median(100 * (row["twin"] / row["reviewed"] - 1) for row in trials)
                    noise = median(100 * (row["stock"] / row["twin"] - 1) for row in trials)
                    losses = sum(row["reviewed"] > row["stock"] for row in trials)
                    flagged = stock <= -max(4, abs(noise)) and losses * 4 >= len(trials) * 3
                    writer.writerow((path.stem.removeprefix(f"{tag}-case-"), *shape,
                                    f"{stock:.3f}", f"{twin:.3f}", f"{noise:.3f}", len(trials),
                                    "yes" if flagged else "no"))


def parse_core(value):
    match = re.fullmatch(r"([a-zA-Z0-9_]+):([0-9]+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Expected NAME:CPU, for example p:2")
    name, cpu = match.groups()
    return name, ["taskset", "-c", cpu]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new directory for logs and results")
    parser.add_argument("--core", action="append", type=parse_core, help="Linux core as NAME:CPU")
    parser.add_argument("--static-ssse3", action="store_true", help="force SSSE3 on a CPU that supports it")
    parser.add_argument("--verify-only", action="store_true", help="skip timings")
    parser.add_argument("--repetitions", type=int, default=11)
    parser.add_argument("--strict-base32hex", action="store_true",
                        help="time strict uppercase and lowercase Base32Hex decoding")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--comparison-ref", help="commit to compare against")
    baseline.add_argument("--baseline-archive", type=Path, help="baseline archive for an offline run")
    args = parser.parse_args()
    cores = args.core or [("local", [])]
    if len({name for name, _ in cores}) != len(cores) or args.repetitions < 1:
        parser.error("core names must be unique and repetitions must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True)
    env = {key: val for key, val in os.environ.items() if not key.startswith("BASES_")}
    env.pop("CARGO_TARGET_DIR", None)
    if args.static_ssse3:
        if "CARGO_ENCODED_RUSTFLAGS" in env:
            parser.error("unset CARGO_ENCODED_RUSTFLAGS before forcing SSSE3")
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-feature=+ssse3,-avx2").strip()
    env.update(BASES_REPEAT=str(args.repetitions), BASES_BUDGET="4000000")
    comparison_ref = args.comparison_ref or (OUTPUT_CAPACITY_BASELINE if args.strict_base32hex else BASELINE)
    if args.strict_base32hex:
        decode = {"group": "b32", "mode": "decode", "profiles": [1, 10], "offsets": [0, 7]}
        large_size = (64 << 20) + 13
        cases = [
            dict(decode, name="strict-base32hex", sizes=[1024, 16384, 1048576, large_size]),
            dict(decode, name="strict-base32hex-readback", sizes=[large_size], consume=True),
        ]
    else:
        cases = json.loads((HERE / "matrix.json").read_text())
    with (output / "rustc.txt").open("w") as info:
        subprocess.run(["rustc", "-vV"], check=True, stdout=info)
    with tempfile.TemporaryDirectory(prefix="bases-simd-") as tmp:
        work = Path(tmp)
        prepare(work, args.baseline_archive, comparison_ref, args.static_ssse3)
        env["CARGO_TARGET_DIR"] = str(work / "target")
        executable = build(work, output, env)
        verification = env | {"BASES_CANDIDATE": "reviewed", "BASES_VERIFY_GUARDS": "1",
                              "BASES_VERIFY_LARGE": "1"}
        for label, prefix in cores:
            print(f"{label}: checking public APIs", flush=True)
            run(executable, prefix, verification, output, f"{label}-verify", verify=True)
        if args.verify_only:
            return
        for case in cases:
            print(case["name"], flush=True)
            for label, prefix in cores:
                for chunk in case.get("chunks", [None]):
                    suffix = "" if chunk is None else f"-stream{chunk}"
                    run(executable, prefix, env | case_env(case, chunk), output,
                        f'{label}-case-{case["name"]}{suffix}')
        summarize(output, [label for label, _ in cores])


if __name__ == "__main__":
    main()
