"""Build the SIMD128 module with repository paths remapped for distribution."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    flags = ["-Ctarget-feature=+simd128", f"--remap-path-prefix={ROOT}=."]
    env = {**os.environ, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}
    subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            "web/wasm/Cargo.toml",
            "--locked",
            "--offline",
            "--release",
            "--target",
            "wasm32-unknown-unknown",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    directory = Path(env.get("CARGO_TARGET_DIR", ROOT / "web/wasm/target"))
    print(directory / "wasm32-unknown-unknown/release/swath_lab.wasm")


if __name__ == "__main__":
    main()
