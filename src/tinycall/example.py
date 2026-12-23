"""The example that comes with the package: a smart home and its training sentences."""

from __future__ import annotations

from pathlib import Path

NAMES = ("home.py", "home.data.jsonl")


def copy_example(folder: Path, force: bool = False) -> list[Path]:
    packaged = Path(__file__).parent / "examples"
    source = packaged if packaged.is_dir() else Path(__file__).parents[2] / "examples"
    targets = [folder / name for name in NAMES]
    if not force and (taken := [path.name for path in targets if path.exists()]):
        raise ValueError(f"{' and '.join(taken)} already exist here; add --force to replace them")
    for name, target in zip(NAMES, targets, strict=True):
        target.write_bytes((source / name).read_bytes())
    return targets
