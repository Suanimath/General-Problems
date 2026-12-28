"""Verify byte-for-byte regeneration from search state and the pinned judge result."""
from pathlib import Path
import json
import hashlib
from tempfile import TemporaryDirectory

from verify import write_lens, evaluate_design


def check(name):
    with TemporaryDirectory(dir="runs") as directory:
        target = Path(directory) / f"{name}.optiland.json"
        rms = write_lens(name, target)
        source = Path("models") / target.name
        assert target.read_bytes() == source.read_bytes()
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        report = evaluate_design(json.loads(target.read_text()), challenge="doublet")
        assert report["official"] and report["eligible"] and not report["violations"]
        assert abs(report["score"] - (rms / 20)**2) < 2.e-11
        print(name, "identical", digest, "official score", report["score"])


if __name__ == "__main__":
    check("plane")
