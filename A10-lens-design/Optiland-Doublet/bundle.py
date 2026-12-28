"""Build a local reproducibility archive without native libraries or other projects."""
from pathlib import Path
import hashlib
import sys
import zipfile
from validate_archive import validate


def build(destination):
    validate()
    files = []
    for glob in ("*.py", "*.md", "*.cpp", "*.json", "models/*.json", "models/*.npz",
                 "runs/*.csv", "runs/*.json", "runs/*.log", "runs/*.png", "runs/*.svg"):
        files.extend(Path('.').glob(glob))
    skipped = {"local.py", "runs/aseed.log", "runs/plane.log", "runs/packed.csv", "runs/zipcheck.log"}
    picked = [p for p in sorted(set(files)) if p.as_posix() not in skipped and p.stat().st_size]
    manifest = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for path in picked:
            data = path.read_bytes()
            tag = path.as_posix()
            manifest.append(hashlib.sha256(data).hexdigest() + "  " + tag + "\n")
            z.writestr("Optiland-Doublet/" + tag, data)
        z.writestr("Optiland-Doublet/SHA256SUMS", ''.join(manifest).encode())
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for entry in z.read("Optiland-Doublet/SHA256SUMS").decode().splitlines():
            expected, tag = entry.split("  ", 1)
            assert hashlib.sha256(z.read("Optiland-Doublet/" + tag)).hexdigest() == expected
        payload = z.read("Optiland-Doublet/models/plane.optiland.json")
        assert hashlib.sha256(payload).hexdigest() == "f49349690692cc47e73f3220aaa6d77e3abe5db9128e9a442003083f0fca45d9"
    print("files", len(manifest), "archive", destination, "bytes", destination.stat().st_size)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "Optiland-Doublet.zip")
    assert target.suffix == ".zip" and target.parent == Path(".")
    build(target)
