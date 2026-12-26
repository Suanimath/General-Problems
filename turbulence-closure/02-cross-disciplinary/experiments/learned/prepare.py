"""Stage verified data and a JAX-compatible Google JAX-CFD 0.1.0 in --directory."""
import argparse
import io
from pathlib import Path
import tarfile
import urllib.request
import zipfile

import checkpoint

WHEEL = "jax_cfd-0.1.0-py3-none-any.whl"
WHEEL_URL = ("https://files.pythonhosted.org/packages/c2/b0/"
             "2b4f024ed3c6fb65d1d1a6092da91aa9bb229fa713c9658b3b2c3baf69b2/" + WHEEL)
WHEEL_SHA = "7c0e9448eb4b476483bbb96115b24409cdc2833b1684ba1c199f88d95a8433f8"
MODERN_COMMIT = "abc66018ad8181834e42f7ec49f5bd575b2fcef7"
MODERN_URL = "https://codeload.github.com/google/jax-cfd/tar.gz/" + MODERN_COMMIT
MODERN_SHA = "126aea915075acc7b61dbb96bd30d4767279621e32c3bd20cf61c6aa29bf53a4"

# Public APIs removed since the original notebook. Haiku's removed named_call
# only labels a profiler trace. Keep the module and its original parameter name.
EDITS = (
    ("from jax.lib import xla_bridge", "import jax as xla_bridge"),
    ("from jax.experimental import optimizers", "from jax.example_libraries import optimizers"),
    ("jnp.DeviceArray", "jnp.ndarray"),
    ("jax.ShapedArray", "jax.core.ShapedArray"),
    ("jax.tree_multimap(", "jax.tree.map("),
    ("jax.tree_map(", "jax.tree.map("),
    ("jax.tree_flatten(", "jax.tree.flatten("),
    ("jax.tree_unflatten(", "jax.tree.unflatten("),
    ("jax.tree_leaves(", "jax.tree.leaves("),
    ("hk.experimental.named_call(module, name=name)", "module"),
)


def get(directory, name, url, sha, limit):
    path = directory / name
    if path.exists():
        with path.open("rb") as f:
            raw = f.read(limit + 1)
    else:
        with urllib.request.urlopen(url, timeout=30) as f:
            raw = f.read(limit + 1)
    if len(raw) > limit or checkpoint.digest(raw) != sha:
        raise ValueError("wrong SHA-256 for " + name)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    return raw


def port(wheel, target):
    if checkpoint.digest(wheel) != WHEEL_SHA:
        raise ValueError("unrecognized wheel")
    with zipfile.ZipFile(io.BytesIO(wheel)) as source:
        for name in source.namelist():
            if not (name.startswith("jax_cfd/") and name.endswith(".py")):
                continue
            if name.endswith(("_test.py", "/test_util.py")):
                continue
            code = source.read(name).decode()
            for old, new in EDITS:
                code = code.replace(old, new)
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--modern", action="store_true",
                        help="also stage unmodified newer source for a cross-check")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    raw = get(directory, checkpoint.NAME, checkpoint.URL, checkpoint.SHA, checkpoint.SIZE)
    pairs = checkpoint.tensors(raw)
    print("verified", len(pairs) * 2, "finite tensors, dt =", checkpoint.DT)
    wheel = get(directory, WHEEL, WHEEL_URL, WHEEL_SHA, 200_000)
    port(wheel, directory / "ported")
    print("JAX-CFD path", directory / "ported")
    if args.modern:
        archive = get(directory, "jax-cfd-" + MODERN_COMMIT + ".tar.gz",
                      MODERN_URL, MODERN_SHA, 8_000_000)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            prefix = "jax-cfd-" + MODERN_COMMIT + "/"
            for member in tar:
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                name = member.name[len(prefix):]
                if not name.startswith("jax_cfd/") or ".." in name.split("/"):
                    continue
                if name.endswith(".py"):
                    path = directory / "upstream" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(tar.extractfile(member).read())
        print("Secondary JAX-CFD path", directory / "upstream")


if __name__ == "__main__":
    main()
