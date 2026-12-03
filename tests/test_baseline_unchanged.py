"""The baseline model files are byte-identical to the upstream commit (PROTOCOL.md §9: the model is never edited).

    python tests/test_baseline_unchanged.py      (or with pytest)

Upstream: https://github.com/pdecampossouza/UnimNeuron-EvolvingNF, commit 46332f735edb0c327c000b9f531baef623a52271.
The hashes below are SHA-256 of each upstream file with line endings normalised to LF, so the test also works on a
code archive without git history and on a Windows checkout that converts line endings.
exp_sota_comparison.py is not listed: it has one documented change (guarded optional import, tag baseline-v0),
shown in docs/baseline_vs_upstream.diff and checked by test_sota_script_differs_only_by_guarded_import.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "46332f735edb0c327c000b9f531baef623a52271"
UPSTREAM_SHA256 = {
    "ENF_UnimNeuron_Safe.py": "6fefb59646d5c1da1811ce630cfb5feb777d26727b92926f2ecb48361e68284e",
    "ENF_UnimNeuron_PA.py": "72dd47df9a8e8358ed39eb019ae09c0ee7a92fe86a1f26c57e79e0670848b90a",
    "exp_ablation.py": "87ea210b85e1300a0493b78a01c6dd487e50473b4f9fa73cbbdf8c5a6e93259f",
    "models.py": "57478735368121d04a1266be6b0ae92dbf341887190298862a050e9dde73fa6d",
    "operators.py": "5516e1f1c40fdab4a931c14ed49ef18c51fd1dcbf218610c5db002bcd4c21c42",
    "evolving_nf_advanced.py": "86ea1656e656c14f4de1a2e2993deb77d893e84d2c4a791f79b13e036c46cdf6",
}


def _sha256_lf(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_model_files_identical_to_upstream():
    changed = [f for f, h in UPSTREAM_SHA256.items() if _sha256_lf(ROOT / f) != h]
    assert not changed, f"differ from upstream {UPSTREAM_COMMIT[:7]}: {changed}"


def test_sota_script_differs_only_by_guarded_import():
    diff = (ROOT / "docs/baseline_vs_upstream.diff").read_text(encoding="utf-8")
    removed = [l for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    added = [l[1:].strip() for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    assert [l[1:].strip() for l in removed if l[1:].strip()] == [
        "from enfs_uni0_evolving import ENFSUni0Evolving  # optional, if you re-enable"]
    assert [l for l in added if l] == ["try:", "from enfs_uni0_evolving import ENFSUni0Evolving",
                                       "except ImportError:", "ENFSUni0Evolving = None"]
    src = (ROOT / "exp_sota_comparison.py").read_text(encoding="utf-8")
    assert "except ImportError:\n    ENFSUni0Evolving = None" in src.replace("\r\n", "\n")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
