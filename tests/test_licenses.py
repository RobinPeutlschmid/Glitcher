"""The licence notices that ship with the downloads (tools/third_party_licenses.py)."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import third_party_licenses as tpl  # noqa: E402


def _named_files_exist(dest: Path, text: str) -> bool:
    names = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("licenses/")]
    return bool(names) and all((dest / n).is_file() for n in names)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
def test_rust_notices_cover_the_engines_crates(tmp_path):
    assert tpl.main([str(tmp_path), "--rust"]) == 0
    text = (tmp_path / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
    for crate in ("rayon ", "rayon-core ", "png ", "crossbeam-deque "):
        assert crate in text
    assert "glitch_core " not in text                    # Glitcher itself is not third-party
    assert _named_files_exist(tmp_path, text)
    assert (tmp_path / "licenses" / "rust").is_dir()


def test_python_notices_follow_what_pyinstaller_bundled(tmp_path):
    """A stand-in PyInstaller work folder that bundled NumPy and Pillow (and Glitcher's own
    files): those two get their licence texts, packages it didn't bundle don't appear."""
    import numpy
    import PIL
    build = tmp_path / "build"
    build.mkdir()
    toc = [("numpy", numpy.__file__, "PYMODULE"), ("PIL", PIL.__file__, "PYMODULE"),
           ("glitch", str(ROOT / "glitch.py"), "PYMODULE")]
    (build / "PYZ-00.toc").write_text(repr(("PYZ-00.pyz", toc)), encoding="utf-8")
    dest = tmp_path / "out"
    assert tpl.main([str(dest), "--pyinstaller", str(build), "--no-rust"]) == 0
    text = (dest / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
    assert "numpy " in text and "pillow " in text.lower() and "Python " in text
    assert "pytest" not in text.lower()                   # installed here, not bundled
    assert _named_files_exist(dest, text)
    assert (dest / "LICENSE.txt").is_file() == (ROOT / "LICENSE").is_file()


def test_no_table_of_contents_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        tpl.main([str(tmp_path / "o"), "--pyinstaller", str(tmp_path), "--no-rust"])
