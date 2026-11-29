#!/usr/bin/env python3
"""Third-party licence notices for Glitcher's downloads.

Glitcher itself is MIT-licensed (LICENSE). Its downloads also contain other people's code -
the packaged app bundles Python, NumPy, Pillow, OpenEXR, MediaPipe, Numba and more; the engine
library (in the app and in the Fusion download) is built from Rust crates. Their licences (MIT,
BSD, Apache-2.0, ...) allow that on one condition: their copyright and licence texts travel
with the copies. This script collects those texts from what was actually bundled, so the list
can't drift from the build:

    python tools/third_party_licenses.py --rust DEST                 # the engine's crates
    python tools/third_party_licenses.py --pyinstaller build/Glitcher DEST   # + everything the app bundled

DEST gets THIRD_PARTY_LICENSES.txt (what is in the download, under which licence) and a
licenses/ folder with each component's own licence files. build_portable.py and the CI's
Fusion packaging call it.

Python side: PyInstaller's table of contents (PYZ-00.toc, COLLECT-00.toc / PKG-00.toc in its
work folder) lists every file it bundled with the file's source path; each path is matched to
the installed package that owns it. Files no package owns are Python's standard library,
Tcl/Tk, PyInstaller's bootloader, Glitcher's own files, or (Linux, macOS) shared libraries
copied from the build machine; the first three are noted with their licences, the last are
listed by name.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# packages whose metadata names no licence, or a vaguer one than their licence file
KNOWN = {"openexr": "BSD-3-Clause", "pyinstaller": "GPL-2.0-or-later WITH Bootloader-exception"}
LIB = re.compile(r"\.(so(\.\d+)*|dylib|dll|pyd)$", re.I)
LICENSE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT|UNLICENSE)([._-].*)?$", re.I)


def _copy_licence_files(files, dest: Path) -> list[str]:
    """Copy licence files into dest. `files` holds paths, or (path, name under dest) pairs to keep
    a package's own folder layout (NumPy ships one licence per vendored library)."""
    out = []
    for f in files:
        f, name = (Path(f[0]), f[1]) if isinstance(f, tuple) else (Path(f), Path(f).name)
        if not f.is_file():
            continue
        if (dest / name).exists():
            name = f"{f.parent.name}-{name}"
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest / name)
        out.append(str(Path(name).as_posix()))
    return out


# --------------------------------------------------------------------------------------- Rust
def rust_components(engine_dir: Path, dest: Path) -> list[dict]:
    """The crates linked into the engine library (normal dependencies, all levels deep)."""
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1"], cwd=engine_dir))
    pk = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"] or next(i for i, p in pk.items() if p["name"] == "glitch_core")
    seen, todo = set(), [root]
    while todo:
        for d in nodes[todo.pop()]["deps"]:
            normal = any(k["kind"] is None for k in d["dep_kinds"])     # not dev / build deps
            if normal and d["pkg"] not in seen:
                seen.add(d["pkg"])
                todo.append(d["pkg"])
    rows = []
    for i in sorted(seen, key=lambda i: (pk[i]["name"], pk[i]["version"])):
        p = pk[i]
        crate_dir = Path(p["manifest_path"]).parent
        tag = f"{p['name']}-{p['version']}"
        files = [f for f in crate_dir.iterdir() if LICENSE_FILE.match(f.name)]
        if p.get("license_file"):
            files.append(crate_dir / p["license_file"])
        copied = _copy_licence_files(sorted(set(files)), dest / "licenses" / "rust" / tag)
        rows.append({"name": p["name"], "version": p["version"], "licence": p.get("license") or "see files",
                     "where": "engine library (glitch_core)", "files": [f"licenses/rust/{tag}/{c}" for c in copied],
                     "url": p.get("repository") or ""})
    return rows


# ------------------------------------------------------------------------------------- Python
def _toc_paths(build_dir: Path) -> set[Path]:
    """Source paths of every file PyInstaller bundled."""
    paths = set()

    def walk(x):
        if isinstance(x, tuple) and len(x) == 3 and all(isinstance(v, str) for v in x):
            if x[1]:
                paths.add(Path(x[1]))
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    for name in ("PYZ-00.toc", "COLLECT-00.toc", "PKG-00.toc"):
        f = build_dir / name
        if f.is_file():
            walk(ast.literal_eval(f.read_text(encoding="utf-8")))
    return paths


def _real(p: Path) -> Path:
    try:
        return p.resolve()
    except OSError:
        return p


def python_components(build_dir: Path, dest: Path) -> tuple[list[dict], list[str]]:
    """(the installed packages the app bundled, bundled files no package owns)."""
    import importlib.metadata as md
    bundled = {_real(p) for p in _toc_paths(build_dir)}
    if not bundled:
        raise SystemExit(f"no PyInstaller table of contents in {build_dir}")
    owner, dists = {}, {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if not name or name in dists:
            continue
        dists[name] = d
        for f in d.files or ():
            owner.setdefault(_real(Path(d.locate_file(f))), name)
    used = sorted({owner[p] for p in bundled if p in owner}, key=str.lower)
    rows = []
    for name in used:
        d = dists[name]
        m = d.metadata
        lic = (m.get("License-Expression") or "").strip()
        if not lic:
            classifiers = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or () if c.startswith("License ::")]
            short = (m.get("License") or "").strip()
            lic = ", ".join(classifiers) or (short if short and len(short) < 80 and "\n" not in short else "see files")
        files = []
        for f in d.files or ():
            parts = Path(f).parts
            if len(parts) > 2 and parts[0].endswith(".dist-info") and parts[1] == "licenses":
                files.append((Path(d.locate_file(f)), str(Path(*parts[2:]))))   # PEP 639 layout
            elif LICENSE_FILE.match(Path(f).name) and (len(parts) <= 2 or parts[0].endswith(".dist-info")):
                files.append(Path(d.locate_file(f)))
        lic = KNOWN.get(name.lower(), lic)
        tag = f"{name}-{d.version}"
        copied = _copy_licence_files(files, dest / "licenses" / "python" / tag)
        urls = m.get_all("Project-URL") or []
        url = m.get("Home-page") or (urls[0].split(",", 1)[-1].strip() if urls else "")
        rows.append({"name": name, "version": d.version, "licence": lic, "where": "packaged app",
                     "files": [f"licenses/python/{tag}/{c}" for c in copied], "url": url})

    # what no package owns
    stdlib = _real(Path(sysconfig.get_paths()["stdlib"]))
    base = _real(Path(sys.base_prefix))
    others = []
    for p in sorted(bundled - set(owner)):
        if p.is_relative_to(ROOT) or p.is_relative_to(stdlib) or "pyinstaller" in str(p).lower():
            continue                                  # Glitcher's files, the stdlib, the bootloader
        if not LIB.search(p.name) or re.match(r"(lib)?(tcl|tk)\d", p.name, re.I) or \
                re.match(r"(lib)?python\d", p.name, re.I) or p.is_relative_to(base / "DLLs"):
            continue                                  # data files; Tcl/Tk and Python, listed above
        others.append(p.name)
    rows += _python_itself(dest)
    return rows, sorted(set(others))


def _python_itself(dest: Path) -> list[dict]:
    """Python's own licence (its runtime and standard library are in the app) and Tcl/Tk's."""
    rows = []
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    cands = [Path(sys.base_prefix) / "LICENSE.txt", stdlib / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE"]
    f = next((c for c in cands if c.is_file()), None)
    copied = _copy_licence_files([f] if f else [], dest / "licenses" / "python" / "Python")
    rows.append({"name": "Python", "version": sys.version.split()[0], "licence": "PSF-2.0",
                 "where": "packaged app (runtime and standard library)",
                 "files": [f"licenses/python/Python/{c}" for c in copied], "url": "https://www.python.org"})
    try:
        import tkinter
        t = tkinter.Tcl()
        libs = [Path(t.eval("info library"))]
        try:
            t.eval("package require Tk")
            libs.append(Path(t.eval("set tk_library")))
        except tkinter.TclError:
            pass
        terms = [p / "license.terms" for p in libs] + [p.parent / "license.terms" for p in libs]
        copied = _copy_licence_files([p for p in terms if p.is_file()][:2], dest / "licenses" / "python" / "Tcl-Tk")
        rows.append({"name": "Tcl/Tk", "version": str(tkinter.TclVersion), "licence": "TCL (BSD-style)",
                     "where": "packaged app (the editor's window toolkit)",
                     "files": [f"licenses/python/Tcl-Tk/{c}" for c in copied],
                     "url": "https://www.tcl.tk/software/tcltk/license.html"})
    except Exception:                                 # no Tk here: nothing of it was bundled
        pass
    return rows


# -------------------------------------------------------------------------------------- write
def write(dest: Path, rows: list[dict], unowned: list[str], what: str) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    import textwrap
    lic = ROOT / "LICENSE"
    if lic.is_file():
        shutil.copyfile(lic, dest / "LICENSE.txt")
    w = max([len(r["name"]) + len(r["version"]) + 1 for r in rows] + [20])
    intro = ("Glitcher is open source under the MIT licence"
             + (" (LICENSE.txt next to this file)" if lic.is_file() else "")
             + "; source code: https://github.com/RobinPeutlschmid/Glitcher. "
             f"{what[0].upper() + what[1:]} also contains the following third-party software, each "
             "used under its own licence; their full texts are in the licenses/ folder next to this file.")
    lines = ["Glitcher - third-party licences", "=" * 31, "", *textwrap.wrap(intro, 92), ""]
    for r in rows:
        lines.append(f"{(r['name'] + ' ' + r['version']).ljust(w)}  {r['licence']}")
        lines.append(f"{'':{w}}  in: {r['where']}" + (f"; {r['url']}" if r["url"] else ""))
        for f in r["files"] or ["(no licence file here: the text is at the address above)"]:
            lines.append(f"{'':{w}}  {f}")
    if what == "this app":
        lines += ["",
                  "The app's launcher is PyInstaller's bootloader: GPL-2.0-or-later with the bootloader",
                  "exception, which allows it in programs under any licence and asks for no notice",
                  "(https://pyinstaller.org/en/stable/license.html)."]
    mp = next((r for r in rows if r["name"].lower() == "mediapipe"), None)
    if mp:
        lines += ["The pose model (pose_landmarker_*.task), when bundled, is Google's MediaPipe Pose",
                  "Landmarker, Apache-2.0 per its model card",
                  "(https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full); the",
                  f"Apache-2.0 text is in licenses/python/{mp['name']}-{mp['version']}/."]
    if unowned:
        lines += ["",
                  "Shared libraries PyInstaller copied in from the system that built this download, not",
                  "from a Python package (their licences are those of that system's packages - on",
                  "Windows the Microsoft C runtime, elsewhere typically LGPL, MIT, BSD or zlib-style):",
                  ""]
        lines += [f"  {n}" for n in unowned]
    out = dest / "THIRD_PARTY_LICENSES.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dest", type=Path, help="folder to write THIRD_PARTY_LICENSES.txt and licenses/ into")
    ap.add_argument("--rust", action="store_true", help="the engine library's crates")
    ap.add_argument("--pyinstaller", type=Path, metavar="BUILD_DIR",
                    help="PyInstaller's work folder for the app (build/Glitcher): what the app bundled")
    ap.add_argument("--engine", type=Path, default=ROOT / "engine", help="the engine's folder (Cargo.toml)")
    ap.add_argument("--no-rust", action="store_true", help="with --pyinstaller: the app has no engine library")
    a = ap.parse_args(argv)
    if not a.rust and not a.pyinstaller:
        ap.error("give --rust and/or --pyinstaller BUILD_DIR")
    if (a.dest / "licenses").exists():
        shutil.rmtree(a.dest / "licenses")
    rows, unowned = [], []
    if a.pyinstaller:
        rows, unowned = python_components(a.pyinstaller, a.dest)
    if (a.rust or a.pyinstaller) and not a.no_rust:
        rows = rust_components(a.engine, a.dest) + rows
    what = "this app" if a.pyinstaller else "the Glitcher engine library (glitch_core)"
    out = write(a.dest, rows, unowned, what)
    print(f"licence notices: {out} ({len(rows)} components)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
