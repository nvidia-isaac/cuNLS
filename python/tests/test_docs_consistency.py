# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The docs agree with the code: the files they cite exist, the pycunls names they use exist,
and every public pycunls name is documented somewhere. Needs the source tree (the CI test step
mounts it); skipped for an installed wheel alone."""

import ast
import importlib.util
import pathlib
import re
import textwrap

import pytest

import pycunls

REPO = pathlib.Path(__file__).resolve().parents[2]
if not (REPO / "docs" / "sphinx").is_dir():
    pytest.skip("source tree not available", allow_module_level=True)


def _doc_files():
    files = [REPO / "README.md", REPO / "INSTALL.md", REPO / "AGENTS.md",
             REPO / "CONTRIBUTING.md", REPO / "examples" / "README.md"]
    files += sorted(REPO.glob("cunls/**/AGENTS.md"))
    files += sorted(REPO.glob("python/**/*.md"))
    files += sorted(REPO.glob("docs/sphinx/**/*.rst"))
    # Skip build outputs inside the checkout (not parent directories of the checkout).
    return [f for f in files if f.exists()
            and not {"_build", "build"} & set(f.relative_to(REPO).parts)]


# A file path in backticks: at least one slash and a file extension (prose such as `factor/state`
# and Sphinx :doc: targets have none); ./paths are generated outputs.
_PATH = re.compile(r"`{1,2}([\w\-][\w.\-]*(?:/[\w.\-]+)+\.[A-Za-z]{1,4})`{1,2}")


def test_cited_files_exist():
    missing = []
    for f in _doc_files():
        for path in _PATH.findall(f.read_text()):
            roots = (REPO, f.parent, REPO / "cunls", REPO / "python",
                     REPO / "python" / "examples")
            if not any((root / path).exists() for root in roots):
                missing.append(f"{f.relative_to(REPO)}: {path}")
    assert not missing, "cited files that do not exist:\n" + "\n".join(missing)


def test_named_pycunls_api_exists():
    missing = set()
    for f in _doc_files():
        for name in re.findall(r"\bpycunls\.([A-Za-z_]\w*)", f.read_text()):
            if name == "X" or hasattr(pycunls, name):  # X: the placeholder in help(pycunls.X)
                continue
            if name == "torch" and importlib.util.find_spec("torch") is None:
                continue                 # the PyTorch layer, an optional extra: see below
            try:
                importlib.import_module(f"pycunls.{name}")
            except ImportError:
                missing.add(f"{f.relative_to(REPO)}: pycunls.{name}")
    assert not missing, "docs name API that does not exist:\n" + "\n".join(sorted(missing))


def test_named_pycunls_torch_api_exists():
    """``pycunls.torch.X`` names in the docs exist (needs the optional PyTorch extra)."""
    pytest.importorskip("torch")
    pt = importlib.import_module("pycunls.torch")
    missing = sorted({f"{f.relative_to(REPO)}: pycunls.torch.{name}" for f in _doc_files()
                      for name in re.findall(r"\bpycunls\.torch\.([A-Za-z_]\w*)", f.read_text())
                      if not hasattr(pt, name)})
    assert not missing, "docs name pycunls.torch API that does not exist:\n" + "\n".join(missing)


def test_every_public_name_is_documented():
    text = " ".join(f.read_text() for f in _doc_files()
                    if f.suffix == ".rst" or f.name == "AGENT_GUIDE.md")
    missing = []
    for name in pycunls.__all__:
        if re.search(rf"\b{name}\b", text):
            continue
        # Families are documented once, e.g. BoundFactorBatchN or BoundFactorBatch{1,2,...}.
        stem = re.sub(r"\d+$", "", name)
        if stem != name and re.search(rf"\b{stem}(N|\{{|\d)", text):
            continue
        missing.append(name)
    assert not missing, f"public names no docs page mentions: {missing}"


def test_pypi_readme_is_self_contained():
    """The PyPI page (scripts/pypi_readme.py) has no math or GitHub-only parts, links only by
    absolute URL, and shows only repository images below PyPI's 10 MB image limit."""
    spec = importlib.util.spec_from_file_location("pypi_readme", REPO / "scripts" / "pypi_readme.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = module.pypi_readme((REPO / "README.md").read_text(), "main")
    assert "$$" not in text and "-only" not in text
    relative = re.findall(r'(?:src|srcset|href)="(?!https://|#)[^"]*"|\]\((?![a-z]+:|#)[^)]*\)', text)
    assert not relative, f"relative links on the PyPI page: {relative}"
    prefix = "https://raw.githubusercontent.com/nvidia-isaac/cuNLS/main/"
    for image in re.findall(re.escape(prefix) + r'([^"]+)"', text):
        assert (REPO / image).is_file(), f"PyPI page image {image} is not in the repository"
        assert (REPO / image).stat().st_size < 10_000_000, f"{image} is over PyPI's 10 MB image limit"


def included_text(path: pathlib.Path, options: dict) -> str:
    """The text Sphinx's literalinclude gives for ``path`` with ``options`` (``pyobject``,
    ``start-at`` / ``start-after``, ``end-before`` / ``end-at``, ``dedent``)."""
    lines = path.read_text().splitlines()
    if "pyobject" in options:
        names = options["pyobject"].split(".")
        body = ast.parse(path.read_text()).body
        node = None
        for name in names:
            node = next(n for n in body if getattr(n, "name", None) == name)
            body = getattr(node, "body", [])
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        lines = lines[start - 1:node.end_lineno]
    first = 0
    if "start-at" in options:
        first = next(i for i, line in enumerate(lines) if options["start-at"] in line)
    elif "start-after" in options:
        first = next(i for i, line in enumerate(lines) if options["start-after"] in line) + 1
    last = len(lines)
    if "end-before" in options:
        last = next(i for i in range(first, len(lines)) if options["end-before"] in lines[i])
    elif "end-at" in options:
        last = next(i for i in range(first, len(lines)) if options["end-at"] in lines[i]) + 1
    lines = lines[first:last]
    if "dedent" in options:
        n = int(options["dedent"])
        lines = [line[n:] if line[:n].strip() == "" else line for line in lines]
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + "\n"


_SOURCE = re.compile(r"^(?P<indent>[ \t]*)\.\. source: (?P<spec>.+)$")


def test_inline_code_matches_its_source():
    """Code blocks copied from examples (GitHub renders no literalinclude) stay equal to them:
    each follows a comment ``.. source: <path> | :pyobject: X | :dedent: 4`` (literalinclude's
    options)."""
    stale = []
    for f in REPO.glob("docs/sphinx/**/*.rst"):
        lines = f.read_text().splitlines()
        for i, line in enumerate(lines):
            m = _SOURCE.match(line)
            if not m:
                continue
            path, *opts = [part.strip() for part in m["spec"].split(" | ")]
            options = dict(re.match(r":([a-z-]+):\s*(.*)", o).groups() for o in opts)
            expected = included_text(f.parent / path, options)
            j = next(k for k in range(i + 1, len(lines)) if ".. code-block::" in lines[k]) + 1
            block, indent = [], len(m["indent"]) + 3
            for line in lines[j:]:
                if line.strip() and len(line) - len(line.lstrip()) < indent:
                    break
                block.append(line[indent:] if line.strip() else "")
            got = "\n".join(block).strip("\n") + "\n"
            if got != textwrap.dedent(expected).strip("\n") + "\n" and got != expected.strip("\n") + "\n":
                stale.append(f"{f.relative_to(REPO)}:{i + 1}: {m['spec']}")
    assert not stale, ("code blocks that differ from their source (copy the source again):\n"
                       + "\n".join(stale))


def test_no_literalinclude():
    """GitHub's RST renderer has no file includes: inline the code with a ``.. source:``
    comment instead (see test_inline_code_matches_its_source)."""
    found = [f"{f.relative_to(REPO)}" for f in REPO.glob("docs/sphinx/**/*.rst")
             if "literalinclude::" in f.read_text()]
    assert not found, f"literalinclude renders empty on GitHub: {found}"
