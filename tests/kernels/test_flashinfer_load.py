"""What `kernels.flashinfer.load` lets FlashInfer's import and its code write, against stand-in packages. The image's
checks load the real ones (tests/deploy/test_image_checks.py)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ..support.paths import ROOT

# cutlass-dsl 4.9's rule: its import adds a filter that shows its deprecations, before the filters there are
CUTLASS = """
import warnings


class DSLDeprecationWarning(DeprecationWarning):
    pass


warnings.filterwarnings("default", category=DSLDeprecationWarning)


def old():
    warnings.warn("cutlass.old is deprecated", DSLDeprecationWarning, stacklevel=2)
"""
KERNELS = """
import warnings

import cutlass

cutlass.old()
warnings.warn("a warning of another kind", DeprecationWarning, stacklevel=1)
"""


@pytest.mark.parametrize("cutlass", ["installed", "without the class", "absent"])
def test_loading_flashinfer_hides_what_cutlass_deprecates_in_its_code_alone(tmp_path: Path, cutlass: str) -> None:
    """FlashInfer's uses of what cutlass-dsl deprecates, at its import and later, print nothing. Its other deprecations
    do, and so does such a use in other code. FlashInfer loads without cutlass-dsl, and with one that lacks the class;
    its check of its packages' versions is off."""
    code = "from llm_mini_infer.kernels import flashinfer\nassert flashinfer.load().__version__ == '1'\n"
    use, kernels = "import cutlass\ncutlass.old()\n", KERNELS
    if cutlass == "installed":
        code += "import cutlass, flashinfer.later, flashinfer_other\ncutlass.old()\n"
    else:
        kernels = kernels.replace("import cutlass\n", "").replace("cutlass.old()\n", "")
    if cutlass != "absent":
        (tmp_path / "cutlass.py").write_text(CUTLASS if cutlass == "installed" else "")
    (tmp_path / "flashinfer").mkdir()
    (tmp_path / "flashinfer" / "__init__.py").write_text(
        "import os\n\nfrom . import kernels\n\nassert os.environ['FLASHINFER_DISABLE_VERSION_CHECK'] == '1'\n"
        "__version__ = '1'\n")
    (tmp_path / "flashinfer" / "kernels.py").write_text(kernels)
    (tmp_path / "flashinfer" / "later.py").write_text(use)
    (tmp_path / "flashinfer_other.py").write_text(use)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONWARNINGS", "FLASHINFER_DISABLE_VERSION_CHECK")}
    p = subprocess.run([sys.executable, "-W", "default", "-c", code], capture_output=True, text=True, timeout=120,
                       env=env | {"PYTHONPATH": f"{tmp_path}{os.pathsep}{ROOT}"})
    assert p.returncode == 0, p.stderr
    said = re.findall(r"^(?:.*/)?(kernels\.py|later\.py|flashinfer_other\.py|<string>):\d+: (\w+): ", p.stderr, re.M)
    others = ["flashinfer_other.py", "<string>"] if cutlass == "installed" else []
    assert said == [("kernels.py", "DeprecationWarning"), *((x, "DSLDeprecationWarning") for x in others)], p.stderr


def test_only_load_imports_flashinfer() -> None:
    """A first import anywhere else would print what `load` hides. The GDN prefill's functions import one of its modules
    later: the runner has called `load` by then (the test below)."""
    found = []
    for path in (ROOT / "llm_mini_infer").rglob("*.py"):
        for x in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in x.names] if isinstance(x, ast.Import) else \
                [x.module] if isinstance(x, ast.ImportFrom) and not x.level else []
            found += [(path.name, name) for name in names if re.match(r"flashinfer(\.|$)", name)]
    first, gdn = ("flashinfer.py", "flashinfer"), ("flashinfer.py", "flashinfer.gdn_prefill")
    assert found.count(first) == 1 and set(found) == {first, gdn}, found


@pytest.mark.gpu(reason="needs a CUDA GPU and the kernel library")
def test_a_server_that_uses_only_the_gdn_prefill_loads_flashinfer_so(tmp_path: Path) -> None:
    """Qwen3.8 with batch invariance, no drafts and no images: a fresh process's first steps show none of FlashInfer's
    deprecations, though nothing before them needs FlashInfer."""
    code = ("from pathlib import Path\nfrom tests.support.mtp_common import seq\n"
            "from tests.support.qwen_gpu import gpu_run\n"
            "from tests.support.tiny_qwen import QWEN38_ATTN, make_tiny_model\n"
            f"model = make_tiny_model(Path({str(tmp_path)!r}), seed=4, gpu=True, bf16=True, attn=QWEN38_ATTN)\n"
            "run = gpu_run(model, 0, graphs=False, page_size=16, batch_invariant=True, attn_split_keys=64)\n"
            "assert type(run.r.attn).__name__ == 'FullAttention' and run.r.gdn_kind == 'flashinfer'\n"
            "run.add(1, seq(40), 4)\nassert len(run.run().out[1]) == 4\n")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTHONWARNINGS")}
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0 and "DSLDeprecationWarning" not in p.stderr, p.stderr[-3000:]
