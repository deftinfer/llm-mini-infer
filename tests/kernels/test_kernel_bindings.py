"""The ctypes tables (`kernels.build`'s `SIGNATURES` and `CUTLASS_SIGNATURES`) against the launchers' C prototypes,
with no nvcc: each library's launchers (`LMK_API` definitions in csrc/*.cu, cutlass/*.cu) and its table have the same
names, and each launcher the same argument types, in order, and return type. A table that drifts from its prototype
passes wrong arguments through ctypes with no error: wrong outputs, or a crash far from the cause."""

from __future__ import annotations

import ctypes
import re
from pathlib import Path
from typing import Any

import pytest

from llm_mini_infer.kernels.build import CSRC, CUTLASS, CUTLASS_SIGNATURES, CUTLASS_SRC, KERNELS, SIGNATURES

# A launcher's C types as ctypes passes them (the stream is a pointer); any other type fails the parse
CTYPES = {"const void*": ctypes.c_void_p, "void*": ctypes.c_void_p, "cudaStream_t": ctypes.c_void_p,
          "int": ctypes.c_int, "int64_t": ctypes.c_int64, "float": ctypes.c_float}

Table = dict[str, tuple[list, Any]]  # launcher: (argtypes, restype)


def prototypes(src: Path) -> dict[str, tuple[list[str], str, str]]:
    """name: (argument types, return type, file:line) of every launcher in `src`: a line of a .cu file that starts with
    `LMK_API`, its parameters up to the matching parenthesis (a prototype may span lines), comments blanked first.
    Raises on a type outside `CTYPES`, a name defined twice, or any other `LMK_API` outside a comment but the macro's
    #define (a launcher indented, or in a header, would be missed)."""
    found: dict[str, tuple[list[str], str, str]] = {}
    for path in sorted(src.iterdir()):
        if path.suffix not in (".cu", ".cuh", ".h"):
            continue
        text = re.sub(r"//[^\n]*|/\*.*?\*/", lambda c: re.sub(r"[^\n]", " ", c.group()),
                      path.read_text(encoding="utf-8"), flags=re.S)  # the same lines and columns
        for m in re.finditer(r"^.*\bLMK_API\b.*$", text, flags=re.M):
            line = m.group()
            where = f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}"
            if re.match(r"\s*#\s*define\s+LMK_API\b", line):
                continue
            head = re.match(r"LMK_API\s+(\w+)\s+(\w+)\s*\(", text[m.start():])
            if path.suffix != ".cu" or head is None:
                raise ValueError(f"{where}: an LMK_API that is not a launcher's definition: {line.strip()}")
            ret, name = head.groups()
            start = i = m.start() + head.end()
            depth = 1
            while depth:
                if i == len(text):
                    raise ValueError(f"{where}: {name}'s parameter list does not close")
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                i += 1
            params = " ".join(text[start:i - 1].split())
            types = []
            for p in [] if params in ("", "void") else params.split(","):
                typed = re.fullmatch(r"(.+?[\s*])(\w+)", p.strip())
                ctype = re.sub(r"\s*\*", "*", typed.group(1).strip()) if typed else p.strip()
                if ctype not in CTYPES:
                    raise ValueError(f"{where}: {name}'s parameter {p.strip()!r} has no ctypes type here")
                types.append(ctype)
            if ret not in CTYPES:
                raise ValueError(f"{where}: {name} returns {ret}, which has no ctypes type here")
            if name in found:
                raise ValueError(f"{where}: {name} is also defined at {found[name][2]}")
            found[name] = (types, ret, where)
    return found


def mismatches(protos: dict[str, tuple[list[str], str, str]], table: Table) -> list[str]:
    """Every difference between one library's launchers (`prototypes`) and its ctypes table, a line each; none when
    they agree."""
    out = [f"{n}: in the table, defined nowhere" for n in sorted(table.keys() - protos.keys())]
    out += [f"{n} ({protos[n][2]}): not in the table" for n in sorted(protos.keys() - table.keys())]
    for name in sorted(protos.keys() & table.keys()):
        (types, ret, where), (args, restype) = protos[name], table[name]
        if len(args) != len(types):
            out.append(f"{name} ({where}): {len(types)} arguments, {len(args)} in the table")
        else:
            out += [f"{name} ({where}): argument {i} is {t}, {a.__name__} in the table"
                    for i, (t, a) in enumerate(zip(types, args)) if a is not CTYPES[t]]
        if restype is not CTYPES[ret]:
            out.append(f"{name} ({where}): returns {ret}, {restype.__name__} in the table")
    return out


def tables() -> list[tuple[Path, Table]]:
    """Each library's sources and the table its record binds (`Library.signatures`)."""
    return [(CSRC, KERNELS.signatures), (CUTLASS_SRC, CUTLASS.signatures)]


def test_the_tables_match_the_prototypes() -> None:
    """Both tables against their library's prototypes: every launcher compared, argument by argument. The records bind
    the module's tables, every fused op returning an int."""
    assert KERNELS.signatures == {n: (args, ctypes.c_int) for n, args in SIGNATURES.items()}
    assert CUTLASS.signatures == CUTLASS_SIGNATURES
    for src, table in tables():
        protos = prototypes(src)
        assert table and mismatches(protos, table) == [], src.name
        assert protos.keys() == table.keys()


def _drop_last(args: list) -> list:
    return args[:-1]


def _first_int64_to_int(args: list) -> list:
    i = args.index(ctypes.c_int64)
    return [*args[:i], ctypes.c_int, *args[i + 1:]]


def _first_int_to_int64(args: list) -> list:
    i = args.index(ctypes.c_int)
    return [*args[:i], ctypes.c_int64, *args[i + 1:]]


@pytest.mark.parametrize("library, name, change, named", [
    (0, "lmk_g4_qkv", _drop_last, "lmk_g4_qkv (gemma.cu:"),
    (0, "lmk_attn512", _first_int64_to_int, "lmk_attn512 (attn512.cu:"),
    (0, "lmk_sample", _first_int_to_int64, "lmk_sample (sampler.cu:"),
    (0, "lmk_get_pdl", lambda args: [ctypes.c_int], "lmk_get_pdl (launch.cu:"),
    (1, "lmk_fp8_gemm_sm120", _first_int_to_int64, "lmk_fp8_gemm_sm120 (fp8_gemm_sm120.cu:"),
])
def test_a_changed_entry_is_named(library, name, change, named) -> None:
    """The mutation check: one entry altered in a copy of its table (an argument dropped or added, int and int64_t
    swapped), and the comparison names that launcher alone."""
    src, table = tables()[library]
    args, restype = table[name]
    found = mismatches(prototypes(src), {**table, name: (change(args), restype)})
    assert found and all(line.startswith(named) for line in found), found


def test_a_changed_return_type_or_name_is_named() -> None:
    """The workspace query returns an int64_t (the others an int); a launcher missing from its table, or an entry with
    no launcher, is named too."""
    src, table = tables()[1]
    protos = prototypes(src)
    changed = {**table, "lmk_fp8_gemm_sm120_workspace": (table["lmk_fp8_gemm_sm120_workspace"][0], ctypes.c_int)}
    (line,) = mismatches(protos, changed)
    assert line.startswith("lmk_fp8_gemm_sm120_workspace (") and line.endswith("returns int64_t, c_int in the table")
    src, table = tables()[0]
    protos = prototypes(src)
    renamed = {("lmk_g4_kv_cast_v2" if n == "lmk_g4_kv_cast" else n): v for n, v in table.items()}
    assert mismatches(protos, renamed) == ["lmk_g4_kv_cast_v2: in the table, defined nowhere",
                                           f"lmk_g4_kv_cast ({protos['lmk_g4_kv_cast'][2]}): not in the table"]


def test_the_parse_refuses_what_it_cannot_check(tmp_path) -> None:
    """A parameter type ctypes is not given here, and an LMK_API the parse would skip (indented, or in a header),
    fail the parse rather than pass unchecked; the macro's #define and comments (parentheses in them too) are not
    launchers."""
    (tmp_path / "a.cuh").write_text('#define LMK_API extern "C"\n// LMK_API in a comment\n')
    (tmp_path / "a.cu").write_text("LMK_API int f(const void* x, // the input (rows)\n"
                                   "              int64_t n, /* ) */ cudaStream_t s) {\n#define X \\\n  (n)\n"
                                   "  return 0;\n}\n/* retired:\nLMK_API int old(int n) { return 0; }\n*/\n"
                                   "LMK_API int64_t g(void) { return 0; }\n")
    assert prototypes(tmp_path) == {"f": (["const void*", "int64_t", "cudaStream_t"], "int", "a.cu:1"),
                                    "g": ([], "int64_t", "a.cu:10")}
    for name, text, error in (
            ("b.cu", "LMK_API int h(const int* x) { return 0; }\n", "h's parameter 'const int\\* x'"),
            ("b.cu", "LMK_API void* h() { return 0; }\n", "an LMK_API that is not a launcher's definition"),
            ("b.cu", "  LMK_API int h() { return 0; }\n", "b.cu:1: an LMK_API that is not"),
            ("b.cuh", "LMK_API int h() { return 0; }\n", "b.cuh:1: an LMK_API that is not"),
            ("b.cu", "LMK_API int f() { return 0; }\n", "f is also defined at a.cu:1"),
            ("b.cu", "LMK_API int h(int n, int m { return 0; }\n", "h's parameter list does not close")):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=error):
            prototypes(tmp_path)
        (tmp_path / name).unlink()
