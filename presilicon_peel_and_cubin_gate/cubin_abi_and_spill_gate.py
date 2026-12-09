#!/usr/bin/env python3
"""Pre-Flight sm_86 CUBIN ELF ABI, Global .nv.info Zero-Spill SASS, & Serializer Gate (0 bare asserts, 0 /tmp, 0 sudo, 0 unlink)."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

QPU = False
CLAY_PROOF = 0

TRITON_NV_BIN = Path(
    "/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/triton/backends/nvidia/bin"
)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[CUBIN_GATE_FAIL] {msg}")


# ---------------------------------------------------------------------------
# 1. Pure-Python 64-Bit CUDA ELF Global `.nv.info` + `.nv.info.<kernel>` Parser
# ---------------------------------------------------------------------------
EIATTR_FRAME_SIZE = 0x11
EIATTR_MIN_STACK_SIZE = 0x12
EIATTR_KPARAM_INFO = 0x17
SHT_SYMTAB = 2
SHT_NOBITS = 8


def _read_cstr(blob: bytes, off: int) -> str:
    if off < 0 or off >= len(blob):
        return ""
    end = blob.find(b"\x00", off)
    if end < 0:
        end = len(blob)
    return blob[off:end].decode("utf-8", errors="replace")


def parse_cubin_elf_nvinfo_bytes(raw: bytes, label: str = "<memory>") -> dict[str, dict[str, Any]]:
    require_ok(len(raw) >= 64 and raw[:4] == b"\x7fELF", f"{label}: not a valid ELF binary")
    require_ok(raw[4] == 2 and raw[5] == 1, f"{label}: expected 64-bit little-endian ELF")

    (e_shoff,) = struct.unpack_from("<Q", raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    require_ok(
        e_shoff > 0 and e_shentsize >= 64 and e_shnum > 0 and e_shstrndx < e_shnum,
        f"{label}: invalid ELF section table",
    )

    sections: list[tuple[int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        require_ok(off + 64 <= len(raw), f"{label}: truncated section header {i}")
        sh_name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link, _info, _align, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", raw, off
        )
        if sh_type != SHT_NOBITS:
            require_ok(sh_offset + sh_size <= len(raw), f"{label}: truncated section {i} data")
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    shstr_off, shstr_sz = sections[e_shstrndx][2], sections[e_shstrndx][3]
    shstrtab = raw[shstr_off : shstr_off + shstr_sz]

    # Parse `.symtab` -> `sym_idx -> symbol_name` so global `.nv.info` `0x11`/`0x12` entries resolve to kernels!
    sym_names: dict[int, str] = {}
    for sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type == SHT_SYMTAB or _read_cstr(shstrtab, sh_name) == ".symtab":
            entsz = sh_entsize if sh_entsize >= 24 else 24
            require_ok(0 <= sh_link < e_shnum, f"{label}: invalid .symtab sh_link={sh_link}")
            st_off, st_sz = sections[sh_link][2], sections[sh_link][3]
            strtab = raw[st_off : st_off + st_sz]
            nsym = sh_size // entsz
            for idx in range(nsym):
                (st_name,) = struct.unpack_from("<I", raw, sh_offset + idx * entsz)
                sym_names[idx] = _read_cstr(strtab, st_name)

    def _iter_nvinfo_records(blob: bytes, sec_label: str) -> list[tuple[int, int, int, bytes]]:
        recs: list[tuple[int, int, int, bytes]] = []
        pos = 0
        while pos < len(blob):
            require_ok(pos + 4 <= len(blob), f"{label}:{sec_label}: truncated nvinfo record header at {pos}")
            fmt, attr, val16 = struct.unpack_from("<BBH", blob, pos)
            pos += 4
            require_ok(fmt in (0x01, 0x02, 0x03, 0x04), f"{label}:{sec_label}: unknown EIFMT=0x{fmt:02x}")
            if fmt == 0x04:  # EIFMT_SVAL (val16 = byte size of payload)
                require_ok(pos + val16 <= len(blob), f"{label}:{sec_label}: truncated SVAL payload (need {val16})")
                payload = blob[pos : pos + val16]
                pos += val16
            else:
                # EIFMT_NVAL (0x01), EIFMT_BVAL (0x02), EIFMT_HVAL (0x03) store values inline in the 4B header.
                payload = b""
            recs.append((fmt, attr, val16, payload))
        return recs

    # Pass 1: Parse global `.nv.info` (where NVIDIA ptxas/nvrtc actually emits EIATTR_FRAME_SIZE 0x11 & MIN_STACK_SIZE 0x12!)
    global_frame: dict[str, int] = {}
    global_min_stack: dict[str, int] = {}
    global_nvinfo_entries = 0
    for sh_name, _sh_type, sh_offset, sh_size, _sh_link, _sh_entsize in sections:
        sname = _read_cstr(shstrtab, sh_name)
        if sname != ".nv.info":
            continue
        blob = raw[sh_offset : sh_offset + sh_size]
        for fmt, attr, _val16, payload in _iter_nvinfo_records(blob, ".nv.info"):
            if fmt == 0x04 and attr in (EIATTR_FRAME_SIZE, EIATTR_MIN_STACK_SIZE):
                require_ok(len(payload) >= 8, f"{label}:.nv.info: truncated 0x{attr:02x} payload")
                sym_idx, nbytes = struct.unpack_from("<II", payload, 0)
                ktarget = sym_names.get(sym_idx, f"<sym#{sym_idx}>")
                global_nvinfo_entries += 1
                if attr == EIATTR_FRAME_SIZE:
                    global_frame[ktarget] = max(global_frame.get(ktarget, 0), nbytes)
                else:
                    global_min_stack[ktarget] = max(global_min_stack.get(ktarget, 0), nbytes)

    # Fail closed if ANY symbol (even helper/unlisted) has non-zero global frame/min_stack!
    for sym_k, fsz in global_frame.items():
        require_ok(fsz == 0, f"{label}: global .nv.info EIATTR_FRAME_SIZE({sym_k}) = {fsz} != 0 (spill!)")
    for sym_k, msz in global_min_stack.items():
        require_ok(msz == 0, f"{label}: global .nv.info EIATTR_MIN_STACK_SIZE({sym_k}) = {msz} != 0 (stack!)")

    # Pass 2: Parse per-kernel `.nv.info.<kernel>` for KPARAM_INFO & any local 0x11/0x12 attributes
    kernels: dict[str, dict[str, Any]] = {}
    for sh_name, _sh_type, sh_offset, sh_size, _sh_link, _sh_entsize in sections:
        sname = _read_cstr(shstrtab, sh_name)
        if not sname.startswith(".nv.info."):
            continue
        kname = sname[len(".nv.info.") :]
        blob = raw[sh_offset : sh_offset + sh_size]
        params: dict[int, tuple[int, int]] = {}  # ordinal -> (offset, size_bytes)
        frame_bytes = global_frame.get(kname, 0)
        min_stack_bytes = global_min_stack.get(kname, 0)

        for fmt, attr, _val16, payload in _iter_nvinfo_records(blob, sname):
            if fmt == 0x04:
                if attr == EIATTR_KPARAM_INFO:
                    require_ok(len(payload) >= 12, f"{label}:{sname}: truncated KPARAM_INFO")
                    _idx, ordinal, poff, flags = struct.unpack_from("<IHHI", payload, 0)
                    psize = (flags >> 18) & 0x3FFF
                    require_ok(ordinal not in params, f"{label}:{sname}: duplicate param ordinal {ordinal}")
                    params[ordinal] = (poff, psize)
                elif attr == EIATTR_FRAME_SIZE:
                    require_ok(len(payload) >= 8, f"{label}:{sname}: truncated FRAME_SIZE")
                    _idx, fsz = struct.unpack_from("<II", payload, 0)
                    frame_bytes = max(frame_bytes, fsz)
                elif attr == EIATTR_MIN_STACK_SIZE:
                    require_ok(len(payload) >= 8, f"{label}:{sname}: truncated MIN_STACK_SIZE")
                    _idx, msz = struct.unpack_from("<II", payload, 0)
                    min_stack_bytes = max(min_stack_bytes, msz)

        ords = sorted(params)
        require_ok(ords == list(range(len(ords))), f"{label}:{sname}: non-contiguous param ordinals {ords}")
        ordered = [params[i] for i in ords]
        # Verify strictly monotonic, non-overlapping parameter offsets:
        prev_end = 0
        for poff, psize in ordered:
            require_ok(psize > 0 and poff >= prev_end, f"{label}:{sname}: overlapping/zero param layout {ordered}")
            prev_end = poff + psize

        kernels[kname] = {
            "num_params": len(ordered),
            "param_offsets": [p[0] for p in ordered],
            "param_sizes": [p[1] for p in ordered],
            "frame_bytes": frame_bytes,
            "min_stack_bytes": min_stack_bytes,
            "global_nvinfo_stack_entries": global_nvinfo_entries,
        }
    require_ok(len(kernels) > 0, f"{label}: no .nv.info.<kernel> sections found")
    return kernels


def parse_cubin_elf_nvinfo(cubin_path: Path) -> dict[str, dict[str, Any]]:
    return parse_cubin_elf_nvinfo_bytes(cubin_path.read_bytes(), str(cubin_path))


# ---------------------------------------------------------------------------
# 2. SASS Zero-Spill & Forbidden-Instruction Scanner (`nvdisasm` / `cuobjdump`)
# ---------------------------------------------------------------------------
FORBIDDEN_MNEMONICS = re.compile(r"\b(LDL|STL|IDIV|UDIV|IREM|UREM)\b")


def find_disassembler() -> tuple[str | None, str]:
    for name in ("nvdisasm", "cuobjdump"):
        hit = shutil.which(name)
        if hit:
            return hit, name
        trit = TRITON_NV_BIN / name
        if trit.is_file() and os.access(trit, os.X_OK):
            return str(trit), name
    return None, "none"


def audit_cubin_sass(cubin_path: Path, disasm_bin: str | None, disasm_kind: str) -> dict[str, Any]:
    if not disasm_bin:
        return {"sass_checked": False, "disassembler": "none", "forbidden_hits": [], "resources": {}}

    cmd = [disasm_bin, str(cubin_path)] if disasm_kind == "nvdisasm" else [disasm_bin, "--dump-sass", str(cubin_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    require_ok(proc.returncode == 0, f"{disasm_kind} failed on {cubin_path}: {proc.stderr.strip()}")
    hits: list[str] = []
    for line in proc.stdout.splitlines():
        code = line.split("//", 1)[0]
        m = FORBIDDEN_MNEMONICS.search(code)
        if m:
            hits.append(f"{m.group(1)}: {code.strip()}")
            if len(hits) >= 8:
                break
    require_ok(len(hits) == 0, f"{cubin_path.name} contains forbidden SASS spill/div ops: {hits[:3]}")

    resources: dict[str, dict[str, int]] = {}
    cuobj = shutil.which("cuobjdump") or (
        str(TRITON_NV_BIN / "cuobjdump") if (TRITON_NV_BIN / "cuobjdump").is_file() else None
    )
    if cuobj:
        rproc = subprocess.run([cuobj, "--dump-resource-usage", str(cubin_path)], capture_output=True, text=True, check=False)
        require_ok(
            rproc.returncode == 0,
            f"cuobjdump --dump-resource-usage failed on {cubin_path.name}: {rproc.stderr.strip()}",
        )
        cur_fn = None
        for ln in rproc.stdout.splitlines():
            mf = re.search(r"Function\s+([^\s:]+):", ln)
            if mf:
                cur_fn = mf.group(1)
                resources[cur_fn] = {}
            elif cur_fn:
                for key in ("REG", "STACK", "SHARED", "LOCAL"):
                    mv = re.search(rf"\b{key}:(\d+)", ln)
                    if mv:
                        resources[cur_fn][key] = int(mv.group(1))
                if resources[cur_fn].get("STACK", 0) != 0 or resources[cur_fn].get("LOCAL", 0) != 0:
                    require_ok(False, f"{cubin_path.name}::{cur_fn} non-zero STACK/LOCAL: {resources[cur_fn]}")
    return {"sass_checked": True, "disassembler": disasm_kind, "forbidden_hits": hits, "resources": resources}


# ---------------------------------------------------------------------------
# 3. Canonical Campaign 36 ABI Specifications (`ctypes` Byte-Size Contracts)
# ---------------------------------------------------------------------------
P64 = ctypes.sizeof(ctypes.c_void_p)  # 8
U64 = ctypes.sizeof(ctypes.c_uint64)  # 8
I32 = ctypes.sizeof(ctypes.c_int32)   # 4
U32 = ctypes.sizeof(ctypes.c_uint32)  # 4
F32 = ctypes.sizeof(ctypes.c_float)   # 4

C36_EXPECTED_ABI: dict[str, list[int]] = {
    # Track 1 v5.2 Fonollosa 2048-bit Warp-DFS (exact 19-arg live launch contract incl. 16B M3Omega4Params + audit kernel):
    "audit_fonollosa_m3_omega4_sm86_kernel": [16, P64, I32, P64, I32],
    "fon11_warp_dfs_kernel_v5_2_fast": [P64, U64, I32, I32, I32, I32, I32, I32, 16, I32, P64, P64, P64, P64, P64, P64, P64, I32, P64],
    "fon11_warp_dfs_kernel_v5_2_m3":   [P64, U64, I32, I32, I32, I32, I32, I32, 16, I32, P64, P64, P64, P64, P64, P64, P64, I32, P64],
    # Track 2.1 Unified 11,584-Det _u64log Coset-LSE + Pass-2B Peel Stack (all 8 kernels):
    "relay_bp_s_active_11584_sm86_kernel": [I32, I32, I32, I32, I32, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64],
    "extract_unsat_clusters_64_v5_11584_u64log_kernel": [P64, I32, I32, I32, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, I32, P64, F32],
    "extract_unsat_clusters_128_v5_11584_u64log_kernel": [P64, I32, I32, I32, I32, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, I32, P64, F32],
    "warp_lsd_osd2_64det_coset_v4_u64log_kernel": [P64, I32, P64, P64, P64],
    "warp_lsd_osd2_128det_coset_v3_u64log_kernel": [P64, I32, P64, P64, P64],
    "apply_cluster_corrections_atomic_64_kernel": [P64, P64, P64, I32, I32, P64],
    "apply_cluster_corrections_atomic_128_kernel": [P64, P64, P64, I32, I32, P64],
    "peel_open32_lyapunov_11584_u64log_sm86_kernel": [I32, I32, I32, F32, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64, P64],
    # Track 3 Starlight 30-Qubit Frobenius + Griffiths-Niu QPE Stack (all 5 kernels):
    "starlight_modmul_gather_sm86_kernel": [P64, P64, U32, U32, P64, I32],
    "starlight_modmul_involution_inplace_sm86_kernel": [P64, U32, U32, I32],
    "starlight_modmul_scatter_commit_sm86_kernel": [P64, P64, U32, I32],
    "starlight_gn_qpe_collapse_reset_sm86_kernel": [P64, P64, I32, I32, U32, P64],
    "starlight_gn_qpe_rz_hadamard_prob1_sm86_kernel": [P64, P64, I32, U64, P64, P64, P64],
}


def verify_cubin_file(cubin_path: Path, disasm_bin: str | None, disasm_kind: str, check_abi: bool = True) -> dict[str, Any]:
    require_ok(cubin_path.is_file(), f"Missing CUBIN file: {cubin_path}")
    raw = cubin_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    elf_info = parse_cubin_elf_nvinfo_bytes(raw, str(cubin_path))
    abi_checked: list[str] = []
    for kname, kmeta in elf_info.items():
        require_ok(
            kmeta["frame_bytes"] == 0 and kmeta["min_stack_bytes"] == 0,
            f"{cubin_path.name}::{kname} has non-zero ELF stack/frame: {kmeta}",
        )
        if check_abi:
            require_ok(
                kname in C36_EXPECTED_ABI,
                f"Unlisted kernel in {cubin_path.name} (fail-closed ABI gate): {kname}",
            )
            exp = C36_EXPECTED_ABI[kname]
            got = kmeta["param_sizes"]
            require_ok(
                got == exp,
                f"ABI mismatch on {cubin_path.name}::{kname}: got param_sizes={got} vs expected={exp}",
            )
            abi_checked.append(kname)
    sass_res = audit_cubin_sass(cubin_path, disasm_bin, disasm_kind)
    return {
        "cubin": cubin_path.name,
        "size_bytes": len(raw),
        "sha256": sha,
        "abi_checked_kernels": abi_checked,
        "kernels": elf_info,
        **sass_res,
    }


def _build_synthetic_elf(
    frame_bytes: int, min_stack_bytes: int = 0, param_sizes: tuple[int, int] = (4, 8)
) -> bytes:
    """Build a standard NVIDIA-style 64-bit ELF with `.symtab`, `.strtab`, global `.nv.info`, and `.nv.info.test_k`."""
    # Section names in `.shstrtab`:
    #   1: .shstrtab, 11: .strtab, 19: .symtab, 27: .nv.info, 36: .nv.info.test_k
    shstr = b"\x00.shstrtab\x00.strtab\x00.symtab\x00.nv.info\x00.nv.info.test_k\x00"
    strtab = b"\x00test_k\x00"
    # `.symtab`: 2 Elf64_Sym entries (24 bytes each): sym 0 = null, sym 1 = "test_k" (st_name=1)
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0) + struct.pack("<IBBHQQ", 1, 0x12, 0, 0, 0, 0)
    # Global `.nv.info`: standard NVIDIA layout carrying EIATTR_FRAME_SIZE (0x11) and EIATTR_MIN_STACK_SIZE (0x12) for sym 1
    global_nvi = (
        struct.pack("<BBHII", 0x04, EIATTR_FRAME_SIZE, 8, 1, frame_bytes)
        + struct.pack("<BBHII", 0x04, EIATTR_MIN_STACK_SIZE, 8, 1, min_stack_bytes)
    )
    # Per-kernel `.nv.info.test_k`: KPARAM_INFO with inline EIFMT_HVAL (0x03) record between entries
    kern_nvi = (
        struct.pack("<BBHIHHI", 0x04, EIATTR_KPARAM_INFO, 12, 0, 0, 0, (param_sizes[0] << 18))
        + struct.pack("<BBH", 0x03, 0x1E, 0x0040)
        + struct.pack("<BBHIHHI", 0x04, EIATTR_KPARAM_INFO, 12, 0, 1, 8, (param_sizes[1] << 18))
    )

    off_shstr = 64
    off_str = off_shstr + len(shstr)
    off_sym = off_str + len(strtab)
    off_gnvi = off_sym + len(symtab)
    off_knvi = off_gnvi + len(global_nvi)
    shoff = off_knvi + len(kern_nvi)

    ehdr = bytearray(64)
    ehdr[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHH", ehdr, 58, 64, 6, 1)  # 6 sections, shstrndx=1

    sh0 = bytearray(64)
    sh1 = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, off_shstr, len(shstr), 0, 0, 1, 0)         # .shstrtab
    sh2 = struct.pack("<IIQQQQIIQQ", 11, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)         # .strtab
    sh3 = struct.pack("<IIQQQQIIQQ", 19, SHT_SYMTAB, 0, 0, off_sym, len(symtab), 2, 1, 8, 24)  # .symtab (link=2 -> .strtab)
    sh4 = struct.pack("<IIQQQQIIQQ", 27, 1, 0, 0, off_gnvi, len(global_nvi), 0, 0, 4, 0)    # .nv.info
    sh5 = struct.pack("<IIQQQQIIQQ", 36, 1, 0, 0, off_knvi, len(kern_nvi), 0, 0, 4, 0)      # .nv.info.test_k

    return bytes(ehdr) + shstr + strtab + symtab + global_nvi + kern_nvi + bytes(sh0) + sh1 + sh2 + sh3 + sh4 + sh5


def run_inmem_selftest() -> None:
    # 1. Positive parse: global .nv.info frame_bytes=0, min_stack=0, params=[4, 8]
    raw_ok = _build_synthetic_elf(frame_bytes=0, min_stack_bytes=0, param_sizes=(4, 8))
    parsed = parse_cubin_elf_nvinfo_bytes(raw_ok, "<selftest_ok>")
    require_ok("test_k" in parsed, "Selftest failed to locate .nv.info.test_k")
    require_ok(parsed["test_k"]["param_sizes"] == [4, 8], f"Selftest param sizes wrong: {parsed}")
    require_ok(parsed["test_k"]["frame_bytes"] == 0 and parsed["test_k"]["min_stack_bytes"] == 0, "Selftest stack != 0")
    require_ok(parsed["test_k"]["global_nvinfo_stack_entries"] == 2, "Selftest missed global .nv.info entries")

    # 2. Negative mutant A: non-zero global .nv.info EIATTR_FRAME_SIZE=16 MUST fail closed!
    caught_frame = False
    try:
        parse_cubin_elf_nvinfo_bytes(_build_synthetic_elf(frame_bytes=16, min_stack_bytes=0), "<selftest_frame16>")
    except RuntimeError as exc:
        caught_frame = "EIATTR_FRAME_SIZE(test_k) = 16" in str(exc)
    require_ok(caught_frame, "Selftest failed to reject global .nv.info EIATTR_FRAME_SIZE=16!")

    # 3. Negative mutant B: non-zero global .nv.info EIATTR_MIN_STACK_SIZE=32 MUST fail closed!
    caught_stack = False
    try:
        parse_cubin_elf_nvinfo_bytes(_build_synthetic_elf(frame_bytes=0, min_stack_bytes=32), "<selftest_stack32>")
    except RuntimeError as exc:
        caught_stack = "EIATTR_MIN_STACK_SIZE(test_k) = 32" in str(exc)
    require_ok(caught_stack, "Selftest failed to reject global .nv.info EIATTR_MIN_STACK_SIZE=32!")

    # 4. JSON receipt serialization dry-run:
    blob_json = json.dumps({"status": "PASS", "kernels": parsed}, sort_keys=True)
    require_ok(len(json.loads(blob_json)["kernels"]) == 1, "JSON round-trip smoke check failed")
    print(
        "CUBIN_ABI_AND_SPILL_GATE_INMEM_SELFTEST_PASS pos_params=[4,8] "
        "global_frame16_caught=True global_stack32_caught=True json_rt=True"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-flight sm_86 CUBIN ELF ABI & Zero-Spill SASS Gate")
    ap.add_argument("cubins", nargs="*", help="Paths to .cubin files to audit")
    ap.add_argument("--selftest", action="store_true", help="Run pure in-memory ELF parser + mutant self-test")
    ap.add_argument("--require-disasm", action="store_true", help="Fail if neither nvdisasm nor cuobjdump is found")
    ap.add_argument("--no-abi", action="store_true", help="Skip C36_EXPECTED_ABI check (report param sizes only)")
    ap.add_argument("--out-json", default="", help="Optional atomic JSON receipt path")
    args = ap.parse_args()

    if args.selftest:
        run_inmem_selftest()
        if not args.cubins:
            return 0

    disasm_bin, disasm_kind = find_disassembler()
    if args.require_disasm:
        require_ok(disasm_bin is not None, "Disassembler (nvdisasm/cuobjdump) required but not found")

    reports = [verify_cubin_file(Path(p), disasm_bin, disasm_kind, check_abi=not args.no_abi) for p in args.cubins]
    summary = {
        "status": "CUBIN_PREFLIGHT_PASS",
        "qpu": QPU,
        "clay_proof": CLAY_PROOF,
        "disassembler": disasm_kind,
        "checked_count": len(reports),
        "reports": reports,
    }
    out_txt = json.dumps(summary, indent=2, sort_keys=True)

    if args.out_json:
        out_p = Path(args.out_json)
        tmp_p = out_p.with_name(f"{out_p.name}.part.{os.getpid()}")
        with open(tmp_p, "w", encoding="utf-8") as f:
            f.write(out_txt + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)

    abi_tot = sum(len(r["abi_checked_kernels"]) for r in reports)
    gstack_tot = sum(
        next(iter(r["kernels"].values()))["global_nvinfo_stack_entries"] for r in reports
    )
    print(
        f"CUBIN_PREFLIGHT_PASS count={len(reports)} abi_matched_kernels={abi_tot} "
        f"global_nvinfo_0x11_0x12_zero={gstack_tot} disasm={disasm_kind}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
