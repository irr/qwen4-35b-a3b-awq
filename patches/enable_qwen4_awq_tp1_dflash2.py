#!/usr/bin/env python3
"""Enable Qwen4 DFlash2 on SM75 for AutoAWQ checkpoints and single-GPU (TP1).

Run inside the derived runtime image. This only widens the validation gate in
vllm/model_executor/models/config.py so that:

  * model_config.quantization == "auto_awq" (vLLM's resolved name for AWQ
    checkpoints, including `--quantization awq_marlin`) is accepted alongside
    modelopt_mixed / fp8 / AutoRound compressed-tensors;
  * tensor_parallel_size == 1 is accepted alongside TP2 / TP4 on SM75.

No CUDA kernels are rebuilt.
"""

from __future__ import annotations

import importlib.metadata as metadata
import py_compile
import re
import sys
from pathlib import Path


def find_config_py() -> Path:
    attempted: list[str] = []
    candidates: list[Path] = []
    try:
        dist = metadata.distribution("vllm")
        candidates.append(Path(dist.locate_file("vllm/model_executor/models/config.py")))
        candidates.append(Path(dist.locate_file("")) / "vllm/model_executor/models/config.py")
    except metadata.PackageNotFoundError:
        pass
    for root in sys.path:
        if not root:
            continue
        candidates.append(Path(root) / "vllm/model_executor/models/config.py")
    for candidate in candidates:
        attempted.append(str(candidate))
        if candidate.is_file():
            return candidate.resolve()
    raise SystemExit(
        "Could not locate vllm/model_executor/models/config.py. Tried:\n  "
        + "\n  ".join(attempted)
    )


def main() -> int:
    path = find_config_py()
    text = path.read_text(encoding="utf-8")

    # Locate the supports_qwen4_dflash2 assignment block by balancing
    # parentheses so nested expressions like the quantization allow-list are
    # included in full.
    assign_re = re.compile(r"supports_qwen4_dflash2\s*=\s*\(")
    assign_match = assign_re.search(text)
    if assign_match is None:
        raise SystemExit(f"supports_qwen4_dflash2 block not found in {path}")
    open_index = text.find("(", assign_match.start())
    depth = 0
    close_index = -1
    for pos in range(open_index, len(text)):
        ch = text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_index = pos
                break
    if close_index < 0:
        raise SystemExit(f"Unterminated supports_qwen4_dflash2 block in {path}")

    block = text[assign_match.start() : close_index + 1]
    new_block = block

    allowed_literal = 'model_config.quantization in {"modelopt_mixed", "fp8"}'
    if allowed_literal in new_block:
        new_block = new_block.replace(
            allowed_literal,
            'model_config.quantization in {"modelopt_mixed", "fp8", '
            '"auto_awq", "awq", "awq_marlin"}',
            1,
        )
    elif '"auto_awq"' not in new_block:
        # Tolerant fallback if the upstream set formatting ever changes.
        set_re = re.compile(
            r'model_config\.quantization\s+in\s+\{(?P<items>[^}]*)\}'
        )
        set_match = set_re.search(new_block)
        if set_match is None:
            raise SystemExit(
                "Could not find the quantization allow-list inside "
                "supports_qwen4_dflash2"
            )
        items = set_match.group("items").strip()
        replacement = (
            f'model_config.quantization in {{{items}, "auto_awq", "awq", "awq_marlin"}}'
        )
        new_block = new_block[: set_match.start()] + replacement + new_block[set_match.end() :]

    tp_literal = "parallel_config.tensor_parallel_size in (2, 4)"
    if tp_literal in new_block:
        new_block = new_block.replace(
            tp_literal,
            "parallel_config.tensor_parallel_size in (1, 2, 4)",
            1,
        )
    elif "tensor_parallel_size in (1, 2, 4)" not in new_block:
        tp_re = re.compile(
            r"parallel_config\.tensor_parallel_size\s+in\s+\((?P<items>[^)]*)\)"
        )
        tp_match = tp_re.search(new_block)
        if tp_match is None:
            raise SystemExit(
                "Could not find the tensor_parallel_size check inside "
                "supports_qwen4_dflash2"
            )
        items = tp_match.group("items").strip()
        replacement = f"parallel_config.tensor_parallel_size in (1, 2, 4)" if "1" not in items.split(",") else tp_match.group(0)
        new_block = new_block[: tp_match.start()] + replacement + new_block[tp_match.end() :]

    if new_block != block:
        text = text[: assign_match.start()] + new_block + text[close_index + 1 :]
        path.write_text(text, encoding="utf-8")

    py_compile.compile(str(path), doraise=True)

    final = path.read_text(encoding="utf-8")
    final_start = assign_re.search(final)
    if final_start is None:
        raise SystemExit("Post-patch verification failed: block vanished")
    final_open = final.find("(", final_start.start())
    depth = 0
    final_close = -1
    for pos in range(final_open, len(final)):
        if final[pos] == "(":
            depth += 1
        elif final[pos] == ")":
            depth -= 1
            if depth == 0:
                final_close = pos
                break
    if final_close < 0:
        raise SystemExit("Post-patch verification failed: block became unterminated")
    final_block = final[final_start.start() : final_close + 1]
    expected_bits = ('"auto_awq"' in final_block, "in (1, 2, 4)" in final_block)
    if expected_bits != (True, True):
        raise SystemExit(
            "Post-patch verification failed: allowed_quant="
            f"{expected_bits[0]} tp1={expected_bits[1]}"
        )

    print(
        f"Patched {path}: Qwen4 DFlash2 gate now accepts auto_awq/awq/awq_marlin "
        "and tensor_parallel_size (1, 2, 4)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
