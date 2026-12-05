"""Subprocess entry point that runs one task inside an isolated environment.

Module-level imports stay in the standard library so the worker starts under
old library versions; hftool itself is imported lazily.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Dict, List, Optional


def _text_of(result: Any) -> Optional[str]:
    if isinstance(result, str):
        return result
    if isinstance(result, dict) and isinstance(result.get("text"), str):
        return result["text"]
    return None


def _run(request: Dict[str, Any]) -> Any:
    for entry in reversed(request.get("sys_path") or []):
        sys.path.insert(0, entry)

    from hftool.core.executor import create_task_handler
    from hftool.core.registry import get_task_config

    task_name = request["task_name"]
    handler = create_task_handler(
        task_name, get_task_config(task_name), request["device"], request.get("dtype")
    )
    return handler.execute(
        model=request["model"],
        input_data=request["input_data"],
        output_path=request.get("output_path"),
        load_kwargs=request.get("load_kwargs") or {},
        infer_kwargs=request.get("infer_kwargs") or {},
        **(request.get("extra_kwargs") or {}),
    )


def main(argv: List[str]) -> int:
    request_path, result_path = argv[0], argv[1]
    try:
        with open(request_path, encoding="utf-8") as handle:
            request = json.load(handle)
        outcome: Dict[str, Any] = {"success": True, "text": _text_of(_run(request))}
        code = 0
    except Exception as exc:  # report every failure to the parent
        outcome = {"success": False, "error": str(exc), "traceback": traceback.format_exc()}
        print(outcome["traceback"], file=sys.stderr)
        code = 1
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(outcome, handle, default=str)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
