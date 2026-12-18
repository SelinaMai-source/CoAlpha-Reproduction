"""Trusted child entrypoint. The launcher mounts only its inputs and numeric runtime."""
import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import socket
import sys

sys.path.insert(0, "/packages")


def restrict(memory):
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (150, 150))
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("Seccomp initialization failed")
    try:
        forbidden = ("socket", "socketpair", "fork", "vfork", "clone", "clone3", "execve", "execveat",
                     "mount", "umount2", "setns", "unshare", "ptrace", "bpf", "io_uring_setup")
        for name in forbidden:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0):
                raise RuntimeError("Seccomp rule failed")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Seccomp load failed")
    finally:
        lib.seccomp_release(ctx)


def probe():
    import numpy
    import pandas
    import pyarrow
    import talib
    from scipy import stats

    restrict(4 * 1024**3)
    assert Path("/in/probe").read_text() == "read only"
    assert not Path("/home").exists() and not Path("/root").exists() and not Path("/etc/passwd").exists()
    assert not any("KEY" in name or "PASSWORD" in name or "TOKEN" in name for name in os.environ)
    for attempt in (lambda: Path("/in/probe").write_text("invalid"), socket.socket, os.fork):
        try:
            attempt()
        except OSError:
            pass
        else:
            raise RuntimeError("Expected operation to be denied")
    Path("/out/probe").write_text("ok")
    print("OK read-only-input no-host no-network no-process no-credentials")


def factor():
    import builtins
    import math
    import numpy as np
    import pandas as pd
    import pyarrow
    import talib
    from scipy import stats

    values = json.loads(Path("/in/spec.json").read_text())
    data = pd.read_parquet("/in/input.parquet").set_index(values["keys"])
    code = compile(values["code"], "<factor>", "exec")
    restrict(values["memory"])

    def numeric_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in {"numpy", "pandas", "scipy", "scipy.stats", "talib", "math"}:
            raise ImportError("Only numerical libraries are allowed")
        return builtins.__import__(name, globals, locals, fromlist, level)

    names = ("all", "any", "abs", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list",
             "max", "min", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple",
             "zip", "ValueError", "TypeError", "ZeroDivisionError", "Exception")
    scope = {"np": np, "pd": pd, "math": math, "stats": stats, "talib": talib, "__name__": "candidate",
             "__builtins__": {name: getattr(builtins, name) for name in names} | {"__import__": numeric_import}}
    stock_scope = values.get("stock_scope")
    if stock_scope:
        members = data.pop("scope_member").astype(bool)
        def cross(series, operation, parameter=None):
            if not isinstance(series,pd.Series) or not series.index.equals(data.index):
                raise ValueError("Cross-section requires the aligned stock panel")
            masked = series.where(members)
            grouped = masked.groupby(level="date")
            if operation == "rank":
                return grouped.rank(pct=True)
            if operation == "quantile":
                return grouped.transform("quantile", q=parameter).where(members)
            return grouped.transform(operation).where(members)
        if stock_scope == "member_panel":
            for operation in ("mean","rank","std","median","sum","min","max","count","quantile"):
                scope[f"cs_{operation}"] = lambda s, p=None, op=operation: cross(s,op,p)
    exec(code, scope)
    function = scope[values["function"]]
    if stock_scope == "instrument":
        pieces=[]
        for _, group in data.groupby(level="instrument_id",sort=False):
            part = function(group.copy())
            if not isinstance(part,pd.Series) or not part.index.equals(group.index):
                raise ValueError("Expected one Series aligned to the instrument history")
            pieces.append(part)
        result = pd.concat(pieces).reindex(data.index)
    else:
        result = function(data.copy())
    if not isinstance(result, pd.Series) or not result.index.equals(data.index):
        raise ValueError("Expected one index-aligned Series")
    if not pd.api.types.is_numeric_dtype(result.dtype) or pd.api.types.is_complex_dtype(result.dtype):
        raise ValueError("Expected real numerical values")
    np.save("/out/values.npy", result.to_numpy(dtype=np.float64, na_value=np.nan), allow_pickle=False)


def values_source():
    return json.loads(Path("/in/spec.json").read_text()).get("code", "")


if __name__ == "__main__":
    try:
        {"probe": probe, "factor": factor}[sys.argv[1]]()
    except Exception as exc:
        # Never send values, raw tracebacks or paths to a model.
        tb = exc.__traceback__
        line = 0
        while tb:
            if tb.tb_frame.f_code.co_filename == "<factor>":
                line = tb.tb_lineno
            tb = tb.tb_next
        message = str(exc)
        safe = (
            message
            if message
            in {
                "Expected one index-aligned Series",
                "Expected one Series aligned to the instrument history",
                "Expected real numerical values",
            }
            else ""
        )
        if (
            isinstance(exc, KeyError)
            and exc.args
            and isinstance(exc.args[0], str)
            and exc.args[0].isidentifier()
            and exc.args[0] in values_source()
        ):
            safe = exc.args[0][:64]
        Path("/out/failure.json").write_text(json.dumps([type(exc).__name__, line, safe]))
        raise
