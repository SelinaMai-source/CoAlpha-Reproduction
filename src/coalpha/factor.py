"""Versionable source contract and rootless numerical execution."""
import ast
import json
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
import pandas as pd

from .contracts import validate_expected_sign
from .data import KEYS, MEMBER_SCOPE, coverage
from .state import Blocked, digest, write

KINDS = {"STOCK_CROSS_SECTIONAL", "CONDITIONAL_STOCK", "TIMING_DAY"}
DANGEROUS = {"eval", "exec", "compile", "getattr", "setattr", "delattr", "hasattr", "open", "input",
             "globals", "locals", "vars", "dir", "breakpoint", "help", "exit", "quit", "get_ipython",
             "load", "save", "loadtxt", "savetxt", "fromfile", "tofile", "memmap", "query",
             "backfill", "bfill", "interpolate", "expanding", "system", "popen", "ctypes", "ctypeslib"}
ALLOWED_IMPORTS = {"numpy", "pandas", "scipy.stats", "talib", "math"}
BLOCKS = {"FunctionDef", "Lambda", "For", "ListComp", "DictComp", "SetComp", "GeneratorExp"}


@dataclass(frozen=True)
class Factor:
    code: str
    mechanism: str
    fields: tuple
    window: int
    kind: str = "STOCK_CROSS_SECTIONAL"
    clock: str = "close"
    timing: str | None = None
    dependency: str | None = None
    warmup: int | None = None
    initialization: str | None = None
    stock_scope: str | None = None
    expected_sign: int | None = None

    def __post_init__(self):
        validate_expected_sign(self.expected_sign)

    def validate(self, allowed):
        if (self.kind not in KINDS or not isinstance(self.mechanism, str) or not self.mechanism.strip() or
                type(self.window) is not int or not 1 <= self.window <= 1260 or
                not self.fields or set(self.fields) - set(allowed) or self.clock not in {"close", "open"}):
            raise ValueError("Invalid declared mechanism, fields, window or clock")
        if self.kind == "TIMING_DAY" and self.timing is not None and not isinstance(self.timing, str):
            raise ValueError("Timing classification must be text when supplied")
        if self.kind != "TIMING_DAY" and self.timing is not None:
            raise ValueError("Timing policy supplied for a stock factor")
        if self.dependency not in {None, "finite", "recursive"}:
            raise ValueError("Unknown temporal dependency")
        if self.dependency == "recursive":
            if (type(self.warmup) is not int or not self.window <= self.warmup <= 1260
                    or self.initialization != "fixed_origin"):
                raise ValueError("Recursive factors require a bounded warmup and fixed_origin initialization")
        if self.stock_scope not in {None, "instrument", "member_panel"}:
            raise ValueError("Unknown stock scope")
        parsed, name = inspect(self.code)
        if self.dependency == "finite" and any(isinstance(x, ast.Attribute) and
                (x.attr in {"ewm", "expanding", "cumsum", "cumprod", "cummin", "cummax"} or
                 x.attr.startswith(("EMA","DEMA","TEMA","KAMA","T3","MAMA","MACD","ATR","ADX","RSI"))) for x in ast.walk(parsed)):
            raise ValueError("Recursive operator declared with a finite dependency")
        if self.stock_scope == "member_panel":
            validate_member_panel(parsed)
        return parsed, name

    @property
    def ast_hash(self):
        parsed, name = inspect(self.code)
        function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef))
        function.name = "factor"
        if ast.get_docstring(function):
            function.body = function.body[1:]
        for node in ast.walk(parsed):
            if isinstance(node, ast.Constant) and node.value == name:
                node.value = "factor"
        return digest(ast.dump(parsed, include_attributes=False))

    def registered(self):
        row = asdict(self)
        for name in ("dependency", "warmup", "initialization", "stock_scope", "expected_sign"):
            if row[name] is None:
                del row[name]
        return row | {"ast_hash": self.ast_hash}

    @classmethod
    def from_dict(cls, value, *, enforce_expected_sign=False):
        if enforce_expected_sign:
            validate_expected_sign(value.get("expected_sign"), required=True)
        fields = tuple(value["fields"])
        return cls(value["code"], value["mechanism"], fields, value["window"],
                   value.get("kind", "STOCK_CROSS_SECTIONAL"), value.get("clock", "close"),
                   value.get("timing"), value.get("dependency"), value.get("warmup"),
                   value.get("initialization"), value.get("stock_scope"), value.get("expected_sign"))


def validate_member_panel(parsed):
    """Require the data-bound helpers for cross-sectional aggregations."""
    reductions = {"mean","median","rank","std","var","sum","min","max","count","quantile","corr","cov",
                  "prod","nanmean","nanmedian","nanstd","nanvar","nansum","nanmin","nanmax","nanquantile",
                  "percentile","nanpercentile","average","unique","bincount","histogram","cumsum","cumprod",
                  "cummin","cummax","ffill","bfill","nlargest","nsmallest","transform","agg","apply","rolling","ewm","expanding"}
    blocked = {"pivot","pivot_table","unstack","resample","transpose","stack","to_numpy","values",
               "sort_values","sort_index","iloc","iat","take","reshape","ravel","dot","merge","concat"}
    for node in ast.walk(parsed):
        if isinstance(node, ast.Attribute) and node.attr in blocked:
            raise ValueError("Member-panel formulas must preserve keys and use scoped operations")
        if not isinstance(node, ast.Call):
            continue
        fun = node.func
        if isinstance(fun, ast.Name) and fun.id in {"sum","min","max","sorted","list","zip","enumerate"}:
            raise ValueError("Use scoped operators for member-panel reductions")
        if not isinstance(fun, ast.Attribute):
            continue
        if fun.attr == "groupby":
            key = next((k.value for k in node.keywords if k.arg == "level"),None)
            if not isinstance(key,ast.Constant) or key.value!="instrument_id" or node.args:
                raise ValueError("Use cs_* for date groups; temporal groups use level='instrument_id'")
        elif (isinstance(fun.value, ast.Name) and fun.value.id in {"talib", "stats"}):
            raise ValueError("Use instrument scope for array-wide technical indicators")
        elif fun.attr in {"shift","diff","pct_change"} | reductions:
            chain = [x.attr for x in ast.walk(fun.value) if isinstance(x, ast.Attribute)]
            if "groupby" not in chain:
                raise ValueError("Use cs_* for cross-section or chain an instrument_id group for temporal operations")


def _literal_nonnegative(node):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0


def inspect(code):
    if not isinstance(code, str) or len(code) > 40_000:
        raise ValueError("Source must be a bounded Python string")
    parsed = ast.parse(code)
    functions = [n for n in parsed.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1 or any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in parsed.body):
        raise ValueError("Expected one top-level factor function with allowlisted imports")
    fn = functions[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or args.defaults or args.kw_defaults or len(args.args) != 1
            or args.posonlyargs or args.kwarg or args.vararg or args.args[0].annotation):
        raise ValueError("Factor must accept one plain frame argument")
    # Only unique, unconditional assignments in the function prologue
    # qualify as nonnegative offsets. Reject shadowing and later stores.
    from collections import Counter

    stored = Counter(
        n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    aliases = {
        n.asname or n.name.split(".")[0] for n in ast.walk(fn) if isinstance(n, ast.alias)
    }
    names = {n.arg for n in ast.walk(fn) if isinstance(n, ast.arg)}
    constants = {}
    for stmt in fn.body:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            break
        key = stmt.targets[0].id
        if stored[key] == 1 and key not in aliases | names and _literal_nonnegative(stmt.value):
            constants[key] = (stmt.end_lineno, stmt.end_col_offset)
    for node in ast.walk(parsed):
        if isinstance(node, ast.Import) and any(
            a.name not in ALLOWED_IMPORTS for a in node.names
        ):
            raise ValueError("Import outside the allowed numerical libraries")
        if isinstance(node, ast.ImportFrom) and (
            node.level
            or (node.module or "") != "scipy"
            or [a.name for a in node.names] != ["stats"]
        ):
            raise ValueError("Import outside the allowed numerical libraries")
        if isinstance(
            node,
            (
                ast.Global,
                ast.Nonlocal,
                ast.ClassDef,
                ast.AsyncFunctionDef,
                ast.While,
                ast.With,
                ast.AsyncWith,
                ast.Delete,
                ast.Try,
                ast.Yield,
                ast.YieldFrom,
            ),
        ):
            raise ValueError("Unsupported construct in factor")
        if isinstance(node, ast.Name) and (
            node.id in DANGEROUS
            or node.id.startswith("__")
            or (node.id.startswith("_") and node.id not in stored)
        ):
            raise ValueError("Disallowed name")
        if isinstance(node, ast.Attribute) and (
            node.attr in DANGEROUS
            or node.attr.startswith("_")
            or node.attr.startswith(("read_", "to_", "set_"))
        ):
            # Pure conversions frequently used by the original templates.
            if node.attr not in {"to_numpy", "to_numeric", "to_frame", "to_datetime"}:
                raise ValueError("Disallowed attribute")
        if isinstance(
            node, (ast.For, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            if any(
                type(child).__name__ in BLOCKS - {"Lambda", "FunctionDef"}
                for child in ast.walk(node)
                if child is not node
            ):
                raise ValueError("Nested iteration")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in {"shift", "diff", "pct_change", "roll"}:
                values = [k.value for k in node.keywords if k.arg in {"periods", "shift"}]
                values += node.args[1:2] if attr == "roll" else node.args[:1]
                if any(k.arg is None for k in node.keywords) or any(
                    not (
                        _literal_nonnegative(value)
                        or (
                            attr != "roll"
                            and isinstance(value, ast.Name)
                            and value.id in constants
                            and constants[value.id] <= (node.lineno, node.col_offset)
                        )
                    )
                    for value in values
                ):
                    raise ValueError("Temporal offsets must be literal and nonnegative")
            if any(
                k.arg == "center"
                and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                for k in node.keywords
            ):
                raise ValueError("Centered windows are unavailable at the decision time")
    return parsed, fn.name


class Sandbox:
    PACKAGES = ("numpy", "numpy.libs", "pandas", "pyarrow", "scipy", "scipy.libs", "talib", "ta_lib.libs",
                "pytz", "dateutil", "tzdata", "six.py")

    def __init__(self, root, timeout=180, memory_gib=4):
        self.root = Path(root)
        local = self.root / ".local/sandbox/usr/bin/bwrap"
        self.binary = str(local) if local.exists() else shutil.which("bwrap")
        self.timeout, self.memory = timeout, memory_gib * 1024**3
        self.base = Path(sys.base_prefix)
        libpath = self.base / "lib"
        self.version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        self.site = Path(sysconfig.get_path("purelib", vars={"base": str(self.base)}))
        self.libpath = libpath if (libpath / self.version).exists() else None

    def command(self, work):
        if not self.binary:
            raise Blocked("BLOCKED_SANDBOX", "Install the project-local Bubblewrap runtime")
        command = [self.binary, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
                   "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                   "--dev", "/dev", "--dir", "/packages", "--tmpfs", "/tmp",
                   "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                   "--setenv", "TMPDIR", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                   "--ro-bind", str(Path(sys._base_executable).resolve()), "/runtime/bin/python3"]
        if self.libpath:
            command += ["--ro-bind", str(self.libpath), "/runtime/lib",
                        "--tmpfs", f"/runtime/lib/{self.version}/site-packages"]
        ta_lib = Path("/usr/local/lib/libta-lib.so.0")
        if ta_lib.is_file():
            command += ["--ro-bind", str(ta_lib.resolve()), "/native/libta-lib.so.0",
                        "--setenv", "LD_LIBRARY_PATH", "/native:/runtime/lib"]
        for name in self.PACKAGES:
            target = self.site / name
            if target.exists():
                command += ["--ro-bind", str(target), f"/packages/{name}"]
        command += ["--ro-bind", str(work / "in"), "/in", "--bind", str(work / "out"), "/out",
                    "--ro-bind", str(Path(__file__).with_name("worker.py")), "/worker.py",
                    "--chdir", "/tmp", "/runtime/bin/python3", "-I", "-S", "-B", "/worker.py"]
        return command

    def _run(self, work, *args):
        return subprocess.run(self.command(work) + list(args), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE if args == ("probe",) else subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=self.timeout,
                              env={"PATH": "/usr/bin:/bin"}, check=False)

    def _area(self):
        cache = self.root / ".local/sandbox-work"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=cache)

    def probe(self):
        with self._area() as directory:
            work = Path(directory)
            (work / "in").mkdir()
            (work / "out").mkdir()
            (work / "in/probe").write_text("read only")
            result = self._run(work, "probe")
            expected = b"OK read-only-input no-host no-network no-process no-credentials\n"
            if result.returncode or result.stdout != expected or not (work / "out/probe").is_file():
                raise Blocked("BLOCKED_SANDBOX", f"Runtime isolation probe failed ({result.returncode})")
        return "VERIFIED"

    def compute(self, spec, frame):
        keys = ["date"] if spec.kind == "TIMING_DAY" else KEYS
        if set(keys + list(spec.fields)) - set(frame) or frame.duplicated(keys).any():
            raise ValueError("Factor input does not match its declared keys and fields")
        _, name = spec.validate(frame.columns)
        scoped = MEMBER_SCOPE in frame and spec.kind != "TIMING_DAY"
        if scoped and spec.stock_scope is None:
            raise ValueError("Stock panel execution requires its declared scope")
        columns = keys + list(spec.fields) + ([MEMBER_SCOPE] if scoped else [])
        data = frame[columns].sort_values(keys).reset_index(drop=True)
        return self._run_ordered(spec, data, keys, scoped, name)

    def _run_ordered(self, spec, data, keys, scoped, name):
        """Only validated, sorted projections with unique keys enter the sandbox."""
        with self._area() as directory:
            work = Path(directory)
            (work / "in").mkdir()
            (work / "out").mkdir()
            data.to_parquet(work / "in/input.parquet", index=False)
            write(work / "in/spec.json", {"code": spec.code, "function": name, "keys": keys, "memory": self.memory,
                                            "stock_scope": spec.stock_scope if scoped else None})
            try:
                process = self._run(work, "factor")
            except subprocess.TimeoutExpired:
                raise ValueError("Factor exceeded execution timeout") from None
            output = work / "out/values.npy"
            if process.returncode or not output.is_file():
                failure=work/"out/failure.json"
                if failure.is_file() and not failure.is_symlink() and failure.stat().st_size<1024:
                    kind,line,detail=json.loads(failure.read_text())
                    if isinstance(kind,str) and kind.isidentifier() and type(line) is int and isinstance(detail,str):
                        raise ValueError(f"Factor failed isolated execution ({kind}, source line {line}): {detail}")
                raise ValueError(f"Factor failed isolated execution ({process.returncode})")
            with os.fdopen(os.open(output, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
                if os.fstat(handle.fileno()).st_size > len(data) * 8 + 4096:
                    raise ValueError("Factor output exceeds its declared size")
                values = np.load(handle, allow_pickle=False)
            if values.shape != (len(data),) or values.dtype != np.dtype("float64") or np.isinf(values).any():
                raise ValueError("Nonfinite or misaligned factor output")
        observed = data[list(spec.fields)].notna().all(axis=1)
        if spec.dependency == "recursive":
            if scoped:
                count = observed.groupby(data.instrument_id).cumsum()
            else:
                count = observed.cumsum()
            observed &= count.ge(spec.warmup)
        if scoped:
            observed &= data[MEMBER_SCOPE].eq(True)
        return data[keys].assign(value=np.where(observed, values, np.nan))

    def validate_values(self, spec, frame, *, max_missing=.30, enforce_window=False):
        result = self.compute(spec, frame)
        keys = ["date"] if spec.kind == "TIMING_DAY" else KEYS
        observed = (result.merge(frame[KEYS+[MEMBER_SCOPE]],on=KEYS,validate="one_to_one")
                    .loc[lambda x:x[MEMBER_SCOPE]] if MEMBER_SCOPE in frame else result)
        stat = coverage(observed, keys=keys)
        if observed.value.nunique() < 2 or stat["missing_fraction"] is None or stat["missing_fraction"] > max_missing:
            raise ValueError("Constant output or too many missing observations")
        days = result.date.drop_duplicates()
        if len(days) < 6:
            raise ValueError("Too few dates to check temporal stability")
        for fraction in (.40, .75):
            cut = days.iloc[int(len(days) * fraction)]
            subset = frame.loc[frame.date.le(cut)]
            expected = result.loc[result.date.le(cut), "value"]
            truncated = self.compute(spec, subset)
            if not np.allclose(truncated.value, expected,rtol=1e-9,atol=1e-12,equal_nan=True):
                raise AssertionError("Earlier outputs changed after truncation at a development cutoff")
            perturbed = frame.copy()
            for col in spec.fields:
                future = perturbed.date.gt(cut)
                if pd.api.types.is_bool_dtype(perturbed[col]):
                    perturbed.loc[future, col] = ~perturbed.loc[future, col]
                elif pd.api.types.is_numeric_dtype(perturbed[col]):
                    later = perturbed.loc[future, col]
                    changed_later = later * (2 if pd.api.types.is_integer_dtype(later.dtype) else 1.31) + 1
                    perturbed.loc[future, col] = changed_later.astype(later.dtype)
            changed = self.compute(spec, perturbed)
            if not np.allclose(changed.loc[changed.date.le(cut), "value"], expected,rtol=1e-9,atol=1e-12,equal_nan=True):
                raise AssertionError("Earlier outputs changed under a future-only perturbation")
            if spec.stock_scope == "member_panel" and MEMBER_SCOPE in subset:
                # Current nonmembers have no lawful influence on the current member cross-section.
                probe = subset.copy()
                nonmembers_today = probe.date.eq(cut) & ~probe[MEMBER_SCOPE].fillna(False)
                for field in spec.fields:
                    if pd.api.types.is_numeric_dtype(probe[field]):
                        probe.loc[nonmembers_today, field] = probe.loc[nonmembers_today, field] * 2 + 1
                altered = self.compute(spec, probe)
                today = truncated.date.eq(cut)
                try:
                    np.testing.assert_allclose(altered.loc[today, "value"], truncated.loc[today, "value"],
                                               rtol=1e-9, atol=1e-12, equal_nan=True)
                except AssertionError:
                    raise ValueError("The current member cross-section depends on a current nonmember") from None
            if (enforce_window or spec.dependency=="finite") and spec.dependency != "recursive":
                index = days.searchsorted(cut)
                if index >= spec.window:
                    window_start = days.iloc[index - spec.window + 1]
                    # Instrument workers roll over actual rows, even when an instrument
                    # has gaps in its timeline. Calendar clipping can lose legal history.
                    if spec.stock_scope == "instrument":
                        prefix = subset.sort_values(KEYS).groupby("instrument_id",sort=False).tail(spec.window)
                    else:
                        prefix = subset.loc[subset.date.ge(window_start)]
                    try:
                        limited = self.compute(spec, prefix)
                    except ValueError as exc:
                        if enforce_window:
                            raise
                        stat["window_warning"]=str(exc)
                        stat["declared_window"]=spec.window
                        continue
                    expected_last = result.loc[result.date.eq(cut), "value"]
                    try:
                        np.testing.assert_allclose(limited.loc[limited.date.eq(cut), "value"], expected_last,
                                                   rtol=1e-9, atol=1e-12, equal_nan=True)
                    except AssertionError:
                        if enforce_window:
                            raise ValueError("Actual dependency exceeds the declared window") from None
                        stat["window_warning"]="Actual dependency exceeds the declared window"
                        stat["declared_window"]=spec.window
        return result, stat
