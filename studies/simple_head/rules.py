"""A narrow arithmetic language for auditable single-event formulas."""

import ast
from collections import Counter

from coalpha.micro_panel import require
from coalpha.parallel_checks import PanelSandbox
from studies.intraday_v2.mine import check_inputs

from .panel import FIELDS, ROOT

# Dimensions only guard addition and subtraction. Ratios may introduce units.
DIMENSIONS = {
    "prev_close": (1, -1),
    **{
        name + str(n): unit
        for n in (60, 120)
        for name, unit in (
            ("upper_", (0, 0)),
            ("premium_", (0, 0)),
            ("high_", (1, -1)),
            ("low_", (1, -1)),
            ("amount_", (1, 0)),
            ("volume_", (0, 1)),
        )
    },
    **{
        prefix + suffix: unit
        for prefix in ("up_min_", "down_min_")
        for suffix, unit in (("amount", (1, 0)), ("volume", (0, 1)))
    },
}
ALLOWED = {
    "A": {k for k in DIMENSIONS if "_min_" not in k},
    "B": {k for k in DIMENSIONS if "_min_" in k},
}
RULE = (
    "One function def factor(df), a single formula docstring, then a single return statement. "
    "Use 2 or 3 distinct raw inputs from this channel, at most 3 arithmetic operators total, "
    "at most 2 levels of binary arithmetic. Only + - * / on df['column'] Series. "
    "No numeric constants at all, no shifts, imports, assignment, function calls, positional or time indexing, "
    "clipping, powers, ranks, conditions or other operators. Combine compatible units. "
    "Prefer ratios of positive inputs or differences between comparable measurements. "
    "Give an expected_sign of 1 or -1 and justify it in economic terms."
)


def check_formula(spec, channel):
    require(set(FIELDS[channel]) == ALLOWED[channel], "Unexpected input vocabulary")
    check_inputs(spec, units=FIELDS[channel])
    tree = ast.parse(spec.code)
    require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef), RULE)
    fn = tree.body[0]
    args = fn.args
    require(
        len(fn.body) == 2
        and ast.get_docstring(fn)
        and isinstance(fn.body[1], ast.Return)
        and not fn.decorator_list
        and len(args.args) == 1
        and args.args[0].arg == "df"
        and not (
            args.defaults
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
            or args.posonlyargs
            or fn.returns
            or args.args[0].annotation
        ),
        RULE,
    )
    inputs = Counter()
    operations = Counter()

    def term(node, depth):
        if isinstance(node, ast.Subscript):
            require(
                isinstance(node.value, ast.Name)
                and node.value.id == "df"
                and isinstance(node.slice, ast.Constant)
                and node.slice.value in ALLOWED[channel],
                RULE,
            )
            key = node.slice.value
            inputs[key] += 1
            return DIMENSIONS[key]
        require(
            depth < 2
            and isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)),
            RULE,
        )
        operations[type(node.op).__name__] += 1
        left, right = term(node.left, depth + 1), term(node.right, depth + 1)
        require(ast.dump(node.left) != ast.dump(node.right), "Repeated identical subexpression")
        if isinstance(node.op, (ast.Add, ast.Sub)):
            require(left == right, "Use compatible units for a sum or difference")
            return left
        sign = -1 if isinstance(node.op, ast.Div) else 1
        return tuple(x + sign * y for x, y in zip(left, right, strict=True))

    term(fn.body[1].value, 0)
    require(
        set(inputs) == set(spec.fields)
        and 2 <= len(inputs) <= 3
        and 1 <= sum(operations.values()) <= 3,
        RULE,
    )
    return {"distinct_inputs": len(inputs), "operations": sum(operations.values())}


class LocalGate(PanelSandbox):
    def __init__(self, channel):
        super().__init__(ROOT, workers=3)
        self.channel = channel

    def validate_values(self, spec, frame, **kwargs):
        check_formula(spec, self.channel)
        kwargs["enforce_window"] = True
        return super().validate_values(spec, frame, **kwargs)
