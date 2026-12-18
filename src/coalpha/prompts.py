"""Versioned prompt assembly, quality review and output decoding."""
import json
from pathlib import Path
import re

AGENTS = (
    ("I", "market_cycle"), ("I", "volatility_regime"),
    ("II", "crash_predictor"), ("II", "tail_risk"),
    ("III", "liquidity"), ("III", "order_imbalance"), ("III", "price_volume_coherence"), ("III", "volume_structure"),
    ("IV", "daily_trend"), ("IV", "lag_response"), ("IV", "range_vol"), ("IV", "reversal"), ("IV", "vol_asymmetry"),
    ("V", "drawdown"), ("V", "fractal"), ("VI", "regime_gating"), ("VI", "stability"),
    ("VII", "bar_shape"), ("VII", "composite"), ("VII", "creative"), ("VII", "herding"),
)
STYLES = ("light", "moderate", "creative", "divergent", "concrete")
VERSION = "69387e2e227b031d7a76c1f7533a1c874efa96f1"
CONTRACT_VERSION = "slot-json-v5"
RESPONSE = """Return one JSON object with a "factors" array with one short slot_index per entry. Each proposed factor has these keys:
code (complete Python source with exactly one function of the form def name(df):; one argument,
no type annotations, no default arguments, and define lookback constants inside the function),
mechanism (formula and economic explanation),
fields (whitelist names actually used), window (largest lookback in trading sessions),
kind (STOCK_CROSS_SECTIONAL, CONDITIONAL_STOCK or TIMING_DAY), clock (close or open),
timing (optional timing classification for TIMING_DAY, otherwise null).
Follow the final task contract for actual envelope and slot indices. Use escaped newlines in code strings. No markdown.
Use only nonnegative lags, past-only transforms and the supplied fields. Preserve the input index.
Declare dependency finite or recursive. Finite window is the total lifetime in sessions.
Recursive formulas must declare warmup >= window and initialization=fixed_origin.
For stocks declare stock_scope=instrument or member_panel. Both use index (date, instrument_id).
Instrument scope counts available rows per stock including legitimate pre-membership history. Member panel
uses cs_rank, cs_mean, cs_std, cs_median, cs_sum, cs_min, cs_max, cs_count and cs_quantile, which
use only the decision day's eligible members. Raw date groups are unavailable.
Its temporal operations must chain an instrument_id group. Index-aligned Series required.
For timing use one row per date.
Do not use file I/O, network access, external state, centered windows or full-sample statistics.
"""


class Prompts:
    def __init__(self, root, fields, horizon, extra=""):
        self.folder = Path(root) / "upstream/prompts"
        self.columns = "\n".join(f"- {name}" for name in fields)
        self.defaults = {"columns_desc": self.columns, "columns_num": len(fields), "forecast_horizon": horizon}
        self.extra = extra
        self.system = self.load("shared/system_message")

    def load(self, template):
        text = (self.folder / f"{template}.md").read_text(encoding="utf-8")
        blocks = re.findall(r"`{4}text\s*\n(.*?)\n`{4}", text, flags=re.S)
        return "\n\n".join(blocks) if blocks else text

    def fill(self, text, **values):
        for key, value in (self.defaults | values).items():
            text = text.replace("{" + key + "}", str(value))
        unknown = set(re.findall(r"\{([A-Za-z_][A-Za-z_0-9]*)\}", text))
        if unknown:
            raise ValueError(f"Unresolved prompt placeholders: {sorted(unknown)}")
        return text

    @staticmethod
    def runtime_sections(text):
        sections = re.split(r"(?m)(?=^#{2,4} )", text)
        excluded = ("requirements", "output format", "please format", "code format", "pre-imported libraries", "shared blocks")
        content = "".join(section for section in sections
                          if not re.match(r"^#{2,4} (?:%s)" % "|".join(excluded), section, re.I))
        stale = ("(date, ticker)", "grouped by ticker", "time series of a single stock")
        return "\n".join(line for line in content.split("\n") if not any(token in line.casefold() for token in stale))

    def generate(self, name, count, *, guide=None, good="", bad=""):
        text = self.load(f"seven_level_agent_hierarchy/agent_{name}")
        left, right = self.split(self.runtime_sections(text))
        if good:
            good = self.fill(self.load("shared/effective_factor_analysis"), effective_CoT=good)
        if bad:
            bad = self.fill(self.load("shared/ineffective_factor_analysis"), ineffective_CoT=bad)
        blocks = (left, good, bad, guide or right, self.extra,
                  "Allowed pre-imported libraries are np, pd, math, stats and talib.", RESPONSE)
        return self.fill("\n---\n".join(block for block in blocks if block), num_per_request=count)

    @staticmethod
    def split(text):
        lines = re.split(r"(?im)(?=^#+\s*Agent-Specific Factor Design Guidance)", text, maxsplit=1)
        return lines[0], lines[1] if len(lines) > 1 else text

    def guide(self, agent, style):
        _, guidance = self.split(self.runtime_sections(self.load(f"seven_level_agent_hierarchy/agent_{agent}")))
        return self.fill(self.load("shared/guidance_paraphrase"), guidance=self.fill(guidance,num_per_request=1), rewrite_style=style)

    def evolution(self, operator, name, first, second=None, feedback=""):
        intro, _ = self.split(self.runtime_sections(self.load(f"seven_level_agent_hierarchy/agent_{name}")))
        template = "mutation_agent" if operator == "mutation" else "crossover_agent"
        return self.fill(self.runtime_sections(self.load(f"thinking_evolution/{template}")),
                         intro=self.fill(intro,num_per_request=1), num_per_request=1,
                         extra_guidance=self.extra + "\n" + feedback, original_factor_code=first,
                         parent_factor_1_code=first, parent_factor_2_code=second or "") + "\n" + RESPONSE

    def quality(self, role, code, reason="", kind=None, definition=None):
        text = self.runtime_sections(self.load(f"multi_agent_quality_checker/{role}"))
        text = text.replace("**FAIL**", "FLAG")
        text = self.fill(text, code=code, new_factor_code=code, old_code=code, error=reason, dynamic_feedback=reason)
        binding = "\nFull reviewed definition:\n" + json.dumps(definition or {"code":code},
                                                               ensure_ascii=False,sort_keys=True)
        if role in {"code_quality_agent", "judge_agent"}:
            if kind == "TIMING_DAY":
                layout = "The declared callable receives a unique date index."
            else:
                layout = ("The declared stock_scope determines whether (date, instrument_id) is the "
                          "history of one instrument or the complete keyed panel. Use cs_* only for the latter. "
                          "STOCK_CROSS_SECTIONAL describes the evaluator, which ranks instrument outputs "
                          "across each session. It does not require a cross-sectional transform in the function. "
                          "Missing values on incomplete trailing windows are expected. Check the complete definition.")
            return text + "\n" + layout + binding + "\nUse the requested slot review in the task contract."
        return (text + self.extra + binding + "\nRepair exactly one definition. Follow required_response. "
                "Return slot_index and one replacement object. No generation array.\n"
                + RESPONSE[RESPONSE.index("code (complete"):])


def parse_json(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    return json.loads(cleaned)


def candidates(text):
    value = parse_json(text)
    if isinstance(value, dict):
        value = value.get("factors", [value])
    if not isinstance(value, list) or not value:
        raise ValueError("No factor candidates were provided")
    return value
