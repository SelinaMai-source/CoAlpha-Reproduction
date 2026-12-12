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
CONTRACT_VERSION = "structured-json-v2"
RESPONSE = """Return one JSON object with a "factors" array. Each proposed factor has these keys:
code (complete Python source with exactly one function of the form def name(df):; one argument,
no type annotations, no default arguments, and define lookback constants inside the function),
mechanism (formula and economic explanation),
fields (whitelist names actually used), window (largest lookback in trading sessions),
kind (STOCK_CROSS_SECTIONAL, CONDITIONAL_STOCK or TIMING_DAY), clock (close or open),
timing (optional timing classification for TIMING_DAY, otherwise null).
Follow the final task contract for actual envelope and IDs. Use escaped newlines in code strings. No markdown.
Use only nonnegative lags, past-only transforms and the supplied fields. Preserve the input index.
For stock signals, the MultiIndex level names are date and instrument_id. Group rolling operations
by instrument_id. Cross-sectional transforms must group by date. For timing, use a unique date index.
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
        return text

    @staticmethod
    def runtime_sections(text):
        sections = re.split(r"(?m)(?=^#{2,4} )", text)
        excluded = ("requirements", "output format", "please format", "code format", "pre-imported libraries")
        return "".join(section for section in sections
                       if not re.match(r"^#{2,4} (?:%s)" % "|".join(excluded), section, re.I))

    def generate(self, name, count, *, guide=None, good="", bad=""):
        text = self.load(f"seven_level_agent_hierarchy/agent_{name}")
        left, right = self.split(text)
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
        _, guidance = self.split(self.load(f"seven_level_agent_hierarchy/agent_{agent}"))
        return self.fill(self.load("shared/guidance_paraphrase"), guidance=guidance, rewrite_style=style)

    def evolution(self, operator, name, first, second=None, feedback=""):
        intro, _ = self.split(self.load(f"seven_level_agent_hierarchy/agent_{name}"))
        template = "mutation_agent" if operator == "mutation" else "crossover_agent"
        return self.fill(self.runtime_sections(self.load(f"thinking_evolution/{template}")),
                         intro=intro, num_per_request=1,
                         extra_guidance=self.extra + "\n" + feedback, original_factor_code=first,
                         parent_factor_1_code=first, parent_factor_2_code=second or "") + "\n" + RESPONSE

    def quality(self, role, code, reason="", kind=None):
        text = self.fill(self.runtime_sections(self.load(f"multi_agent_quality_checker/{role}")), code=code,
                         new_factor_code=code, old_code=code, error=reason, dynamic_feedback=reason)
        if role in {"code_quality_agent", "judge_agent"}:
            layout = ("The function receives a frame indexed by unique date values."
                      if kind == "TIMING_DAY" else
                      "The function receives the full panel indexed by (date, instrument_id). "
                      "Time series operations must group by instrument_id and cross-sectional operations by date.")
            return (text + "\n"
                    + layout + ' Use the required identity-bound review response shown in the final task contract.')
        return text + "\n" + self.extra + "\nRepair exactly one factor.\n" + RESPONSE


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
