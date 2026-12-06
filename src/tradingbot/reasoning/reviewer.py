"""Claude reviews a proposal the deterministic gate has already approved.

Design rules, in the order they matter.

**The reviewer sees the snapshot, never the candles.** It is handed the already
computed indicators, structure, levels, regime and factor weights - the same
`FeatureSnapshot` the rest of the decision path uses. It is never given raw
OHLCV and never asked where price is going. Asking a language model to
forecast a series is the one job it is worst at; asking it whether a set of
stated facts actually supports a stated conclusion is the job it is good at.

**It can only object.** `Stance` has three values and none of them widen risk.
The caller rejects on `VETO`, attaches warnings on `FLAG`, and does nothing on
`CONCUR`. See the package docstring for why this is enforced by shape rather
than by instruction.

**It fails open, to the deterministic decision.** No key, no network, a
timeout, a refusal, a malformed answer: every one of those returns
`REVIEW_DISABLED` and the trade proceeds on the rules alone. That is the safe
direction here precisely because the reviewer can only veto - failing closed
would mean one API outage silences the bot, which this project has already
learned the hard way from a spread check that vetoed on missing data.

**Every verdict is journalled, including the ones that changed nothing.** The
question this layer exists to answer is whether its objections improve
expectancy, and that cannot be answered from the vetoes alone.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from ..analysis.snapshot import FeatureSnapshot
    from ..models import PositionSize, TradeSetup

log = logging.getLogger(__name__)

# How long a scheduled run will wait. The analysis job has a 15 minute job
# timeout and several symbols to get through, so a slow review must not be
# allowed to eat the budget: it is better to ship the deterministic signal.
REQUEST_TIMEOUT_SECONDS = 45.0


class Stance(str, Enum):
    CONCUR = "concur"   # the rules and the reviewer agree; nothing changes
    FLAG = "flag"       # proceed, but these concerns go on the ticket
    VETO = "veto"       # do not take this trade

    @property
    def blocks(self) -> bool:
        return self is Stance.VETO


@dataclass(frozen=True)
class ReviewVerdict:
    """What the reviewer concluded. Inert by construction.

    `available` is False when no review happened at all - which is different
    from a review that concurred, and the journal needs to tell them apart or
    an outage will read as agreement.
    """

    stance: Stance
    rationale: str = ""
    concerns: tuple[str, ...] = ()
    confidence: float | None = None
    available: bool = True
    model: str | None = None
    error: str | None = None

    @property
    def blocks(self) -> bool:
        return self.available and self.stance.blocks

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "stance": self.stance.value,
            "rationale": self.rationale,
            "concerns": list(self.concerns),
            "confidence": self.confidence,
            "model": self.model,
            "error": self.error,
        }


REVIEW_DISABLED = ReviewVerdict(
    stance=Stance.CONCUR,
    rationale="no review performed",
    available=False,
)


SYSTEM_PROMPT = """\
You are the risk reviewer for a crypto futures signal bot. A deterministic \
engine has already scored the market, built a trade setup and passed it \
through a rules-based risk gate. Your job is to look for what rules cannot \
see, and you may only object.

What you are given is already computed: indicator readings, market structure, \
support and resistance, the regime, and every scored factor with its weight. \
You are NOT given price history, and you must not try to forecast price. Do \
not reason about where the market will go.

Judge one thing: do the stated facts actually support this trade, as specified?

Things worth objecting to:
- Factors that contradict the direction, especially a high-confidence pattern \
pointing the other way.
- A stop placed where it will obviously be taken out - just inside an \
obvious level, or so wide the reward is implausible.
- A target that requires a move the stated structure gives no reason to expect.
- Internal inconsistency: the score's reasons disagreeing with the setup, or a \
regime reading that contradicts the symbol's own trend.
- Evidence that is really one thing counted several times, inflating the score.

Not worth objecting to:
- The trade being risky. All of them are.
- Disagreeing with the strategy's premise. Trend following is the premise.
- Anything requiring a market view you were not given the data for.

Default to concur. A reviewer that objects to most trades is useless, because \
it is indistinguishable from turning the bot off. Veto only when the proposal \
is internally incoherent or the stop or target is clearly wrong. Flag when \
something deserves attention but the trade is still reasonable.\
"""

_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "stance": {
                "type": "string",
                "enum": ["concur", "flag", "veto"],
                "description": "concur: take it. flag: take it, with concerns. veto: do not take it.",
            },
            "rationale": {
                "type": "string",
                "description": "One sentence. State the reason, not a summary of the setup.",
            },
            "concerns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific, checkable objections. Empty when concurring.",
            },
            "confidence": {
                "type": "number",
                "description": "0 to 1, how firmly you hold this stance.",
            },
        },
        "required": ["stance", "rationale", "concerns", "confidence"],
        "additionalProperties": False,
    },
}


@dataclass
class SignalReviewer:
    """Wraps one Messages API call. Holds no state between reviews."""

    api_key: str | None
    model: str = "claude-opus-5-5"
    max_tokens: int = 4096
    timeout: float = REQUEST_TIMEOUT_SECONDS
    _client: Any = field(default=None, repr=False)

    @classmethod
    def from_settings(cls, settings: Any = None) -> SignalReviewer:
        if settings is None:
            from ..settings import get_settings

            settings = get_settings()
        key = settings.anthropic_api_key
        return cls(
            api_key=key.get_secret_value() if key else None,
            model=settings.anthropic_model,
            max_tokens=settings.anthropic_max_tokens,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _anthropic(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(
                api_key=self.api_key, timeout=self.timeout, max_retries=1
            )
        return self._client

    def review(
        self,
        *,
        snapshot: FeatureSnapshot,
        setup: TradeSetup,
        size: PositionSize | None,
        gate_warnings: tuple[str, ...] = (),
    ) -> ReviewVerdict:
        """Review one approved proposal. Never raises."""
        if not self.enabled:
            return REVIEW_DISABLED

        try:
            prompt = build_review_prompt(
                snapshot=snapshot, setup=setup, size=size, gate_warnings=gate_warnings
            )
            response = self._anthropic().messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                # Thinking is always on for this model family and depth is set
                # by effort. `medium` is the default here and the right level:
                # the hard arithmetic is already done, what remains is a
                # judgement over a page of stated facts.
                output_config={"effort": "medium", "format": _RESPONSE_SCHEMA},
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:  # noqa: BLE001 - a scheduled run must not die here
            log.warning("Signal review failed for %s: %s", setup.symbol, exc)
            return ReviewVerdict(
                stance=Stance.CONCUR,
                rationale="review unavailable",
                available=False,
                model=self.model,
                error=f"{type(exc).__name__}: {exc}"[:300],
            )

        # A refusal is not an objection to the trade - it means no review
        # happened, so the deterministic decision stands unchanged.
        if getattr(response, "stop_reason", None) == "refusal":
            log.warning("Signal review refused for %s", setup.symbol)
            return ReviewVerdict(
                stance=Stance.CONCUR,
                rationale="review refused",
                available=False,
                model=self.model,
                error="refusal",
            )

        return _parse_verdict(response, model=self.model)


def _parse_verdict(response: Any, *, model: str) -> ReviewVerdict:
    """Read the structured answer, treating anything unexpected as no review."""
    text = "".join(
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text"
    ).strip()

    if not text:
        return ReviewVerdict(
            stance=Stance.CONCUR, rationale="empty review", available=False,
            model=model, error="empty response",
        )

    try:
        payload = json.loads(text)
        stance = Stance(str(payload["stance"]).lower())
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        # Never guess a stance from prose. An unreadable answer must not be
        # allowed to resolve as a veto, which would let a formatting change
        # quietly stop the bot trading.
        log.warning("Could not parse review verdict: %s", exc)
        return ReviewVerdict(
            stance=Stance.CONCUR, rationale="unparseable review", available=False,
            model=model, error=f"{type(exc).__name__}: {exc}"[:200],
        )

    concerns = payload.get("concerns") or []
    confidence = payload.get("confidence")
    return ReviewVerdict(
        stance=stance,
        rationale=str(payload.get("rationale", ""))[:500],
        concerns=tuple(str(item)[:300] for item in concerns if str(item).strip())[:6],
        confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
        model=model,
    )


def build_review_prompt(
    *,
    snapshot: FeatureSnapshot,
    setup: TradeSetup,
    size: PositionSize | None,
    gate_warnings: tuple[str, ...] = (),
) -> str:
    """Render the proposal as facts.

    Kept as a free function so a test can assert what the model is told
    without an API key, and so the exact text is reviewable in a diff. Every
    number here was computed deterministically upstream.
    """
    confluence = snapshot.confluence
    indicators = snapshot.indicators
    regime = snapshot.regime

    def pct(value: Decimal) -> str:
        if setup.entry == 0:
            return "n/a"
        return f"{(value - setup.entry) / setup.entry * 100:+.2f}%"

    lines = [
        f"SYMBOL {setup.symbol} ({snapshot.tier.value} tier), {setup.timeframe.value} bar "
        f"{snapshot.bar_time:%Y-%m-%d %H:%M} UTC",
        f"PROPOSED {setup.side.value.upper()}  score {confluence.score:+.3f}",
        "",
        "SETUP",
        f"  entry   {setup.entry}",
        f"  stop    {setup.stop}  ({pct(setup.stop)})",
    ]
    for index, target in enumerate(setup.targets, start=1):
        lines.append(
            f"  target{index} {target}  ({pct(target)}, {setup.risk_reward(target):.2f}R)"
        )
    if size is not None and size.viable:
        lines.append(
            f"  size    {size.quantity} units, {size.notional:.4f} USDT at {size.leverage}x, "
            f"risking {size.risk_amount:.4f} USDT"
        )

    lines += [
        "",
        "SCORED FACTORS (contribution x weight, signed: positive is bullish)",
    ]
    lines += [f"  {reason}" for reason in confluence.top_reasons(10)]

    lines += [
        "",
        "INDICATORS",
        f"  RSI {_fmt(_read(indicators, 'rsi_14', 'rsi'))} | "
        f"ADX {_fmt(_read(indicators, 'adx_14', 'adx'))} | "
        f"ATR {_fmt(_read(indicators, 'atr_pct'))}%",
        "",
        "STRUCTURE",
        f"  trend {snapshot.structure.trend.value}",
        f"  range position {_fmt(snapshot.structure.range_position)}",
        "",
        "REGIME",
        f"  {regime.state.value}, BTC {regime.btc_trend.value}, "
        f"above 200 EMA: {regime.btc_above_200ema}, alt breadth {regime.alt_breadth}",
    ]

    support = snapshot.levels.nearest_support(snapshot.price)
    resistance = snapshot.levels.nearest_resistance(snapshot.price)
    lines += [
        "",
        "LEVELS",
        f"  nearest support    {_level(support)}",
        f"  nearest resistance {_level(resistance)}",
    ]

    patterns = [*snapshot.chart_patterns, *snapshot.candle_patterns]
    if patterns:
        lines += ["", "PATTERNS"]
        lines += [
            f"  {p.name} ({'bullish' if p.bullish else 'bearish'}, "
            f"confidence {p.confidence:.2f})"
            for p in patterns[:5]
        ]

    if snapshot.higher_timeframes:
        lines += ["", "HIGHER TIMEFRAMES"]
        lines += [
            f"  {view.timeframe}: {view.trend.value}"
            for view in snapshot.higher_timeframes
        ]

    if gate_warnings:
        lines += ["", "RISK GATE WARNINGS (already attached to this signal)"]
        lines += [f"  {warning}" for warning in gate_warnings[:6]]

    lines += [
        "",
        "Do the stated facts support this trade as specified? Answer with the "
        "schema. Default to concur.",
    ]
    return "\n".join(lines)


def _read(source: Any, *names: str) -> float | None:
    """First attribute that exists, or None.

    Indicator fields are suffixed with their period (`rsi_14`, `adx_14`), and
    reading `rsi` instead raised an AttributeError that took the entire review
    down - every approved signal failing, because the prompt was built before
    the try block. The names are listed explicitly rather than guessed so a
    rename shows up as "n/a" in one line of a prompt instead of as an outage.
    """
    for name in names:
        value = getattr(source, name, None)
        if value is not None:
            return value
    return None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _level(level: Any) -> str:
    if level is None:
        return "none found"
    touches = getattr(level, "touches", None)
    return f"{level.price:.6g}" + (f" ({touches} touches)" if touches else "")


def review_setup(
    *,
    snapshot: FeatureSnapshot,
    setup: TradeSetup,
    size: PositionSize | None,
    gate_warnings: tuple[str, ...] = (),
    settings: Any = None,
) -> ReviewVerdict:
    """Convenience wrapper for the analysis cycle. Never raises."""
    if settings is None:
        from ..settings import get_settings

        settings = get_settings()
    if not settings.reasoning_enabled:
        return REVIEW_DISABLED
    try:
        reviewer = SignalReviewer.from_settings(settings)
    except Exception as exc:  # noqa: BLE001 - configuration must not kill a run
        log.warning("Could not build the signal reviewer: %s", exc)
        return REVIEW_DISABLED
    return reviewer.review(
        snapshot=snapshot, setup=setup, size=size, gate_warnings=gate_warnings
    )
