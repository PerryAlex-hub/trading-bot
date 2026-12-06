"""The judgment layer.

The tests that matter here are the ones about what the reviewer CANNOT do. It
sits in the path of every approved trade, so the failure modes worth guarding
are: an outage silencing the bot, a malformed answer resolving as a veto, and
the layer acquiring any ability to widen risk.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from tradingbot.models import PositionSize, Side, Timeframe, TradeSetup
from tradingbot.reasoning import REVIEW_DISABLED, ReviewVerdict, SignalReviewer, Stance
from tradingbot.reasoning.reviewer import build_review_prompt


class _Block:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _Response:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.content = [_Block(text)]
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class _Client:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.messages = _Messages(response, error)


def setup_fixture() -> TradeSetup:
    return TradeSetup(
        symbol="BTCUSDT",
        side=Side.SHORT,
        entry=Decimal("60000"),
        stop=Decimal("62000"),
        targets=(Decimal("55000"),),
        timeframe=Timeframe.H4,
    )


def size_fixture() -> PositionSize:
    return PositionSize(
        symbol="BTCUSDT",
        quantity=Decimal("0.001"),
        notional=Decimal("60"),
        margin=Decimal("6"),
        leverage=Decimal("10"),
        risk_amount=Decimal("2"),
    )


def reviewer(response=None, error: Exception | None = None) -> SignalReviewer:
    return SignalReviewer(api_key="test-key", _client=_Client(response, error))


class _FakeSnapshot:
    """Only the fields the prompt builder reads."""

    def __init__(self) -> None:
        from tradingbot.analysis.regime import MarketRegime, RegimeState
        from tradingbot.models import Tier, Trend

        class Confluence:
            score = -0.38

            def top_reasons(self, count: int = 5):
                return (
                    "trend strong_down (ADX 46) (-1.80)",
                    "chart_pattern: falling_wedge (bullish, confidence 0.65) (+0.85)",
                )

        from tradingbot.analysis.snapshot import IndicatorReadings

        # The REAL dataclass, not a stand-in. An earlier fake exposed .rsi and
        # .adx, which this type does not have, so the suite passed green while
        # every live review raised AttributeError.
        indicators = IndicatorReadings(
            close=60000.0, rsi_14=48.0, adx_14=46.0, atr_pct=2.34
        )

        class Structure:
            trend = Trend.STRONG_DOWN
            range_position = 0.12

        class Levels:
            def nearest_support(self, _price):
                return None

            def nearest_resistance(self, _price):
                return None

        self.symbol = "BTCUSDT"
        self.tier = Tier.CORE
        self.timeframe = Timeframe.H4
        self.bar_time = dt.datetime(2026, 12, 6, 8, tzinfo=dt.UTC)
        self.price = 60000.0
        self.confluence = Confluence()
        self.indicators = indicators
        self.structure = Structure()
        self.levels = Levels()
        self.regime = MarketRegime(
            state=RegimeState.RISK_OFF,
            btc_trend=Trend.STRONG_DOWN,
            btc_rsi=48.0,
            btc_atr_pct=2.34,
            eth_btc_trend=None,
            btc_above_200ema=False,
            alt_breadth=1.0,
        )
        self.chart_patterns = ()
        self.candle_patterns = ()
        self.divergences = ()
        self.higher_timeframes = ()
        self.lower_timeframes = ()


def review(verdict_json: str = None, error: Exception | None = None, **kwargs):
    response = _Response(verdict_json) if verdict_json is not None else None
    return reviewer(response, error).review(
        snapshot=_FakeSnapshot(), setup=setup_fixture(), size=size_fixture(), **kwargs
    )


class TestFailsOpen:
    """Every failure must leave the deterministic decision standing.

    This project already learned the cost of the opposite: a spread check that
    vetoed on missing data silenced every signal for days whenever one venue
    endpoint was unreachable. A reviewer that can only object is safe to fail
    open, and dangerous to fail closed.
    """

    def test_no_api_key_means_no_review(self) -> None:
        verdict = SignalReviewer(api_key=None).review(
            snapshot=_FakeSnapshot(), setup=setup_fixture(), size=size_fixture()
        )
        assert verdict is REVIEW_DISABLED
        assert verdict.available is False
        assert verdict.blocks is False

    def test_a_network_error_does_not_block(self) -> None:
        verdict = review(error=RuntimeError("connection reset"))
        assert verdict.available is False
        assert verdict.blocks is False
        assert "RuntimeError" in (verdict.error or "")

    def test_a_timeout_does_not_block(self) -> None:
        verdict = review(error=TimeoutError("timed out"))
        assert verdict.blocks is False

    def test_a_refusal_is_not_an_objection(self) -> None:
        """A safety refusal says nothing about the trade."""
        response = _Response('{"stance": "veto"}', stop_reason="refusal")
        verdict = reviewer(response).review(
            snapshot=_FakeSnapshot(), setup=setup_fixture(), size=size_fixture()
        )
        assert verdict.available is False
        assert verdict.blocks is False
        assert verdict.error == "refusal"

    def test_unparseable_output_never_resolves_as_a_veto(self) -> None:
        """Otherwise a formatting change could quietly stop the bot trading."""
        for text in ("not json at all", "{}", '{"stance": "maybe"}', ""):
            verdict = review(text)
            assert verdict.blocks is False, f"{text!r} resolved as blocking"
            assert verdict.available is False


class TestVerdicts:
    def test_a_veto_blocks(self) -> None:
        verdict = review(
            '{"stance": "veto", "rationale": "stop sits inside an obvious level",'
            ' "concerns": ["stop 0.3 ATR from 4-touch resistance"], "confidence": 0.8}'
        )
        assert verdict.stance is Stance.VETO
        assert verdict.blocks is True
        assert verdict.concerns == ("stop 0.3 ATR from 4-touch resistance",)
        assert verdict.confidence == 0.8

    def test_a_flag_does_not_block(self) -> None:
        verdict = review(
            '{"stance": "flag", "rationale": "bullish pattern against the short",'
            ' "concerns": ["falling wedge at 0.65 confidence"], "confidence": 0.5}'
        )
        assert verdict.stance is Stance.FLAG
        assert verdict.blocks is False
        assert verdict.concerns

    def test_concurring_adds_nothing(self) -> None:
        verdict = review(
            '{"stance": "concur", "rationale": "consistent", "concerns": [],'
            ' "confidence": 0.7}'
        )
        assert verdict.blocks is False
        assert verdict.concerns == ()

    def test_concerns_are_capped(self) -> None:
        """A reviewer cannot bury the ticket in prose."""
        many = ", ".join(f'"concern {i}"' for i in range(20))
        verdict = review(
            '{"stance": "flag", "rationale": "x", "concerns": [' + many + '],'
            ' "confidence": 0.5}'
        )
        assert len(verdict.concerns) <= 6

    def test_the_model_is_recorded_on_the_verdict(self) -> None:
        """The journal is meaningless if the reviewer's identity is unknown."""
        verdict = review('{"stance": "concur", "rationale": "ok", "concerns": [], "confidence": 1}')
        assert verdict.model == "claude-opus-5-5"


class TestStanceCannotWidenRisk:
    def test_no_stance_permits_more_than_proceeding(self) -> None:
        """The structural guarantee: three values, none of them raise risk."""
        assert {s.value for s in Stance} == {"concur", "flag", "veto"}
        assert [s.blocks for s in Stance] == [False, False, True]

    def test_the_verdict_carries_no_setup_or_size_fields(self) -> None:
        """A verdict that cannot express a price cannot move a stop."""
        fields = set(ReviewVerdict.__dataclass_fields__)
        forbidden = {"entry", "stop", "target", "targets", "quantity",
                     "size", "notional", "leverage", "risk_amount"}
        assert not (fields & forbidden)


class TestPrompt:
    def _prompt(self, **kwargs) -> str:
        return build_review_prompt(
            snapshot=_FakeSnapshot(), setup=setup_fixture(), size=size_fixture(), **kwargs
        )

    def test_states_the_setup_and_the_factors(self) -> None:
        prompt = self._prompt()
        assert "BTCUSDT" in prompt
        assert "PROPOSED SHORT" in prompt
        assert "60000" in prompt
        assert "trend strong_down" in prompt
        assert "falling_wedge" in prompt

    def test_reports_stop_and_target_as_distances(self) -> None:
        """Absolute prices alone make a bad stop hard to notice."""
        prompt = self._prompt()
        assert "+3.33%" in prompt   # stop 62000 against entry 60000
        assert "-8.33%" in prompt   # target 55000
        assert "2.50R" in prompt

    def test_carries_the_gate_warnings_through(self) -> None:
        prompt = self._prompt(gate_warnings=("spread unverified",))
        assert "spread unverified" in prompt

    def test_never_includes_raw_candles(self) -> None:
        """The reviewer judges stated facts; it does not forecast a series."""
        prompt = self._prompt()
        for forbidden in ("ohlc", "open,high", "candles", "volume,"):
            assert forbidden not in prompt.lower()

    def test_asks_for_a_default_of_concur(self) -> None:
        from tradingbot.reasoning.reviewer import SYSTEM_PROMPT

        assert "Default to concur" in SYSTEM_PROMPT
        assert "must not try to forecast price" in SYSTEM_PROMPT


class TestRequestShape:
    def test_uses_the_current_model_and_structured_output(self) -> None:
        instance = reviewer(
            _Response('{"stance":"concur","rationale":"ok","concerns":[],"confidence":1}')
        )
        instance.review(
            snapshot=_FakeSnapshot(), setup=setup_fixture(), size=size_fixture()
        )
        call = instance._client.messages.calls[0]
        assert call["model"] == "claude-opus-5-5"
        # Structured output rather than forced tool use, which this model
        # family rejects with a 400.
        assert call["output_config"]["format"]["type"] == "json_schema"
        assert call["output_config"]["effort"] == "medium"
        assert "tool_choice" not in call
        assert "thinking" not in call  # always on for this family; effort is the control

    @pytest.mark.parametrize("disabled_setting", [False])
    def test_review_setup_is_inert_when_reasoning_is_off(self, disabled_setting) -> None:
        from tradingbot.reasoning import review_setup
        from tradingbot.settings import Settings

        settings = Settings(reasoning_enabled=disabled_setting)
        verdict = review_setup(
            snapshot=_FakeSnapshot(),
            setup=setup_fixture(),
            size=size_fixture(),
            settings=settings,
        )
        assert verdict is REVIEW_DISABLED


class TestPromptAgainstRealTypes:
    """Build the prompt from the real dataclasses.

    The bug this class exists for: the prompt read `indicators.rsi`, the real
    IndicatorReadings exposes `rsi_14`, and the fake in the tests above had
    `.rsi`. So the suite was green while every live review raised
    AttributeError - and because the prompt was built outside the try block,
    that failure took the whole review down instead of degrading to "no
    review". A fake that is more convenient than the real type is not a test.
    """

    def test_real_indicator_readings_render(self) -> None:
        from tradingbot.analysis.snapshot import IndicatorReadings

        snapshot = _FakeSnapshot()
        snapshot.indicators = IndicatorReadings(
            close=60000.0, rsi_14=41.0, adx_14=53.0, atr_pct=4.61
        )
        prompt = build_review_prompt(
            snapshot=snapshot, setup=setup_fixture(), size=size_fixture()
        )
        assert "RSI 41.0" in prompt
        assert "ADX 53.0" in prompt
        assert "ATR 4.6%" in prompt
        assert "RSI n/a" not in prompt

    def test_missing_indicators_degrade_to_n_a(self) -> None:
        """A short series genuinely has no ADX; that must not raise."""
        from tradingbot.analysis.snapshot import IndicatorReadings

        snapshot = _FakeSnapshot()
        snapshot.indicators = IndicatorReadings(close=60000.0)
        prompt = build_review_prompt(
            snapshot=snapshot, setup=setup_fixture(), size=size_fixture()
        )
        assert "RSI n/a" in prompt

    def test_a_renamed_indicator_field_degrades_to_n_a(self) -> None:
        """Two layers of defence, and this is the first.

        `_read` tries the known names and falls back to None, so a rename
        shows up as one "n/a" in the prompt rather than as a failed review.
        """

        class Hostile:
            def __getattr__(self, name):
                raise AttributeError(name)

        snapshot = _FakeSnapshot()
        snapshot.indicators = Hostile()
        verdict = reviewer(
            _Response('{"stance":"concur","rationale":"ok","concerns":[],"confidence":1}')
        ).review(snapshot=snapshot, setup=setup_fixture(), size=size_fixture())

        assert verdict.available is True
        assert verdict.stance is Stance.CONCUR

    def test_an_unguarded_raise_is_caught_rather_than_escaping(self) -> None:
        """The second layer: the prompt is built inside the try.

        It reads a dozen attributes off three objects, so it is exactly the
        code that breaks after a refactor. Built outside the try - as it
        originally was - one AttributeError failed every approved signal.
        """

        class Exploding:
            def top_reasons(self, count: int = 5):
                raise RuntimeError("confluence shape changed")

            score = -0.4

        snapshot = _FakeSnapshot()
        snapshot.confluence = Exploding()
        verdict = reviewer(
            _Response('{"stance":"concur","rationale":"ok","concerns":[],"confidence":1}')
        ).review(snapshot=snapshot, setup=setup_fixture(), size=size_fixture())

        assert verdict.available is False
        assert verdict.blocks is False
        assert "RuntimeError" in (verdict.error or "")
