"""Market structure, level clustering and pattern detection.

The swing-confirmation tests are the most important in the suite. A swing high
cannot be known until N bars after it formed, and any code that forgets this
produces a backtest that reads the future and results that are fiction.
"""

from __future__ import annotations

from tradingbot.analysis import levels as L
from tradingbot.analysis import patterns as P
from tradingbot.analysis import structure as S
from tradingbot.analysis.frame import check_health
from tradingbot.models import Side, Trend

from .conftest import make_frame, path_frame, ramp


class TestSwingCausality:
    """A swing must never be knowable before it is confirmed."""

    def test_confirmation_always_lags_formation(self) -> None:
        frame = make_frame(n=300, seed=11)
        swings = S.find_swings(frame, left=3, right=3)
        assert swings, "no swings found in 300 bars"
        assert all(swing.confirmed_index > swing.index for swing in swings)

    def test_confirmation_lag_equals_the_right_window(self) -> None:
        frame = make_frame(n=200, seed=12)
        for right in (2, 3, 5):
            swings = S.find_swings(frame, left=3, right=right)
            assert all(
                swing.confirmed_index == swing.index + right for swing in swings
            )

    def test_confirmed_swings_filters_the_future(self) -> None:
        frame = make_frame(n=300, seed=13)
        swings = S.find_swings(frame)
        as_of = 150
        visible = S.confirmed_swings(swings, as_of)
        assert all(swing.confirmed_index <= as_of for swing in visible)
        assert len(visible) < len(swings)

    def test_as_of_truncation_does_not_see_later_bars(self) -> None:
        """Structure computed at bar N must match structure on a frame cut at N.

        If these disagree, something downstream is reading beyond `as_of`.
        """
        frame = make_frame(n=300, seed=14)
        cut = 200
        truncated = S.classify_structure(frame.iloc[: cut + 1])
        in_place = S.classify_structure(frame, as_of=cut)
        assert truncated.trend == in_place.trend
        assert truncated.higher_highs == in_place.higher_highs
        assert truncated.lower_lows == in_place.lower_lows


class TestStructureClassification:
    def test_strong_uptrend_is_detected(self) -> None:
        frame = make_frame(n=300, seed=21, drift=0.012, vol=0.006)
        state = S.classify_structure(frame)
        assert state.trend.is_up
        assert state.structure_direction >= 0

    def test_strong_downtrend_is_detected(self) -> None:
        frame = make_frame(n=300, seed=22, drift=-0.012, vol=0.006)
        state = S.classify_structure(frame)
        assert state.trend.is_down

    def test_empty_frame_returns_a_neutral_state(self) -> None:
        frame = make_frame(n=300).iloc[0:0]
        state = S.classify_structure(frame)
        assert state.trend is Trend.RANGE
        assert state.swings == ()

    def test_a_parabolic_move_is_not_called_a_range(self) -> None:
        """REGRESSION: a near-vertical move produces NO fractal pivots.

        No bar in a monotonic rally has lower highs on both sides, so the
        swing sequence is empty exactly when the trend is strongest. That
        previously fell through to RANGE, which zeroed the trend contribution,
        disarmed the strong-trend blockers, and re-enabled the mean-reversion
        check that is meant to switch itself off in a trend - i.e. the bot
        would have been primed to fade a parabolic move.
        """
        frame = make_frame(n=300, seed=21, drift=0.012, vol=0.006)
        assert S.find_swings(frame) == [], "test premise broken: pivots exist here"
        state = S.classify_structure(frame)
        assert state.trend is Trend.STRONG_UP
        assert state.ema_stack == "bullish"

    def test_a_parabolic_decline_is_not_called_a_range(self) -> None:
        frame = make_frame(n=300, seed=22, drift=-0.012, vol=0.006)
        assert S.classify_structure(frame).trend is Trend.STRONG_DOWN

    def test_no_swings_and_a_mixed_stack_is_genuinely_a_range(self) -> None:
        """The fallback must not invent a direction when there is no evidence."""
        import numpy as np
        import pandas as pd

        close = np.full(100, 50.0)
        flat = pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close,
             "volume": np.ones(100)},
            index=pd.date_range("2025-01-01", periods=100, freq="4h", tz="UTC"),
        )
        assert S.classify_structure(flat).trend is Trend.RANGE

    def test_range_position_is_bounded(self) -> None:
        frame = make_frame(n=200, seed=23)
        position = S.classify_structure(frame).range_position
        assert position is None or 0.0 <= position <= 1.0


class TestLevels:
    def test_every_level_meets_the_touch_minimum(self) -> None:
        frame = make_frame(n=400, seed=31)
        level_map = L.build_levels(frame, min_touches=2)
        for level in level_map.supports + level_map.resistances:
            assert level.touches >= 2

    def test_supports_sit_below_price_and_resistances_above(self) -> None:
        frame = make_frame(n=400, seed=32)
        level_map = L.build_levels(frame)
        price = float(frame["close"].iloc[-1])
        assert all(level.price < price for level in level_map.supports)
        assert all(level.price > price for level in level_map.resistances)

    def test_nearest_level_accessors_pick_the_closest(self) -> None:
        frame = make_frame(n=400, seed=33)
        level_map = L.build_levels(frame)
        price = float(frame["close"].iloc[-1])
        support = level_map.nearest_support(price)
        if support is not None:
            assert all(
                level.price <= support.price
                for level in level_map.supports
                if level.price < price
            )

    def test_round_numbers_are_builtin_floats(self) -> None:
        """numpy scalars are not JSON-serialisable and these reach the journal."""
        frame = make_frame(n=200, seed=34)
        for value in L.build_levels(frame).round_numbers:
            assert type(value) is float

    def test_volume_profile_value_area_contains_the_poc(self) -> None:
        frame = make_frame(n=400, seed=35)
        profile = L.build_volume_profile(frame)
        assert profile is not None
        assert profile.value_area_low <= profile.poc <= profile.value_area_high


class TestChartPatterns:
    """Synthetic shapes, so a miss is a detector bug rather than noise."""

    def test_double_top(self) -> None:
        frame = path_frame(
            ramp(100, 120, 20) + ramp(120, 110, 10)
            + ramp(110, 120.2, 10) + ramp(120.2, 104, 14)
        )
        names = [p.name for p in P.detect_chart_patterns(frame)]
        assert "double_top" in names

    def test_double_bottom(self) -> None:
        frame = path_frame(
            ramp(120, 100, 20) + ramp(100, 110, 10)
            + ramp(110, 99.8, 10) + ramp(99.8, 116, 14)
        )
        patterns = P.detect_chart_patterns(frame)
        assert "double_bottom" in [p.name for p in patterns]
        found = next(p for p in patterns if p.name == "double_bottom")
        assert found.direction is P.PatternDirection.BULLISH
        assert found.target is not None and found.target > 110

    def test_head_and_shoulders(self) -> None:
        frame = path_frame(
            ramp(100, 112, 12) + ramp(112, 104, 8) + ramp(104, 124, 12)
            + ramp(124, 103, 10) + ramp(103, 113, 8) + ramp(113, 98, 12)
        )
        patterns = P.detect_chart_patterns(frame)
        assert "head_and_shoulders" in [p.name for p in patterns]
        found = next(p for p in patterns if p.name == "head_and_shoulders")
        assert found.direction is P.PatternDirection.BEARISH

    def test_inverse_head_and_shoulders(self) -> None:
        frame = path_frame(
            ramp(120, 108, 12) + ramp(108, 116, 8) + ramp(116, 96, 12)
            + ramp(96, 117, 10) + ramp(117, 107, 8) + ramp(107, 122, 12)
        )
        names = [p.name for p in P.detect_chart_patterns(frame)]
        assert "inverse_head_and_shoulders" in names

    def test_ascending_triangle(self) -> None:
        frame = path_frame(
            ramp(100, 120, 12) + ramp(120, 100, 10) + ramp(100, 119.8, 10)
            + ramp(119.8, 106, 9) + ramp(106, 120.1, 9) + ramp(120.1, 112, 8)
            + ramp(112, 134, 12)
        )
        patterns = P.detect_chart_patterns(frame)
        assert "ascending_triangle" in [p.name for p in patterns]

    def test_an_unbroken_double_top_is_not_reported(self) -> None:
        """Two peaks with no neckline break is a shape, not a signal."""
        frame = path_frame(
            ramp(100, 120, 20) + ramp(120, 112, 10) + ramp(112, 120.1, 10)
            + ramp(120.1, 118, 6)
        )
        assert "double_top" not in [p.name for p in P.detect_chart_patterns(frame)]

    def test_too_few_bars_returns_nothing_rather_than_raising(self) -> None:
        assert P.detect_chart_patterns(path_frame(ramp(100, 110, 10))) == []


class TestCandlestickPatterns:
    def test_hammer_is_detected(self) -> None:
        frame = make_frame(n=60, seed=41, vol=0.01)
        # A long lower wick with the body at the top.
        frame.iloc[-1, frame.columns.get_loc("open")] = 100.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 100.5
        frame.iloc[-1, frame.columns.get_loc("high")] = 100.7
        frame.iloc[-1, frame.columns.get_loc("low")] = 96.0
        names = [p.name for p in P.detect_candlestick_patterns(frame, lookback=1)]
        assert "hammer" in names

    def test_shooting_star_is_detected(self) -> None:
        frame = make_frame(n=60, seed=42, vol=0.01)
        frame.iloc[-1, frame.columns.get_loc("open")] = 100.0
        frame.iloc[-1, frame.columns.get_loc("close")] = 99.5
        frame.iloc[-1, frame.columns.get_loc("low")] = 99.3
        frame.iloc[-1, frame.columns.get_loc("high")] = 104.0
        names = [p.name for p in P.detect_candlestick_patterns(frame, lookback=1)]
        assert "shooting_star" in names

    def test_confidence_is_always_a_probability(self) -> None:
        frame = make_frame(n=200, seed=43)
        for pattern in P.detect_candlestick_patterns(frame, lookback=50):
            assert 0.0 <= pattern.confidence <= 1.0


class TestDivergence:
    def test_strength_is_bounded_and_serialisable(self) -> None:
        frame = make_frame(n=300, seed=51)
        for divergence in P.detect_divergence(frame):
            assert 0.0 <= divergence.strength <= 1.0
            assert type(divergence.strength) is float

    def test_short_series_returns_nothing(self) -> None:
        assert P.detect_divergence(make_frame(n=20, seed=52)) == []


class TestSeriesHealth:
    def test_a_hole_in_the_series_is_detected(self) -> None:
        """A gap makes every rolling window silently wrong."""
        frame = make_frame(n=300, seed=61)
        gapped = frame.drop(frame.index[100:112])
        health = check_health(gapped, "TEST", "4h")
        assert health.gaps >= 1
        assert health.largest_gap_bars >= 12

    def test_a_clean_series_reports_no_gaps(self) -> None:
        health = check_health(make_frame(n=300, seed=62), "TEST", "4h")
        assert health.gaps == 0

    def test_usability_requires_enough_bars(self) -> None:
        health = check_health(make_frame(n=50, seed=63), "TEST", "4h")
        assert not health.is_usable(min_bars=200)


class TestAltBreadth:
    """The project's answer to BTC dominance, computed from stored candles.

    Literal BTC.D needs market caps and is only published as a current value,
    so it could never be computed for a past bar. Breadth answers the same
    question and survives a backtest.
    """

    def _frame(self, path: list[float]):
        from .conftest import path_frame

        return path_frame(path)

    def test_counts_the_alts_beating_btc(self) -> None:
        from tradingbot.analysis.regime import alt_breadth

        btc = self._frame(ramp(100.0, 110.0, 40))      # +10%
        winner = self._frame(ramp(100.0, 130.0, 40))   # +30%
        loser = self._frame(ramp(100.0, 102.0, 40))    # +2%

        breadth = alt_breadth(
            {"WIN": winner, "LOSE": loser}, btc, lookback=30
        )
        assert breadth == 0.5

    def test_all_alts_leading_reads_as_one(self) -> None:
        from tradingbot.analysis.regime import alt_breadth

        btc = self._frame(ramp(100.0, 101.0, 40))
        alts = {
            "A": self._frame(ramp(100.0, 140.0, 40)),
            "B": self._frame(ramp(100.0, 150.0, 40)),
        }
        assert alt_breadth(alts, btc, lookback=30) == 1.0

    def test_unknown_with_fewer_than_two_comparable_alts(self) -> None:
        """A fraction over one symbol is just that symbol."""
        from tradingbot.analysis.regime import alt_breadth

        btc = self._frame(ramp(100.0, 110.0, 40))
        assert alt_breadth({"ONLY": self._frame(ramp(100.0, 120.0, 40))}, btc,
                           lookback=30) is None
        assert alt_breadth({}, btc, lookback=30) is None

    def test_unknown_when_history_is_shorter_than_the_lookback(self) -> None:
        from tradingbot.analysis.regime import alt_breadth

        btc = self._frame(ramp(100.0, 110.0, 10))
        alts = {
            "A": self._frame(ramp(100.0, 120.0, 10)),
            "B": self._frame(ramp(100.0, 90.0, 10)),
        }
        assert alt_breadth(alts, btc, lookback=30) is None


class TestSatelliteLongPermission:
    """Breadth and ETH/BTC must actually block, not merely annotate."""

    def _regime(self, **overrides):
        from tradingbot.analysis.regime import MarketRegime, RegimeState
        from tradingbot.models import Trend

        defaults = dict(
            state=RegimeState.RISK_ON,
            btc_trend=Trend.UP,
            btc_rsi=55.0,
            btc_atr_pct=2.0,
            eth_btc_trend=Trend.UP,
            btc_above_200ema=True,
            alt_breadth=0.6,
        )
        defaults.update(overrides)
        return MarketRegime(**defaults)

    def test_risk_on_with_healthy_breadth_allows_them(self) -> None:
        assert self._regime().allows_satellite_longs is True

    def test_narrow_breadth_blocks_even_in_risk_on(self) -> None:
        """BTC can trend up while capital hides in BTC."""
        assert self._regime(alt_breadth=0.1).allows_satellite_longs is False

    def test_eth_btc_collapsing_blocks_even_in_risk_on(self) -> None:
        from tradingbot.models import Trend

        assert self._regime(
            eth_btc_trend=Trend.STRONG_DOWN
        ).allows_satellite_longs is False

    def test_a_merely_weak_ratio_does_not_block(self) -> None:
        from tradingbot.models import Trend

        assert self._regime(eth_btc_trend=Trend.DOWN).allows_satellite_longs is True

    def test_risk_off_still_blocks_regardless_of_breadth(self) -> None:
        from tradingbot.analysis.regime import RegimeState

        assert self._regime(
            state=RegimeState.RISK_OFF, alt_breadth=1.0
        ).allows_satellite_longs is False

    def test_unknown_breadth_does_not_block_on_its_own(self) -> None:
        """A fresh database should not look like a BTC-only market."""
        assert self._regime(alt_breadth=None).allows_satellite_longs is True


class TestDirectionalSymmetry:
    """The engine must be able to go LONG, not only SHORT.

    Prompted by a real observation: 364 journalled signals, 108 directional,
    and every single one SHORT. That looked like a sign error or a structural
    bias in the scoring.

    It was neither. BTC fell from roughly 63,000 to 42,000 over the period
    with the regime continuously risk_off / strong_down / below the 200 EMA,
    so a system that never went long was reading the market correctly - and
    the four closed trades returned +6.34R, so it was reading it profitably.

    But "we checked once by hand" is not an answer that survives a refactor.
    These tests put synthetic trends through the real pipeline, so a future
    change that quietly makes longs unreachable fails here instead of being
    discovered after months of one-sided signals.
    """

    def _trend(self, n: int, start: float, drift: float, vol: float, seed: int):
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(seed)
        close = start * np.exp(np.cumsum(rng.normal(drift, vol, n)))
        index = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
        return pd.DataFrame(
            {
                "open": close,
                "high": close * (1 + np.abs(rng.normal(0, vol / 3, n))),
                "low": close * (1 - np.abs(rng.normal(0, vol / 3, n))),
                "close": close,
                "volume": 1000.0,
            },
            index=index,
        )

    def _analyse(self, drift: float):
        from tradingbot.analysis.pipeline import SymbolData, analyse_universe
        from tradingbot.models import Tier, Timeframe

        btc = self._trend(500, 30000, drift, 0.010, 1)
        eth = self._trend(500, 1500, drift, 0.012, 3)
        payloads = [
            SymbolData(
                symbol="BTCUSDT",
                tier=Tier.CORE,
                frames={"4h": btc, "1d": btc.iloc[::6]},
                btc_frame=btc,
                eth_frame=eth,
            )
        ]
        snapshots, _ = analyse_universe(payloads, primary=Timeframe.H4)
        return snapshots[0]

    def test_a_sustained_uptrend_produces_a_long(self) -> None:
        """The test that would have settled the question immediately."""
        snapshot = self._analyse(drift=0.004)
        assert snapshot.side is Side.LONG, (
            f"an uptrend scored {snapshot.score:+.3f} -> {snapshot.side.value}. "
            "The engine can no longer go long, which would make every future "
            "signal a short regardless of the market."
        )
        assert snapshot.score > 0

    def test_a_sustained_downtrend_produces_a_short(self) -> None:
        snapshot = self._analyse(drift=-0.004)
        assert snapshot.side is Side.SHORT
        assert snapshot.score < 0

    def test_the_regime_responds_to_direction(self) -> None:
        """Regime must be a signal, not a constant.

        If it reported the same state in both directions it would be a fixed
        thumb on the scale rather than context, and the persistent risk_off of
        late 2026 would be indistinguishable from a bug.
        """
        up = self._analyse(drift=0.004).regime
        down = self._analyse(drift=-0.004).regime
        assert up.state is not down.state
        assert up.btc_trend.is_up
        assert not down.btc_trend.is_up


class TestCorrelationDecay:
    """Repeated observations must not crowd out independent ones.

    Found by the review layer on its first live run: 5.45 of 7.17 total weight
    on a real BTCUSDT signal - 76% - was one observation. trend_alignment,
    higher_timeframe, structure and supertrend are four instruments asking
    which way one series is trending, and they cannot disagree.
    """

    def _ev(self, name, contribution, weight):
        from tradingbot.analysis.confluence import Evidence

        return Evidence(name, contribution, weight, f"{name} reason")

    def _score(self, items):
        scored = [i for i in items if i.effective_weight > 0]
        total = sum(i.effective_weight for i in scored)
        return (sum(i.weighted for i in scored) / total) if total else 0.0

    def test_the_trend_family_is_one_group(self) -> None:
        from tradingbot.analysis.confluence import CORRELATION_GROUPS

        for name in ("trend_alignment", "higher_timeframe", "structure", "supertrend"):
            assert CORRELATION_GROUPS[name] == "trend"

    def test_repeated_evidence_is_discounted_geometrically(self) -> None:
        from tradingbot.analysis.confluence import apply_correlation_decay

        items = apply_correlation_decay([
            self._ev("trend_alignment", -1.0, 1.8),
            self._ev("higher_timeframe", -1.0, 1.6),
            self._ev("structure", -0.6, 2.0),
            self._ev("supertrend", -1.0, 1.0),
        ])
        by_name = {i.name: i for i in items}
        # Ranked by the weight each would carry, strongest keeps its full prior.
        assert by_name["trend_alignment"].correlation_discount == 1.0
        assert by_name["higher_timeframe"].correlation_discount == 0.5
        assert by_name["structure"].correlation_discount == 0.25
        assert by_name["supertrend"].correlation_discount == 0.125

    def test_independent_evidence_gains_share_of_the_vote(self) -> None:
        """The actual point: let a dissenting reading be heard."""
        from tradingbot.analysis.confluence import apply_correlation_decay

        raw = [
            self._ev("trend_alignment", -1.0, 1.8),
            self._ev("higher_timeframe", -1.0, 1.6),
            self._ev("structure", -0.6, 2.0),
            self._ev("supertrend", -1.0, 1.0),
            self._ev("momentum", 0.25, 1.0),   # the lone independent voice
        ]
        before_total = sum(i.effective_weight for i in raw)
        after = apply_correlation_decay(raw)
        after_total = sum(i.effective_weight for i in after)
        momentum = next(i for i in after if i.name == "momentum")

        share_before = 1.0 / before_total
        share_after = momentum.effective_weight / after_total
        assert share_after > share_before * 1.4

    def test_a_single_member_group_is_untouched(self) -> None:
        from tradingbot.analysis.confluence import apply_correlation_decay

        items = apply_correlation_decay([
            self._ev("trend_alignment", -1.0, 1.8),
            self._ev("volume", -0.2, 0.8),
        ])
        assert all(i.correlation_discount == 1.0 for i in items)

    def test_empty_checks_are_not_discounted(self) -> None:
        """The distinction that keeps this change measurable.

        A check that found nothing reports a contribution of ~0 at full
        weight. Discounting those removes DILUTION, not duplication - a
        different intervention, which over 378 journalled signals raised
        conviction and turned 40 FLAT signals into SHORT. Isolating it cut
        that to 19.
        """
        from tradingbot.analysis.confluence import apply_correlation_decay

        items = apply_correlation_decay([
            self._ev("momentum", 0.4, 1.0),
            self._ev("mean_reversion", 0.0, 0.6),   # "unavailable"
            self._ev("divergence", 0.0, 0.9),       # "no divergence"
        ])
        by_name = {i.name: i for i in items}
        assert by_name["momentum"].correlation_discount == 1.0
        assert by_name["mean_reversion"].correlation_discount == 1.0
        assert by_name["divergence"].correlation_discount == 1.0

    def test_decay_cannot_reverse_a_direction(self) -> None:
        """Monotonic: an extra confirmation never argues the other way.

        Verified against the journal too - of 378 re-scored signals, every
        change was a FLAT boundary crossing and none flipped long to short.
        """
        from tradingbot.analysis.confluence import apply_correlation_decay

        for sign in (1.0, -1.0):
            raw = [
                self._ev("trend_alignment", sign * 1.0, 1.8),
                self._ev("higher_timeframe", sign * 1.0, 1.6),
                self._ev("supertrend", sign * 1.0, 1.0),
                self._ev("volume", sign * 0.2, 0.8),
            ]
            before = self._score(raw)
            after = self._score(apply_correlation_decay(raw))
            assert before * after > 0, "decay changed the sign of the score"

    def test_ranking_is_independent_of_call_order(self) -> None:
        """Otherwise adding a check silently re-ranks the existing ones."""
        from tradingbot.analysis.confluence import apply_correlation_decay

        items = [
            self._ev("supertrend", -1.0, 1.0),
            self._ev("trend_alignment", -1.0, 1.8),
            self._ev("higher_timeframe", -1.0, 1.6),
        ]
        forward = {i.name: i.correlation_discount
                   for i in apply_correlation_decay(items)}
        backward = {i.name: i.correlation_discount
                    for i in apply_correlation_decay(list(reversed(items)))}
        assert forward == backward


class TestRegimeAnchorIsNotScoredAgainstItself:
    """For BTC, the regime factor and the trend factor are the same series.

    Not merely correlated - identical. Group decay assumes each member carries
    some new information, so it cannot express this; the factor has to be
    dropped.
    """

    def _engine(self):
        from tradingbot.analysis.confluence import ConfluenceEngine

        return ConfluenceEngine()

    def _regime(self):
        from tradingbot.analysis.regime import MarketRegime, RegimeState

        return MarketRegime(
            state=RegimeState.RISK_OFF,
            btc_trend=Trend.STRONG_DOWN,
            btc_rsi=41.0,
            btc_atr_pct=4.6,
            eth_btc_trend=None,
            btc_above_200ema=False,
            alt_breadth=1.0,
        )

    def test_the_anchor_scores_regime_at_zero_weight(self) -> None:
        verdict = self._engine()._score_regime(
            self._regime(), False, is_regime_anchor=True
        )
        assert verdict.weight == 0.0
        assert verdict.weighted == 0.0
        # Recorded rather than dropped, so the journal shows the decision.
        assert "regime anchor" in verdict.reason

    def test_a_non_anchor_still_scores_the_regime(self) -> None:
        verdict = self._engine()._score_regime(
            self._regime(), True, is_regime_anchor=False
        )
        assert verdict.weight > 0
        assert verdict.contribution < 0  # risk_off is bearish

    def test_the_pipeline_marks_btc_as_the_anchor(self) -> None:
        """A rename of the symbol must not silently re-enable double counting."""
        import inspect

        from tradingbot.analysis import pipeline

        source = inspect.getsource(pipeline)
        assert "is_regime_anchor=" in source
        assert 'startswith("BTC")' in source
