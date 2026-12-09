"""The exit policy.

These tests are the specification. The policy was built from a measured
failure - a designed mechanic worth -19.53R against timeouts worth +29.13R -
so each test states which part of that it encodes.
"""

from __future__ import annotations

from decimal import Decimal

from tradingbot.models import Side
from tradingbot.strategy.exits import (
    Bar,
    ExitPolicy,
    ExitReason,
    resolve_exit,
)


def bar(high, low, close=None) -> Bar:
    return Bar(Decimal(str(high)), Decimal(str(low)),
               Decimal(str(close if close is not None else low)))


# The breakeven and trail rules are OFF in the shipped config - measured
# worse on both halves of a train/holdout split. They remain implemented and
# tested, because the finding was about these thresholds on this data, not
# about the mechanics being unsound, and a threshold below 1R is the next
# version worth testing.
ACTIVE = ExitPolicy(
    breakeven_at_r=Decimal("1.0"),
    trail_start_r=Decimal("1.5"),
    trail_distance_r=Decimal("1.0"),
    target_r=None,
)


def long_exit(bars, policy=None, entry="100", stop="98"):
    return resolve_exit(
        side=Side.LONG, entry=Decimal(entry), initial_stop=Decimal(stop),
        bars=bars, policy=policy or ACTIVE,
    )


def short_exit(bars, policy=None, entry="100", stop="102"):
    return resolve_exit(
        side=Side.SHORT, entry=Decimal(entry), initial_stop=Decimal(stop),
        bars=bars, policy=policy or ACTIVE,
    )


class TestInitialStop:
    """The protective stop still exists. Nothing here removes it."""

    def test_the_stop_closes_the_trade(self) -> None:
        decision = long_exit([bar(101, 97.5)])
        assert decision is not None
        assert decision.reason is ExitReason.STOP
        assert decision.price == Decimal("98")

    def test_a_short_stops_above(self) -> None:
        decision = short_exit([bar(102.5, 99)])
        assert decision is not None
        assert decision.reason is ExitReason.STOP

    def test_still_open_returns_none(self) -> None:
        assert long_exit([bar(100.5, 99.5)]) is None

    def test_a_zero_width_stop_is_refused(self) -> None:
        """R is undefined, so no exit can be computed from it."""
        assert resolve_exit(
            side=Side.LONG, entry=Decimal("100"), initial_stop=Decimal("100"),
            bars=[bar(105, 95)],
        ) is None


class TestBreakeven:
    """Conclusion 1: the -1R loss is the largest available improvement.

    48 stops cost -51.01R. A trade that earns 1R and then reverses gives all
    of it back; moved to entry it gives back nothing.
    """

    def test_a_reversal_after_1r_scratches_instead_of_losing(self) -> None:
        decision = long_exit([
            bar(102.5, 100),   # +1.25R at the high, so the stop moves to entry
            bar(100.5, 97),    # would have been a full -1R before
        ])
        assert decision is not None
        assert decision.reason is ExitReason.BREAKEVEN
        assert decision.price == Decimal("100")   # entry, not 98

    def test_the_stop_does_not_move_before_1r(self) -> None:
        decision = long_exit([
            bar(101.5, 100),   # only +0.75R
            bar(100.5, 97),
        ])
        assert decision is not None
        assert decision.reason is ExitReason.STOP
        assert decision.price == Decimal("98")

    def test_a_short_moves_to_entry_too(self) -> None:
        decision = short_exit([
            bar(100, 97.5),    # +1.25R
            bar(103, 99.5),
        ])
        assert decision is not None
        assert decision.reason is ExitReason.BREAKEVEN
        assert decision.price == Decimal("100")


class TestTrailing:
    """Conclusion 2: a fixed 2.5R target is the wrong shape.

    It was reached 13 times in 149 while capping the winners that paid for
    everything. The trail rides the drift the timeouts proved is the edge.
    """

    def test_the_trail_follows_the_best_price(self) -> None:
        decision = long_exit([
            bar(104, 100),     # +2R: trailing starts, stop -> 104 - 1R = 102
            bar(104.5, 101.5), # clips the trail
        ])
        assert decision is not None
        assert decision.reason is ExitReason.TRAIL
        assert decision.price == Decimal("102")

    def test_a_bigger_run_banks_more_than_the_old_target_would(self) -> None:
        """The whole point: 2.5R was a ceiling, this is not."""
        decision = long_exit([
            bar(104, 100),
            bar(108, 103),     # +4R, trail -> 106
            bar(107, 105),     # clipped at 106
        ])
        assert decision is not None
        assert decision.reason is ExitReason.TRAIL
        assert decision.price == Decimal("106")
        earned = (decision.price - Decimal("100")) / Decimal("2")
        assert earned == Decimal("3")   # banked 3R where the old cap gave 2.5R

    def test_the_stop_never_moves_against_the_trade(self) -> None:
        decision = long_exit([
            bar(108, 100),     # trail -> 106
            bar(106.5, 106.2), # pulls back but does not clip
            bar(107, 105.9),   # clipped at 106, not at a lower trail
        ])
        assert decision is not None
        assert decision.price == Decimal("106")

    def test_a_short_trails_downward(self) -> None:
        decision = short_exit([
            bar(100, 96),      # +2R, trail -> 96 + 1R = 98
            bar(98.5, 97),     # clipped
        ])
        assert decision is not None
        assert decision.reason is ExitReason.TRAIL
        assert decision.price == Decimal("98")


class TestPessimism:
    """Two places where the honest reading costs the trade money."""

    def test_both_levels_in_one_bar_books_the_stop(self) -> None:
        policy = ExitPolicy(target_r=Decimal("2.0"))
        decision = long_exit([bar(105, 97)], policy)
        assert decision is not None
        assert decision.reason is ExitReason.AMBIGUOUS
        assert decision.price == Decimal("98")

    def test_a_stop_raised_by_this_bar_applies_only_next_bar(self) -> None:
        """Otherwise one bar trails to its own high and exits there.

        A round trip no real order could make, and it would manufacture
        profit out of every wide bar.
        """
        decision = long_exit([bar(110, 99.5)])   # +5R high, then back near entry
        assert decision is None, "exited on a stop this same bar had just moved"


class TestTimeout:
    """Conclusion 3: time is the engine, not a failure.

    +29.13R across 88 trades at +0.331R each was the strategy's entire
    positive return.
    """

    def test_it_closes_at_the_close(self) -> None:
        policy = ExitPolicy(max_hold_bars=3)
        decision = long_exit([bar(100.5, 99.5, 100.2)] * 5, policy)
        assert decision is not None
        assert decision.reason is ExitReason.TIMEOUT
        assert decision.price == Decimal("100.2")
        assert decision.bars_held == 3

    def test_the_hold_comes_from_config(self) -> None:
        from tradingbot.config import load_risk
        from tradingbot.models import Timeframe

        policy = ExitPolicy.from_config(load_risk(), bar_seconds=Timeframe.H4.seconds)
        assert policy.max_hold_bars == 30   # 120 hours of 4h bars


class TestShippedDefaultsMatchTheMeasurement:
    """The defaults are a measured result and must not drift back.

    Breakeven and trailing both lost on train AND holdout: holdout expectancy
    +0.0519R -> -0.0916R. Turning either back on by default would silently
    re-apply a rejected hypothesis.
    """

    def test_breakeven_and_trail_are_off_by_default(self) -> None:
        policy = ExitPolicy()
        assert policy.breakeven_at_r is None
        assert policy.trail_start_r is None

    def test_the_config_agrees_with_the_defaults(self) -> None:
        """risk.yaml saying `null` while the policy ran the rule anyway was a
        real bug: an `or` fallback turned every configured null back on."""
        from tradingbot.config import load_risk
        from tradingbot.models import Timeframe

        policy = ExitPolicy.from_config(load_risk(), bar_seconds=Timeframe.H4.seconds)
        assert policy.breakeven_at_r is None
        assert policy.trail_start_r is None
        assert policy.target_r == Decimal("2.5")

    def test_an_explicit_target_price_beats_the_ratio(self) -> None:
        """The live path passes build_setup's structural target, and swapping
        that for a flat multiple of R would be a strategy change."""
        decision = resolve_exit(
            side=Side.LONG, entry=Decimal("100"), initial_stop=Decimal("98"),
            bars=[bar(103.5, 100)],
            policy=ExitPolicy(target_r=Decimal("10")),  # ignored
            target=Decimal("103"),
        )
        assert decision is not None
        assert decision.reason is ExitReason.TARGET
        assert decision.price == Decimal("103")

    def test_no_target_when_the_policy_disables_it(self) -> None:
        assert ACTIVE.target_r is None

    def test_a_target_still_works_when_set(self) -> None:
        policy = ExitPolicy(target_r=Decimal("2.0"))
        decision = long_exit([bar(104.5, 100)], policy)
        assert decision is not None
        assert decision.reason is ExitReason.TARGET
        assert decision.price == Decimal("104")

    def test_without_a_target_a_runner_keeps_running(self) -> None:
        """A 2.5R move no longer ends the trade."""
        decision = long_exit([bar(105.5, 100)])
        assert decision is None


class TestRiskUnitIsFixedAtEntry:
    def test_the_trail_does_not_shrink_its_own_yardstick(self) -> None:
        """If R were recomputed from the live stop it would collapse, and
        every R figure in the journal would mean something different."""
        decision = long_exit([
            bar(104, 100),     # trail -> 102, so the live stop is 2 from entry
            bar(109, 103),     # +4.5R measured on the ORIGINAL 2-wide risk
            bar(108, 106.5),   # trail from 109 -> 107
        ])
        assert decision is not None
        assert decision.price == Decimal("107")
