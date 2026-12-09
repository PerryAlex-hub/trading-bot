"""How a position is closed. One policy, called by both the live tracker and
the backtester.

Built from a measurement rather than a theory. The first full backtest, 149
trades over 540 days, split like this:

    stop      48 trades   -51.01R   mean -1.063R
    target    13 trades   +31.48R   mean +2.422R
    timeout   88 trades   +29.13R   mean +0.331R

So the designed mechanic - enter on a pullback, stop at 2x ATR, take profit at
2.5R - was net **-19.53R**. The entire positive return came from trades that
touched neither level and were closed at the bar's close after five days. The
fixed target was reached 13 times in 149, under 9%.

Three conclusions follow, and this module is those three conclusions:

**1. The -1R loss is the thing to attack.** Stops cost 51R. A trade that runs
to +1R and then reverses currently gives back a full 1R; moved to breakeven it
gives back nothing. This is the single largest available improvement and it
costs nothing but some stop-outs becoming scratches.

**2. A fixed 2.5R target is the wrong shape for a trend follower.** It caps
the winners that pay for everything while doing nothing about the losers. The
timeouts prove directional drift is the edge, so the exit should ride it and
stop guessing where it ends.

**3. Time is a real exit, not a failure.** +0.331R over 88 trades is the
strategy's actual engine. It stays, as a backstop rather than an embarrassment.

**Why one function.** The live monitor held positions for 14 days while the
backtester timed them out after 5, so for weeks the measured hold was not the
hold being taken. That is this project's worst bug class and it came from one
number living in two files. Exit logic is far more than one number, so it
lives here, as a pure function over bars, and both callers pass their bars in.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from ..models import Side


class ExitReason(str, Enum):
    STOP = "stop"                  # initial protective stop
    BREAKEVEN = "breakeven"        # stop had been moved to entry
    TRAIL = "trail"                # trailing stop, in profit
    TARGET = "target"              # a target, where one is set
    TIMEOUT = "timeout"            # held to the limit, closed at the close
    AMBIGUOUS = "ambiguous"        # two levels in one bar; resolved pessimistically

    @property
    def is_loss_by_construction(self) -> bool:
        """Whether this reason can only ever close at or below entry."""
        return self in (ExitReason.STOP, ExitReason.AMBIGUOUS)


@dataclass(frozen=True)
class ExitPolicy:
    """The rules, as numbers. Priors, not fitted values.

    The breakeven and trail rules were built from the measurement above,
    tested against it, and REJECTED by it - both are off. Their thresholds
    were deliberately round and never searched for on the same trades that
    produced the finding, which is why the negative result is worth something:
    a fitted version would have looked like an improvement.

    What survived is the finding itself. The exit that works is to hold the
    direction and let the clock close it; every mechanic tried so far that
    interrupts the hold has cost money.
    """

    # OFF by default, and that is a measured decision rather than caution.
    #
    # The hypothesis was that moving the stop to entry at +1R would recover
    # much of the -51R the stops cost. It was tested on the first three
    # walk-forward windows and scored once on the held-out fourth, and it lost
    # on both: holdout expectancy went from +0.0519R to -0.0916R. The reason is
    # visible in the counts - breakeven fired once in 35 trades, because losers
    # reach the stop without ever first earning 1R, so the rule almost never
    # gets the chance to help. Stops were essentially unchanged, 10 against 11.
    #
    # Set to a finite value to re-test; a threshold under 1R is the version
    # worth trying, since that is where the losers actually turn.
    breakeven_at_r: Decimal | None = None
    # OFF by default, measured. Trailing 1R behind the best price cost 3.79R
    # on the holdout alone: it closed 6 trades at +1.062R mean that the clock
    # would have carried to +0.345R x longer holds, converting 22 timeouts
    # worth +7.59R into 17 worth +2.25R. A 1R trail is inside the ordinary
    # retracement of a 4h crypto trend, so it exits mid-move.
    trail_start_r: Decimal | None = None
    trail_distance_r: Decimal = Decimal("1.0")
    # Fallback only, in R, used when no explicit target price is supplied.
    # The live path passes the structural target from `build_setup`, which is
    # what the measured configuration used.
    target_r: Decimal | None = Decimal("2.5")
    # Bars before the position is closed at the market.
    max_hold_bars: int = 30

    @classmethod
    def from_config(cls, risk_config, *, bar_seconds: int) -> ExitPolicy:
        """Build from risk.yaml, sharing `per_trade.max_hold_hours`."""
        hours = float(
            risk_config.get("per_trade", "max_hold_hours", default=120)
        )
        exits = risk_config.get("per_trade", "exits", default={}) or {}

        def decimal_or_none(key: str, default: str | None) -> Decimal | None:
            """`null` in YAML means OFF and must survive as None.

            An `or Decimal(...)` fallback on the result silently turned every
            configured null back into its default, so risk.yaml said the trail
            was off while the policy had it on - the config lying about the
            behaviour, which is worse than the behaviour being wrong.
            """
            value = exits.get(key, default)
            return None if value is None else Decimal(str(value))

        return cls(
            breakeven_at_r=decimal_or_none("breakeven_at_r", None),
            trail_start_r=decimal_or_none("trail_start_r", None),
            trail_distance_r=decimal_or_none("trail_distance_r", "1.0")
            or Decimal("1.0"),
            target_r=decimal_or_none("target_r", "2.5"),
            max_hold_bars=max(1, round(hours * 3600 / bar_seconds)),
        )


@dataclass(frozen=True)
class Bar:
    """The minimum a bar needs to resolve an exit."""

    high: Decimal
    low: Decimal
    close: Decimal


@dataclass(frozen=True)
class ExitDecision:
    reason: ExitReason
    price: Decimal
    bars_held: int
    # The stop in force when the exit triggered, for the journal.
    stop_in_force: Decimal


def resolve_exit(
    *,
    side: Side,
    entry: Decimal,
    initial_stop: Decimal,
    bars: list[Bar],
    policy: ExitPolicy | None = None,
    target: Decimal | None = None,
) -> ExitDecision | None:
    """Walk bars from the fill and return the exit, or None if still open.

    The risk unit `R` is `|entry - initial_stop|`, fixed at entry and never
    recomputed - otherwise a trailing stop would shrink its own yardstick and
    every R figure in the journal would mean something different.

    Pessimistic within a bar, in two places that matter:

    * A bar containing both the stop in force and the target books the STOP.
      OHLC cannot order the high and the low, and resolving that in the
      trade's favour is the most common way a backtest invents an edge.
    * A stop raised by this bar's own favourable excursion is not applied
      until the NEXT bar. Otherwise a single bar could trail the stop up to
      its own high and then claim to exit there, which is a round trip no real
      order could make.
    """
    policy = policy or ExitPolicy()
    long = side is Side.LONG
    risk = abs(entry - initial_stop)
    if risk <= 0:
        return None

    stop = initial_stop
    best = entry  # best price seen since entry, in the trade's favour

    # An explicit price wins over the ratio: `build_setup` derives targets
    # from structure, and replacing that with a flat multiple of R would be a
    # strategy change smuggled in as a refactor.
    if target is None and policy.target_r is not None:
        target = (
            (entry + policy.target_r * risk) if long
            else (entry - policy.target_r * risk)
        )

    for index, bar in enumerate(bars, start=1):

        hit_stop = bar.low <= stop if long else bar.high >= stop
        hit_target = target is not None and (
            bar.high >= target if long else bar.low <= target
        )

        if hit_stop and hit_target:
            return ExitDecision(ExitReason.AMBIGUOUS, stop, index, stop)
        if hit_stop:
            reason = (
                ExitReason.STOP if stop == initial_stop
                else ExitReason.BREAKEVEN if stop == entry
                else ExitReason.TRAIL
            )
            return ExitDecision(reason, stop, index, stop)
        if hit_target:
            return ExitDecision(ExitReason.TARGET, target, index, stop)

        # Nothing triggered. Update the stop for the NEXT bar only.
        best = max(best, bar.high) if long else min(best, bar.low)
        earned = ((best - entry) if long else (entry - best)) / risk

        if policy.trail_start_r is not None and earned >= policy.trail_start_r:
            trailed = (
                best - policy.trail_distance_r * risk if long
                else best + policy.trail_distance_r * risk
            )
            # Monotonic: a stop never moves against the trade.
            stop = max(stop, trailed) if long else min(stop, trailed)
        elif policy.breakeven_at_r is not None and earned >= policy.breakeven_at_r:
            stop = max(stop, entry) if long else min(stop, entry)

        if index >= policy.max_hold_bars:
            return ExitDecision(ExitReason.TIMEOUT, bar.close, index, stop)

    return None
