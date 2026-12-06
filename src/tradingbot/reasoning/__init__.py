"""The judgment layer: Claude as a reviewer of finished proposals.

**It can only object.** The reviewer runs after the deterministic gate has
already approved a trade, and the only thing the caller does with its answer is
reject the trade or attach warnings to it. There is no code path by which it
can create a signal, move an entry, widen a stop, raise a target or increase a
position. That is a structural property, not a prompt instruction - a model
asked nicely not to do something will eventually do it, whereas a function that
returns a verdict object cannot reach the sizing logic at all.

This arrangement is also the only one that can be measured. The deterministic
engine's record exists already, so every review is a labelled experiment: did
the vetoes it added improve expectancy, or did they just remove trades? A
reasoning layer that generated its own signals would have no baseline to be
compared against, and "the AI helps" would stay an article of faith.
"""

from .reviewer import (
    REVIEW_DISABLED,
    ReviewVerdict,
    SignalReviewer,
    Stance,
    review_setup,
)

__all__ = [
    "REVIEW_DISABLED",
    "ReviewVerdict",
    "SignalReviewer",
    "Stance",
    "review_setup",
]
