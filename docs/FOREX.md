# Forex and commodities: what they would actually take

## Measured, not assumed

Candles come from Binance. Asked whether Binance can serve forex, on
2026-12-06:

| Symbol | 24h volume | Trades | Verdict |
|---|---|---|---|
| GBPUSDT | **$0.0M** | **1** | unusable |
| EURUSDT | $8.1M | 24,032 | below the 15M floor |
| XAUTUSDT (gold proxy) | $12.1M | 48,034 | below the 15M floor, closest to usable |

One trade in twenty-four hours. GBP/USD technically lists on Binance and is
not a market. **Binance is not a forex venue**, and no amount of work on this
side of the code changes that. There is no oil pair at all.

So forex and oil are a data-provider decision, not a coding task.

## What it would require

Three separate pieces, in this order:

**1. A data provider.** Candidates, from earlier research:

- **Twelve Data** - forex and crypto, free tier at 8 calls/min and 800/day.
  Enough for 4h bars on a handful of pairs; not enough for the 15m timeframe
  this project also ingests. Paid tiers lift that.
- **AllTick** - forex, crypto, commodities and indices over one API. Free key,
  reportedly ~10 calls/min and one websocket connection.
- A broker feed (OANDA practice account) - FX only, no crypto, and its REST
  access carries account conditions that vary by region.

Confirm current pricing before committing; all of the above came from vendor
pages.

**2. A per-symbol data source.** `jobs/ingest.py` currently sends every symbol
to `BinanceHistory`. Forex pairs need routing to a different client, which
means a `source:` field on each `universe.yaml` entry and a small registry
mapping it to a client. The `MarketDataSource` protocol in
`exchanges/base.py` already describes the right shape, so this is plumbing
rather than redesign.

**3. Confirmation that WEEX lists the pair.** Trading GBP/USD signals is
pointless if the venue has no GBPUSD contract. WEEX's contract payload has a
`TRADIFI_PERPETUAL` type alongside `PERPETUAL`, which suggests non-crypto
instruments exist there - unconfirmed, because the WEEX API is unreachable from
the machine this was written on. `tradingbot minimums` lists every contract it
returns, so one run from a machine that can reach WEEX answers this.

## Analysis changes forex would need

Not a port - the engine assumes things forex breaks:

- **Sessions.** Crypto is 24/7; FX has Tokyo, London and New York, and the same
  4h bar means different things in each. Volatility by session is a real
  factor the current engine has no concept of.
- **Weekend gaps.** FX closes. A Friday-to-Monday gap can jump a stop without
  trading through it, which the backtester's fill model would score as a clean
  stop-out rather than the worse fill it really is.
- **The regime layer is BTC-shaped.** `alt_breadth` and `beta_to_btc` are
  meaningless for GBP/USD. FX needs DXY and rate differentials in that slot,
  which is a parallel regime module rather than a tweak.
- **Correlation groups.** Every USD pair shares one exposure, the way the alts
  share BTC. The beta cap would need a currency-bloc equivalent.

## Recommendation

Do it after the deterministic crypto engine has a measured edge, not before.
The journal holds four closed trades; adding an asset class whose regime
module does not exist yet multiplies the unknowns while the first question -
does any of this make money - is still unanswered. Gold via XAUTUSDT is the
cheapest first step if the itch needs scratching: it is already on the current
data source and needs only the volume floor relaxed for that symbol.
