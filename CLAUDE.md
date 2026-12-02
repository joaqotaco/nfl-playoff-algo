# NFL playoff-qualifier markets: consistency pricing + markouts

## What this project is
Price Kalshi's 32 NFL "make the playoffs" contracts (event KXNFLPLAYOFF-27) from the
efficient game markets (spreads / moneylines), via a season Monte Carlo with the
official NFL tiebreakers. Compare to the thin playoff markets, paper-quote where the
gap exceeds fees + model uncertainty, and score every hypothetical fill with markouts.

- Claimed edge: consistency/computation, NOT better football knowledge or information.
- Decision it ends in: per team, fair value + uncertainty band -> quote or don't, at what price.
- Deadline: end of the 2026 regular season (early Jan 2027). "No edge after fees, and here's
  why" is an acceptable result.
- Artifact: short writeup + this repo.

## How I want to work with you (important)
- This is a learning exercise in trading intuition, not a coding exercise (my decision,
  2026-11-04). Claude writes all the code: collector, ratings, simulation, tiebreakers.
- I make the decisions. Never make a modeling or trading choice silently: bring me each
  decision with the options, the evidence and a recommendation, then build what I choose.
- Explain results so I can defend every number in the writeup.
- Push back. If my model solves a slightly different problem than the one I stated, say so.
- Before I compute anything, make me state: what is random, what I condition on (with timestamp),
  and the exact quantity. Ask me to guess the answer first.
- When I'm unsure about a probability claim, suggest a quick Monte Carlo check.
- Point me to human-written sources (papers, official docs), never content farms.

## Phase plan
1. Collector: record data every day, starting immediately; lost days can't be recovered.
2. Ratings: back out team ratings from current game lines; spread -> win prob (Stern 1991).
3. Season sim + tiebreakers; validate against past seasons' actual seeding.
4. Daily fair values, paper quotes, markouts (1h / 24h / after next game day). Writeup.

## Collector requirements
- Markets: all 32 KXNFLPLAYOFF contracts; the 8 division-winner events; upcoming game markets.
- Record: order book snapshots (full depth, both sides) and trades, with UTC timestamps.
- Keep raw API responses (append-only), plus a tidy table derived from them.
- Log gaps and errors explicitly; a missing snapshot must be distinguishable from an empty book.
- Game market trades are not polled (too heavy, not needed for fills); books are. Trades stay
  fetchable from Kalshi later. Snapshots run every 30 minutes; see collector/README.md.
- Must run on an always-on machine (VPS or scheduled job), not a laptop that sleeps.
- Read Kalshi's official API docs for endpoints, auth and rate limits; don't guess.

## Paper-fill and fee rules
- A passive paper order counts as filled only if the market trades THROUGH my price.
- Kalshi taker fee: round_up(0.07 * C * P * (1-P)). Maker fees apply only on some series;
  check Kalshi's fee schedule for these markets.
- Consistency checks use bids/asks, never mids: sum of bids vs 14, sum of asks vs 14,
  7 per conference, P(division) <= P(playoffs).

## Model spec: status
Agreed (2026-11-04/05):
- Quantity: daily at T = 14:00 UTC, P(team is one of its conference's 7 seeds | info at T),
  as implied by game lines, with a band for model inputs and simulation error.
- Random: game outcomes given lines (incl. rare ties); how far each team's strength strays
  from its rating (see strength uncertainty below); tiebreaker coin toss.
- Conditioning: results final before T (standings, tiebreakers only), lines as of T,
  remaining schedule.
- Ratings: line = r_home - r_away + home_field, weighted least squares, ratings average 0.
  Past games use nflverse spread_line; upcoming games use Kalshi spread strikes at T.
- Settlement (contract terms read): clinched teams settle Yes early, eliminated settle No once
  reported; compare open contracts + clinched with 14. Forfeit/withdrawal settles No.
- Game-margin SD: matched to Kalshi's spread strikes at T (decided 2026-11-05). Confirmed by
  2015-2025 game winners: SD 11-11.4 beats Stern's 13.86.
- This week's games use the Kalshi line directly (decided 2026-11-05).
- Tiebreakers: implemented and matching every 2002-2025 playoff field (model/validate.py).
- Ratings: half-life 2 weeks; this week's Kalshi lines feed the ratings and are also used
  directly for this week's games (decided 2026-11-05, evidence in model/calibrate.py).
- Strength uncertainty: lasting + weekly drift + one-off game noise, measured from line
  movements and scaled x2 (decided 2026-11-05). Every component checks out at x1, but the
  2015-2025 season backtest prefers ~x2. Investigated 2026-11-06 (model/calibrate.py --linked,
  model/backtest.py --win-totals): errors are NOT linked between teams beyond what the
  schedule implies. The real gap: lines react to results (0.061 pt per point a team beats its
  line), so a team's games are tied together; the simulation's drift ignored simulated
  results. With that feedback, x1.5 calibrates win totals and win differences. Adopted
  2026-11-06: feedback 0.061, central x1.5, band x1 to x2.
  Follow-up (model/calibrate.py --news): QB changes move later lines (-1.74 pt when a
  different QB starts) but are already inside the measured drift, so "news not in the
  score" isn't the gap. The main shortfall is that simulated margins (SD 11.4) are
  narrower than real ones (12.6), so blowouts and their feedback are too rare; feedback
  0.075 fixes win totals at x1, yet playoff scoring still prefers x1.5. Kept the simpler
  setup unchanged.

- Next week's Kalshi moneylines become lines when no spread strikes are listed (2026-11-06).
- Band: fair values across uncertainty x1 to x2 (with feedback), widened by 2 simulation SEs (2026-11-06).
- Paper quotes (agreed 2026-11-06, built in model/paper.py): playoff contracts only, 1 contract.
  Quote only when the band excludes the market: bid if band low > best ask, ask if band
  high < best bid. Price = best bid + 1c (or best ask - 1c), never past band edge minus a
  cushion (maker fee + 1c). Live from 14:10 UTC to the next kickoff or next 14:10.
  Filled only if a non-block trade goes through the price. Also log a taker comparison
  (cross the spread when the gap beats the taker fee). Markouts at 1h, 24h, next game day.
  No maker fee on KXNFLPLAYOFF: the fee schedule (effective 2026-07-07) sets the maker
  multiplier to 0 unless a series is listed under Non-Standard Fees, and KXNFLPLAYOFF isn't
  (the division, game, conference and Super Bowl series are, at 1 x 0.0175 x P(1-P)).

- Real money (decided 2026-11-06): about $20, automated through the Kalshi API (trader/).
  Same one-sided rule as paper quotes (not two-sided market making). Demo first; production
  only after reviewing ~2 more game days of paper markouts. Limits: 1 contract per order,
  $20 committed, 10 new orders a day, 3 contracts per team (2026-11-15), hold to settlement,
  deposit only $20. Production approved 2026-11-15 pending the demo-rejection and by-team checks. Post-only orders
  that expire at the next kickoff. Dry run by default; production needs two settings.
  Live on production from 2026-11-16.
  Cap raised to $30 committed (decided 2026-12-01; $10 more deposited). From Nov 16 committed
  grew ~$1.33/day (held to settlement, nothing settled yet) and hit $19.99 on Dec 1, when the
  trader placed 0 of 16 candidates. $30 keeps the rule's 1-contract orders flowing while
  settlements start freeing capital; order size unchanged. Raise again only if it binds and the
  measured rate justifies it. Paper quotes are unaffected by the cap.
- Line rule (decided 2026-11-16): no quote, paper or real, for a team whose next game has no
  Kalshi line (spread strikes or moneyline) at T, e.g. on its bye. The edge is turning current
  lines into playoff odds; without a current line the rating can't have seen news. Trigger:
  NE's QB (Maye) was hurt Nov 15, NE is on bye in Week 11, the market fell ~40 points and the
  model wanted to buy at a 25c "edge". Skipped quotes are scored as kind "no-line".
  A blanket edge cap was considered and rejected. Instead, quotes where the band clears the
  market by over 15c are still placed but flagged, to test whether big gaps mean missing news.
  Known limit: once NE's next line lists, its rating for later weeks is still mostly
  pre-injury (the new line gets ~1/3 of the weight), so the stale edge can come back.

- Final test, pre-registered 2026-12-02 (with ~5 weeks of the season left; fixed so the writeup
  can't pick a favorable cut later). Measured once every KXNFLPLAYOFF-27 contract has settled.
  Primary: settlement markout per contract (payout minus fill price, after fees), paper
  "quote" fills under the rules in force when each was made; mean over fills, SE clustered by
  team; two-sided; an edge is claimed only if |mean| > 2 SE. Secondary, always reported
  whatever they show: the same for "real" fills; the same for "quote" excluding NE (QB injury
  on Nov 15, not something the model could know); 1h mid markouts on "quote" and "real" fills
  as the adverse-selection check. Anything else is labelled exploratory.
  State when registered (paper report, Dec 1, latest mid, team-clustered): quote +5.6c +-3.2
  (151 fills, 22 teams), real +4.1c +-2.8 (54, 19), taker +4.4c +-3.6; five teams (GB, CAR,
  TB, CLE, NE) carry it, the other 17 average -1.7c per fill. 1h: quote -0.2c +-0.1, real +0.1c +-0.1.

Open decisions:
- Temporary effects (QB out 2 weeks, weather, Week 18 rested starters) must not leak into
  later weeks. Now relevant for injuries: the line rule only covers a team's bye week.
  Candidate fix: a starting-QB term in the ratings, sized from 2015-2025 lines (not built).

## Error log categories (for my own mistakes)
- Answered an adjacent question
- Conflated two concepts
- Simulation doesn't match the model I wrote down
- Used mids where a tradeable price was needed
