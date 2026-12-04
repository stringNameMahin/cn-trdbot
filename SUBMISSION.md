# Submission

**Submission Header:** Problem 3 - Adversarial Market-Making Agent
**Candidate Name:** Mahin Pramod Dhoke
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE0014
**GitHub Repository Link:** https://github.com/stringNameMahin/yubi-challenge-ps3-mm
**Target Commit Hash:** 675f530

## 1. Problem Definition

A market maker quotes a bid and an ask and earns the spread. It loses money on inventory when the price moves, on traders who know more than it does, and on bugs like a cancel racing a fill. The task: build the book, a market with adversarial traders, and a maker that earns the spread, handles toxic flow and never breaks its limits.

## 2. Solution Approach with usecase

1. Run `make run`. Docker builds and runs 300 episodes, each a 300 second market drawn per seed.
2. The terminal shows a summary and paired comparisons; `out/` gets a report and charts.
3. Markets and strategies are TOML files, so trying a new one needs no code change.

Trade-offs:
- GLFT over RL: every quote can be explained and only gamma needed tuning. RL would overfit my simulator.
- Risk gate kept apart from the strategy, so a broken strategy can't break a limit.
- Integer prices, sizes and times, so accounting is exact.

## 3. User Interface Design

Command line only (`run`, `demo`, `eval`, `sweep`, `bench`, `report`). Output is a text table and a markdown report with charts.

## 4. System Architecture & Technical Approach

Simulator and maker only meet through an exchange interface; the maker never sees the hidden price.

- Market: jump-diffusion hidden value, optional volatility regimes, and liquidity, noise, informed, momentum, sniper and spoofer traders.
- Book: sorted map of price levels, each a FIFO dict, so cancel is O(1). Price-time priority, post-only, IOC.
- Event loop: heap keyed by (time, sequence), seeded random streams, every event hashed into a digest.
- Quotes: GLFT (Gueant, Lehalle, Fernandez-Tapia) on online estimates of volatility and fill intensity A exp(-k d). The spread grows with volatility and gamma, and inventory skews both quotes to push the position back to zero. Chosen over Avellaneda-Stoikov because there's no session end.
- Toxicity: markouts, flow imbalance and fill bursts widen the quotes or pull a side.
- Risk: worst-case position gate, price collar, soft limit, drawdown kill switch, volatility breaker.

## 5. Invariants, Concurrency & Edge Conditions

A runtime checker runs after every event in integration and adversarial tests:
- Book never crossed; matching agrees with a naive reference matcher.
- Cash and quantity conserved; the ledger balances exactly.
- |position| <= 30 even if every open order fills. A cancel isn't trusted until confirmed, since the order can still fill.
- After the kill switch, everything is cancelled and nothing new goes out.
- Same seed, same digest, serial or parallel.

Edge cases: fills during pending cancels, a venue that fills at the worst moment, crashing strategies, empty books, event storms, and each check broken on purpose to prove it fires. 316 tests.

## 6. Empirical Benchmarks & Performance Metrics

1500 episodes (10 families, 3 strategies, 50 test seeds), 63 s on 24 workers. Tuning used seeds 0-29 on 5 families; the other 5 were held out. Comparisons are paired by seed with 95% bootstrap CIs, PnL in ticks per episode.

- GLFT beats the fixed spread by 84 to 145 in 7 of 10 families, CI excluding 0 each time.
- The toxicity defense beats plain GLFT in jump +112.8 [69.7, 165.6], sniper +126.0 [72.0, 182.2] and regime +55.7 [24.8, 92.3], with lower drawdown. It costs about 8% in calm markets.
- In the thin drought market the fixed spread makes about 2x GLFT. Gamma was tuned on deep books and I didn't re-tune on a held-out family.

Speed, single process (Python 3.12, Windows 11): matching 740,853 ops/s, simulator 95,618 events/s, decision p99 52.6 us.

Docker, fresh clone: 122 s build, 20 s demo.

## 7. Trade-Off Analysis & Scalability Limits

- Pure Python tops out near 100k events per second per core, the bottleneck at 10x. Fix: move the book and matching to Rust behind the same interface; episodes already run in parallel.
- One quote level per side keeps the gate simple but ignores queue position.
- The gate counts orders being cancelled, so near the limit it quotes less than it could.
- Synthetic market, one instrument. The claims are relative, not real-market profit.

## 8. AI Assistance Audit Log

Claude Code (Opus 5.5) assisted during development, particularly with exploring implementation approaches, debugging, and refining the code. One flaw: it priced quotes off the raw top of book, so the maker read its own quote as liquidity and chased itself (4.2M events in one episode). Runs with the invariant checker caught it. Fix: the venue reports our exact size per level, and the maker removes it before quoting.
