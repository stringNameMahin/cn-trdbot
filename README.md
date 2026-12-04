# Adversarial Market-Making Agent

Yubi Engineering Campus Challenge, Problem 3.

A market maker that quotes both sides of a limit order book, and the simulator it trades in. The market has noise traders, informed traders, momentum traders, snipers and spoofers. The maker quotes with GLFT plus a toxicity defense, and every order goes through a risk gate that holds the position limit even if all open orders fill.

## Run it

Needs Docker. One command builds the image and runs the demo (10 markets x 3 strategies x 10 seeds = 300 episodes):

```
make run
```

Without make:

```
docker build --target runtime -t yubi-mm .
mkdir -p out && chmod a+rwx out
docker run --rm -v "$PWD/out:/app/out" yubi-mm demo
```

(On Windows PowerShell skip the chmod line, the rest works as is.)

You get a summary table in the terminal, and `out/` gets `report.md`, `results.json` and three charts. From a fresh clone with nothing cached it took about 2.5 minutes for me (122 s build, 20 s run).

Other commands:

```
make test     # all tests, inside Docker
make eval     # full evaluation, 1500 episodes
make bench    # matching, simulator and decision latency
docker run --rm yubi-mm run --scenario jump --strategy glft_tox --seed 1000 --check   # one episode, every invariant checked after every event
```

Scenarios and strategies are TOML files in `configs/`. Any command takes a name from there or a path to your own file.

## How it runs

```
configs/*.toml
  -> scenario builder: hidden value path + traders, parameters drawn per seed
  -> event loop (one clock, deterministic for a given seed)
       exchange: order book, matching, latency per member, fees
       market maker: estimators -> strategy -> quote manager -> risk gate -> exchange
       acks and fills -> order state machine + ledger
  -> metrics per episode -> paired stats across seeds -> report.md + charts
```

The strategy only sees what a real trader would: 3 levels of the book, trades, and its own acks and fills. It can't import the simulator (a test checks this).

## Layout

```
src/mm/core/        order book, matching, invariant checks
src/mm/sim/         event loop, exchange, hidden value, traders, scenarios
src/mm/strategy/    estimators, GLFT, toxicity, fixed baseline, quoting
src/mm/risk/        order state machine, risk gate, kill switch
src/mm/accounting/  integer ledger
src/mm/analytics/   metrics, bootstrap and sign test, report
configs/            scenarios, strategies, eval profiles
tests/              unit, invariant, adversarial and integration tests
```
