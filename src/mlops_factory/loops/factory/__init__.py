"""The factory-improvement loop (L03, docs/dev/adr/0056-factory-improvement-loop.md).

failure trace -> harness change candidate -> comparison on fixed regression tasks -> a person adopts a
new harness version (separate from the product evaluator's version).

- `taskset`: the fixed, content-addressed task set (dev / regression split), harness versions, scoring
  policy and the pins of the code that runs and scores;
- `workspace`: one throwaway project per run, the scripted fake Claude, the dev loop's configuration;
- `measures`: the scorer (eight measures from the harness's own records, aggregates, report, verdict);
- `candidates`: candidates from RECORDED failures and the refusals checked before any run;
- `store`: ledger events (entity `factory_loop`, no new table);
- `controller`: comparisons, candidates, promotion;
- `cli`: `factory_loop_app` (`factory factory-loop ...`).

Comparisons with the scripted Claude test the mechanism; they are not evidence that a harness is better.
"""
