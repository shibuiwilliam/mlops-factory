## M5 measurements (Q03)

### load — anomaly (`sha256:d2ff5722c03aa4a7e1854432b1a1297024bf87176fd1bae75e8ea2589d452362`)

- created 2026-11-18T22:49:30.265095+00:00; candidate `sha256:37135a38c76ab00a1908fb36658a6318c3ca413b40ad002cf2031c523c5081fc`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [5.48, 4.92, 5.23], after [3.78, 4.42, 4.98], limit 4.5); profile lite

Load: 5.0 req/s for 120.0 s after 10.0 s warm-up (50 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 159–161 bytes (median 161).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | 0 | 0 | 0 | 0 | 0.0 | 19.3 | 24.1 | 53.7 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 570 of 600. Achieved send rate 5.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/anomaly/deployment.yaml` `sha256:366800664e814b3d8ec36861c7735cf2567ad2dfb37a3368489e2bdc7f3ed462` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 600 | – |
| p95_latency | **met** | 24.148 | 300.0 | 600 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### load — forecast (`sha256:d6f791cff81aa3c364dd166f142572491b190d6cbaafc8e8f8d53c17729be0b9`)

- created 2026-11-18T22:54:08.392171+00:00; candidate `sha256:d23eab8a713c1dbc7d909b6372f58be820d4f92cc143c2588556e90d71a459b7`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.99, 3.78, 4.63], after [2.83, 3.43, 4.37], limit 4.5); profile lite

Load: 5.0 req/s for 120.0 s after 10.0 s warm-up (50 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 40283–40331 bytes (median 40307).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | 0 | 0 | 0 | 0 | 0.0 | 27.6 | 33.6 | 76.6 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 570 of 600. Achieved send rate 5.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/forecast/deployment.yaml` `sha256:6da53dbc21d98df4af601bf04eb6b05628bc302ef37f412e2cfe00fb443bb531` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 600 | – |
| p95_latency | **met** | 33.561 | 300.0 | 600 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### load — fraud (`sha256:38fb1158aa6fc21628244b10af58ae55c082aeacc17f36fff2fc8aaf30fdb1b3`)

- created 2026-11-18T22:51:48.290609+00:00; candidate `sha256:736ede95a212333abd8fb879976dd44fd5423ee6584998ab73bcdbfad47cc6fa`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.56, 4.36, 4.96], after [2.79, 3.77, 4.64], limit 4.5); profile lite

Load: 5.0 req/s for 120.0 s after 10.0 s warm-up (50 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 39451–127094 bytes (median 81255).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | 0 | 0 | 0 | 0 | 0.0 | 26.8 | 33.2 | 74.8 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 570 of 600. Achieved send rate 5.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/fraud/deployment.yaml` `sha256:c7a26b5f0b3b2260afad8e301a29e6dfa60e1ddeeacb0fa8ad8c8156251107a5` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 600 | – |
| p95_latency | **met** | 33.179 | 300.0 | 600 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### load — nlp (`sha256:4731d1f27bdc203674af982d9c925107fe6c39e9e73d78746aa05cdc23f6e5d3`)

- created 2026-11-18T23:01:09.323811+00:00; candidate `sha256:83ae9d58a580817e7fc69645d3bfd9ea038ed16307ded20ca6fba2f28295fb0e`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.64, 3.19, 3.99], after [2.83, 3.13, 3.85], limit 4.5); profile lite

Load: 1.0 req/s for 120.0 s after 10.0 s warm-up (10 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 32–210 bytes (median 80).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 120 | 120 | 0 | 0 | 0 | 0 | 0.0 | 22.9 | 28.1 | 32.4 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 114 of 120. Achieved send rate 1.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/nlp/deployment.yaml` `sha256:fc8b612253794a106ac67378e1e0f6bfba775788789567149a9f5b889eeb7cf9` (p95 2000.0 ms, error rate 0.01, rollback 30.0 s, load 1.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 120 | – |
| p95_latency | **met** | 28.107 | 2000.0 | 120 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### load — recommendation (`sha256:0f53957ee9d03dbdb20abb57a8114ab65a1bac74ae44012987ebd3a0e99c0493`)

- created 2026-11-18T22:56:29.816484+00:00; candidate `sha256:fdb48d4d789e614c03115dcfd0435136a5ff63e1760370104ba2657e78d793e3`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.86, 3.42, 4.35], after [3.37, 3.36, 4.19], limit 4.5); profile lite

Load: 5.0 req/s for 120.0 s after 10.0 s warm-up (50 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 110–238489 bytes (median 4120).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 600 | 600 | 0 | 0 | 0 | 0 | 0.0 | 13.7 | 20.2 | 45.5 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 570 of 600. Achieved send rate 5.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/recommendation/deployment.yaml` `sha256:ac2b3e7d0f47dd0e560a66ac82d4edb66811c700327bf972634d4a749cb298a1` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 600 | – |
| p95_latency | **met** | 20.227 | 300.0 | 600 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### load — vision (`sha256:c606f01c2ed0d8064646973cb0f8536d87a43186bda407ca628b3559e8310eb9`)

- created 2026-11-18T22:58:47.658822+00:00; candidate `sha256:af6038c1d3ac424d7555bd4ee38b11fb73ebe895f024d2f3cfed8ecfef720a96`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.23, 3.33, 4.17], after [2.75, 3.23, 4.01], limit 4.5); profile lite

Load: 1.0 req/s for 120.0 s after 10.0 s warm-up (10 requests excluded), concurrency 4, timeout 10.0 s, 1 record(s) per request, body 342–1026 bytes (median 682).

| n | ok | 5xx | 4xx | timeouts | transport | server error rate | p50 ms | p95 ms | max ms |
|---|---|---|---|---|---|---|---|---|---|
| 120 | 120 | 0 | 0 | 0 | 0 | 0.0 | 12.5 | 17.9 | 18.7 |

Latency from the scheduled send time (open loop); nearest-rank percentiles; p95 rank 114 of 120. Achieved send rate 1.0 req/s.

| phase | result |
|---|---|
| RSS (Factory processes) | peak – of target – (None samples) |

SLO from `contracts/cases/vision/deployment.yaml` `sha256:f19bff7b294235668bdb10ebf9c61ad8ef107dc17fa1df951ca099db513c558e` (p95 2000.0 ms, error rate 0.01, rollback 30.0 s, load 1.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **met** | 0.0 | 0.01 | 120 | – |
| p95_latency | **met** | 17.886 | 2000.0 | 120 | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — anomaly (`sha256:2f76e777e68d3f21bccc4c2d1bd5ad267267c39aa5a1ce9a13a4a9b051171d24`)

- created 2026-11-18T22:49:35.679317+00:00; candidate `sha256:37135a38c76ab00a1908fb36658a6318c3ca413b40ad002cf2031c523c5081fc`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.78, 4.42, 4.98], after [3.56, 4.36, 4.96], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 1.2591 s to /readyz (first /livez 1.2312 s) |
| warm predict | n=50, p50 2.3 ms, p95 2.9 ms, max 3.0 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 1.2487 s (800.827 rows/s), peak RSS 234 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/anomaly/deployment.yaml` `sha256:366800664e814b3d8ec36861c7735cf2567ad2dfb37a3368489e2bdc7f3ed462` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 300.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — forecast (`sha256:2ad643ec534f0b967d70b5ab4fe21c07f520dba1834c91fb7e960b58409d1eee`)

- created 2026-11-18T22:54:16.132216+00:00; candidate `sha256:d23eab8a713c1dbc7d909b6372f58be820d4f92cc143c2588556e90d71a459b7`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.83, 3.43, 4.37], after [2.86, 3.42, 4.35], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 1.3217 s to /readyz (first /livez 1.2997 s) |
| warm predict | n=50, p50 5.3 ms, p95 6.2 ms, max 18.7 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 3.0324 s (329.773 rows/s), peak RSS 492 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/forecast/deployment.yaml` `sha256:6da53dbc21d98df4af601bf04eb6b05628bc302ef37f412e2cfe00fb443bb531` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 300.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — fraud (`sha256:56d241924b54b5dbef54ebcb6fdcb6f78892475ead823739c4579b0b2b45e628`)

- created 2026-11-18T22:51:55.225195+00:00; candidate `sha256:736ede95a212333abd8fb879976dd44fd5423ee6584998ab73bcdbfad47cc6fa`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.79, 3.77, 4.64], after [2.99, 3.78, 4.63], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 1.2852 s to /readyz (first /livez 1.2629 s) |
| warm predict | n=50, p50 5.1 ms, p95 8.8 ms, max 13.4 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 2.2352 s (447.381 rows/s), peak RSS 622 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/fraud/deployment.yaml` `sha256:c7a26b5f0b3b2260afad8e301a29e6dfa60e1ddeeacb0fa8ad8c8156251107a5` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 300.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — nlp (`sha256:47c92dc2222a7010404a1ae78bae828c4c79ef812fc8d26b4ec6a58161317546`)

- created 2026-11-18T23:01:21.465654+00:00; candidate `sha256:83ae9d58a580817e7fc69645d3bfd9ea038ed16307ded20ca6fba2f28295fb0e`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.68, 3.09, 3.83], after [2.42, 3.02, 3.8], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 3.2826 s to /readyz (first /livez 3.252 s) |
| warm predict | n=50, p50 2.9 ms, p95 4.2 ms, max 4.4 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 5.5082 s (181.547 rows/s), peak RSS 627 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/nlp/deployment.yaml` `sha256:fc8b612253794a106ac67378e1e0f6bfba775788789567149a9f5b889eeb7cf9` (p95 2000.0 ms, error rate 0.01, rollback 30.0 s, load 1.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 2000.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — recommendation (`sha256:504ff6cb293b89abb7579b94edd0dc6ee83704404de21e107b365f0eaefb0ab3`)

- created 2026-11-18T22:56:35.574941+00:00; candidate `sha256:fdb48d4d789e614c03115dcfd0435136a5ff63e1760370104ba2657e78d793e3`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.34, 3.36, 4.18], after [3.23, 3.33, 4.17], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 1.4838 s to /readyz (first /livez 1.4833 s) |
| warm predict | n=50, p50 1.2 ms, p95 2.3 ms, max 4.2 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 0.7206 s (1387.796 rows/s), peak RSS 182 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/recommendation/deployment.yaml` `sha256:ac2b3e7d0f47dd0e560a66ac82d4edb66811c700327bf972634d4a749cb298a1` (p95 300.0 ms, error rate 0.01, rollback 30.0 s, load 5.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 300.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### phases — vision (`sha256:67897a79bc1acb8da322536dacabf7e1aca6900e4fbee24ee5d13813e930c088`)

- created 2026-11-18T22:58:53.554848+00:00; candidate `sha256:af6038c1d3ac424d7555bd4ee38b11fb73ebe895f024d2f3cfed8ecfef720a96`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [2.75, 3.23, 4.01], after [2.61, 3.19, 4.0], limit 4.5); profile lite

| phase | result |
|---|---|
| cold load | ready: 1.3249 s to /readyz (first /livez 1.3243 s) |
| warm predict | n=50, p50 1.1 ms, p95 1.4 ms, max 2.0 ms, outcomes {'ok': 50} |
| batch | completed: 1000 rows in 1.5195 s (658.119 rows/s), peak RSS 367 MiB |
| .factory storage | 0.76 GiB of cap 3.00 GiB |

SLO from `contracts/cases/vision/deployment.yaml` `sha256:f19bff7b294235668bdb10ebf9c61ad8ef107dc17fa1df951ca099db513c558e` (p95 2000.0 ms, error rate 0.01, rollback 30.0 s, load 1.0 req/s x 120 s):

| SLO | verdict | value | limit | n | reasons |
|---|---|---|---|---|---|
| error_rate | **not_measured** | None | 0.01 | – | – |
| p95_latency | **not_measured** | None | 2000.0 | – | – |
| rollback | **not_measured** | None | 30.0 | – | – |

### calibration — anomaly (`sha256:e6e17cbb4874aec60fafe0301e685c107c902ae8d308a49c48659c5972bbb217`)

- created 2026-11-18T23:02:45.697119+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.0, 3.08, 3.77], after [3.23, 3.12, 3.76], limit 4.5); profile lite

Tolerances: {"baseline": {"average_precision": 1e-09, "decision_threshold": 1e-09, "recall_at_alert_rate": 1e-09}, "iforest": {"average_precision": 1e-09, "decision_threshold": 1e-09, "recall_at_alert_rate": 1e-09}}

### calibration — forecast (`sha256:f469d3a98d69b0577f70e375fbe049cd9f7735289f0c8372236fd812733b69c4`)

- created 2026-11-18T23:04:48.102034+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [5.63, 4.04, 4.05], after [4.56, 3.95, 4.02], limit 4.5); profile lite

Tolerances: {"baseline": {"mae": 1e-09, "rmse": 1e-09}, "hgb": {"mae": 1e-09, "rmse": 1e-09}}

### calibration — fraud (`sha256:57c0125f82e9513533f4de96e0fcc4e77b3a270907d8b12675107edd47ecc712`)

- created 2026-11-18T23:03:58.763445+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [4.38, 3.38, 3.85], after [6.19, 4.06, 4.06], limit 4.5); profile lite

Tolerances: {"baseline": {"assumed_loss_per_day": 1e-09, "average_precision": 1e-09, "decision_threshold": 1e-09, "recall_at_daily_review_cap": 1e-09, "recall_at_threshold": 1e-09}, "hgb": {"assumed_loss_per_day": 1e-09, "average_precision": 1e-09, "decision_threshold": 1e-09, "recall_at_daily_review_cap": 1e-09, "recall_at_threshold": 1e-09}, "logreg": {"assumed_loss_per_day": 1e-09, "average_precision": 1e-09, "decision_threshold": 1e-09, "recall_at_daily_review_cap": 1e-09, "recall_at_threshold": 1e-09}}

### calibration — nlp (`sha256:43fa14efc3bcecb7d307102ef838fdffacb13753fa0a4b97490b3ca0d2fddc95`)

- created 2026-11-18T23:18:38.018227+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [4.86, 4.41, 4.18], after [3.55, 4.06, 4.07], limit 4.5); profile lite

Tolerances: {"minilm": {"average_precision": 1e-09, "decision_threshold": 1e-09, "f1": 1e-09, "ham_false_positive_rate": 1e-09, "spam_recall": 1e-09}, "tfidf": {"average_precision": 1e-09, "decision_threshold": 1e-09, "f1": 1e-09, "ham_false_positive_rate": 1e-09, "spam_recall": 1e-09}}

### calibration — recommendation (`sha256:cadda84e6bd22cf6938ffa06f90b3ec30853e85b04036f9e9b7bc057eba1ecb8`)

- created 2026-11-18T23:05:33.294592+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [4.38, 3.93, 4.01], after [4.44, 4.0, 4.04], limit 4.5); profile lite

Tolerances: {"baseline": {"catalog_coverage": 1e-09, "catalog_size": 1e-09, "customers": 1e-09, "ndcg_at_10": 1e-09, "recall_at_10": 1e-09, "subjects": 1e-09, "zero_signal_rankings": 1e-09}, "item-cosine": {"catalog_coverage": 1e-09, "catalog_size": 1e-09, "customers": 1e-09, "ndcg_at_10": 1e-09, "recall_at_10": 1e-09, "subjects": 1e-09, "zero_signal_rankings": 1e-09}, "svd-32": {"catalog_coverage": 1e-09, "catalog_size": 1e-09, "customers": 1e-09, "ndcg_at_10": 1e-09, "recall_at_10": 1e-09, "subjects": 1e-09, "zero_signal_rankings": 1e-09}}

### calibration — vision (`sha256:0da811e6beb952446db8c0eb2a552c356ead33f9f84cba5546919737b8a66504`)

- created 2026-11-18T23:14:50.342403+00:00; candidate `None`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [4.38, 4.0, 4.03], after [4.4, 4.31, 4.13], limit 4.5); profile lite

Tolerances: {"baseline": {"accuracy": 1e-09, "macro_f1": 1e-09, "recall.class_0": 1e-09, "recall.class_1": 1e-09, "recall.class_2": 1e-09, "recall.class_3": 1e-09, "recall.class_4": 1e-09, "recall.class_5": 1e-09, "recall.class_6": 1e-09, "recall.class_7": 1e-09, "recall.class_8": 1e-09, "recall.class_9": 1e-09}, "cnn": {"accuracy": 1e-09, "macro_f1": 1e-09, "recall.class_0": 1e-09, "recall.class_1": 1e-09, "recall.class_2": 1e-09, "recall.class_3": 1e-09, "recall.class_4": 1e-09, "recall.class_5": 1e-09, "recall.class_6": 1e-09, "recall.class_7": 1e-09, "recall.class_8": 1e-09, "recall.class_9": 1e-09}, "mobilenet": {"accuracy": 1e-09, "macro_f1": 1e-09, "recall.class_0": 1e-09, "recall.class_1": 1e-09, "recall.class_2": 1e-09, "recall.class_3": 1e-09, "recall.class_4": 1e-09, "recall.class_5": 1e-09, "recall.class_6": 1e-09, "recall.class_7": 1e-09, "recall.class_8": 1e-09, "recall.class_9": 1e-09}}

### reproduction — anomaly (`sha256:3b5b1fb970966ed7202181da933ea3e609b6d8b120be56a4deb0a6141b0d0034`)

- created 2026-11-18T23:02:52.903906+00:00; candidate `sha256:37135a38c76ab00a1908fb36658a6318c3ca413b40ad002cf2031c523c5081fc`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.23, 3.12, 3.76], after [4.38, 3.38, 3.85], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:e6e17cbb4874aec60fafe0301e685c107c902ae8d308a49c48659c5972bbb217`.

### reproduction — forecast (`sha256:bd92482bd57b45cd5434dc4e8242b55295b2905e57e4ed45a98b37dd360d0d12`)

- created 2026-11-18T23:04:56.562869+00:00; candidate `sha256:d23eab8a713c1dbc7d909b6372f58be820d4f92cc143c2588556e90d71a459b7`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [4.56, 3.95, 4.02], after [4.38, 3.93, 4.01], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:f469d3a98d69b0577f70e375fbe049cd9f7735289f0c8372236fd812733b69c4`.

### reproduction — fraud (`sha256:1d802581c123354b32038fd48fc56e1a90ceb19b2a0e88c21fbf30420a80aba7`)

- created 2026-11-18T23:04:15.524266+00:00; candidate `sha256:736ede95a212333abd8fb879976dd44fd5423ee6584998ab73bcdbfad47cc6fa`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [6.19, 4.06, 4.06], after [5.63, 4.04, 4.05], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:57c0125f82e9513533f4de96e0fcc4e77b3a270907d8b12675107edd47ecc712`.

### reproduction — nlp (`sha256:5fa5ba56acf5c96b6f20ac7bda854cee2d7d28d6e660649cc458bbaece0fe89d`)

- created 2026-11-18T23:18:59.932428+00:00; candidate `sha256:83ae9d58a580817e7fc69645d3bfd9ea038ed16307ded20ca6fba2f28295fb0e`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [3.55, 4.06, 4.07], after [3.61, 4.04, 4.06], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:43fa14efc3bcecb7d307102ef838fdffacb13753fa0a4b97490b3ca0d2fddc95`.

### reproduction — recommendation (`sha256:d040f1f7e2ca65b9cade7133da00761da3eee9cf64d95927e5c38fd0f8fdbd88`)

- created 2026-11-18T23:05:42.790503+00:00; candidate `sha256:fdb48d4d789e614c03115dcfd0435136a5ff63e1760370104ba2657e78d793e3`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: quiet (load1 before [4.44, 4.0, 4.04], after [4.38, 4.0, 4.03], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:cadda84e6bd22cf6938ffa06f90b3ec30853e85b04036f9e9b7bc057eba1ecb8`.

### reproduction — vision (`sha256:1032fbc690066f86cfe19921db44aaf649ec797e8edf0b765bb634ba940e5922`)

- created 2026-11-18T23:17:06.523519+00:00; candidate `sha256:af6038c1d3ac424d7555bd4ee38b11fb73ebe895f024d2f3cfed8ecfef720a96`
- machine: Mac17,7 (Apple M5 Max), 18 logical / 18 physical, RAM 128.00 GiB, macOS 27.0.1
- conditions: NOT quiet (load1 before [4.4, 4.31, 4.13], after [4.86, 4.41, 4.18], limit 4.5); profile lite

| part | verdict | detail |
|---|---|---|
| provenance | **same** | – |
| execution | **same** | – |
| metrics | **reproduced** | – |
| conclusions | **same** | – |

Summary: reproduced. Calibration `sha256:0da811e6beb952446db8c0eb2a552c356ead33f9f84cba5546919737b8a66504`.
