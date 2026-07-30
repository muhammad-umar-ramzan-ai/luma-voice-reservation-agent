# Evaluation Results

Generated 2026-07-30 09:46 UTC · model `openai/gpt-4.1-mini` · mock API reset before each scenario.

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | Turn latency p50 | API latency p50 | Notes |
|---|---|---|---|---|---:|---:|---|
| T1 | PASS | Create available reservation | check_availability, create_reservation | no | 4586.5 ms | 2.7 ms | booked LUMA-1653 at 18:00 |
| T2 | PASS | Unavailable time | check_availability, create_reservation | no | 6273.8 ms | 3.2 ms | offered API alternatives, booked 19:30 |
| T3 | PASS | Correction and barge-in | check_availability x2, create_reservation | no | 6435.4 ms | 3.0 ms | correction applied, party of 4, one reservation |
| T4 | PASS | Modify existing reservation | find_reservation x2, check_availability, modify_reservation | no | 6316.6 ms | 45.0 ms | modified in place to 19:30 for 4 |
| T5 | PASS | Cancel existing reservation | find_reservation, cancel_reservation | no | 4332.6 ms | 2.3 ms | cancelled once after confirmation |
| T6 | PASS | Temporary API failure | check_availability | no | 5177.4 ms | 8.6 ms | 503 retried once, recovered in 2 attempts |
| T7 | PASS | Duplicate protection | check_availability, create_reservation | no | 5707.1 ms | 2.0 ms | repeated request produced no duplicate |

## Aggregate

- **Task success rate:** 7/7 (100%)
- **Duplicate or wrong writes:** 1
- **Total tool calls:** 16
- **API retries triggered:** 1

### Latency

| Metric | p50 | p95 | mean | n |
|---|---:|---:|---:|---:|
| Text turn (request → full response) | 5177.4 ms | 6699.4 ms | 5184.3 ms | 23 |
| Reservation API call | 3.1 ms | 317.1 ms | 97.5 ms | 69 |

Turn latency above is text-mode: the full request-to-response time with no audio in the path. End-of-speech to first audio is a different measurement and comes from a live voice session — see the README.
