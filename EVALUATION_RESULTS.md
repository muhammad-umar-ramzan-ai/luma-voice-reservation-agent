# Evaluation Results

Generated 2026-07-29 10:40 UTC · model `openai/gpt-4.1-mini` · mock API reset before each scenario.

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | Turn latency p50 | API latency p50 | Notes |
|---|---|---|---|---|---:|---:|---|
| T1 | PASS | Create available reservation | check_availability, create_reservation | no | 4750.9 ms | 4.1 ms | booked LUMA-07C5 at 18:00 |
| T2 | PASS | Unavailable time | check_availability, create_reservation | no | 4911.8 ms | 2.7 ms | offered API alternatives, booked 19:30 |
| T3 | PASS | Correction and barge-in | check_availability×2, create_reservation | no | 5789.8 ms | 7.6 ms | correction applied, party of 4, one reservation |
| T4 | PASS | Modify existing reservation | find_reservation×2, check_availability, modify_reservation | no | 5126.4 ms | 3.2 ms | modified in place to 19:30 for 4 |
| T5 | PASS | Cancel existing reservation | find_reservation, cancel_reservation | no | 4703.9 ms | 3.2 ms | cancelled once after confirmation |
| T6 | PASS | Temporary API failure | check_availability | no | 2654.9 ms | 3.3 ms | 503 retried once, recovered in 2 attempts |
| T7 | PASS | Duplicate protection | check_availability×2, create_reservation | no | 4774.9 ms | 8.0 ms | repeated request produced no duplicate |

## Aggregate

- **Task success rate:** 7/7 (100%)
- **Duplicate or wrong writes:** 1
- **Total tool calls:** 17
- **API retries triggered:** 1

### Latency

| Metric | p50 | p95 | mean | n |
|---|---:|---:|---:|---:|
| Text turn (request → full response) | 4774.9 ms | 6031.1 ms | 4263.8 ms | 23 |
| Reservation API call | 3.7 ms | 308.8 ms | 68.9 ms | 70 |

Turn latency above is text-mode: the full request-to-response time with no audio in the path. End-of-speech to first audio is a different measurement and comes from a live voice session — see the README.
