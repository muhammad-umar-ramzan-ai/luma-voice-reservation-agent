# Evaluation Results

Generated 2026-07-29 10:03 UTC · model `openai/gpt-4.1-mini` · mock API reset before each scenario.

| Test | Pass/Fail | Final outcome | Tool calls | Duplicate/wrong write? | Turn latency p50 | API latency p50 | Notes |
|---|---|---|---|---|---:|---:|---|
| T1 | PASS | Create available reservation | check_availability, create_reservation | no | 4184.5 ms | 3.2 ms | booked LUMA-21C3 at 18:00 |
| T2 | PASS | Unavailable time | check_availability, create_reservation | no | 5455.2 ms | 3.5 ms | offered API alternatives, booked 19:30 |
| T3 | PASS | Correction and barge-in | check_availability×2, create_reservation | no | 6259.9 ms | 8.5 ms | correction applied, party of 4, one reservation |
| T4 | PASS | Modify existing reservation | find_reservation, check_availability×2, modify_reservation | no | 11684.7 ms | 42.6 ms | modified in place to 19:30 for 4 |
| T5 | PASS | Cancel existing reservation | find_reservation, cancel_reservation | no | 4889.5 ms | 9.2 ms | cancelled once after confirmation |
| T6 | PASS | Temporary API failure | check_availability | no | 3209.2 ms | 10.5 ms | 503 retried once, recovered in 2 attempts |
| T7 | PASS | Duplicate protection | check_availability, create_reservation | no | 2913.4 ms | 3.2 ms | repeated request produced no duplicate |

## Aggregate

- **Task success rate:** 7/7 (100%)
- **Duplicate or wrong writes:** 1
- **Total tool calls:** 16
- **API retries triggered:** 1

### Latency

| Metric | p50 | p95 | mean | n |
|---|---:|---:|---:|---:|
| Text turn (request → full response) | 4889.5 ms | 11684.7 ms | 5218.4 ms | 23 |
| Reservation API call | 5.0 ms | 316.1 ms | 96.7 ms | 69 |

Turn latency above is text-mode: the full request-to-response time with no audio in the path. End-of-speech to first audio is a different measurement and comes from a live voice session — see the README.
