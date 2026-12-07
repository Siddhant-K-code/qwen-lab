| Arm | Runs | Strict passes | Fix tests recovered | Hidden-test share | Median turns | Median input tokens | Median wall s | Timeouts | Requests with thinking | Median thinking chars per run | Longest identical tool-call streak | Background tasks | Checks before the notification | Checks with sleep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen4 off | 15 | 0 | 18% | 93% | 101 | 7,416,258 | 525 | 1 | 0% | 0 | 1 | 4 | 15 | 1 |
| Qwen4 low | 15 | 0 | 11% | 92% | 101 | 4,815,669 | 1297 | 5 | 77% | 99,347 | 1 | 24 | 41 | 12 |
| Qwen4 high | 15 | 0 | 9% | 91% | 99 | 8,337,496 | 1278 | 3 | 91% | 139,349 | 1 | 5 | 13 | 3 |
| Qwen4 xhigh | 15 | 0 | 23% | 94% | 101 | 9,549,815 | 1582 | 6 | 73% | 136,867 | 1 | 18 | 53 | 7 |
| Ergo medium | 4 | 0 | 21% | 93% | 100 | 8,606,800 | 1621 | 0 |  |  | 0 | 0 | 0 | 0 |
| Sonnet | 15 | 0 | 25% | 95% | 28 | 982,664 | 605 | 0 |  |  | 0 | 10 | 6 | 2 |

No-op floor (hidden tests on the untouched parent commit, no agent):

| | #149 | #576 | #578 | #566 | #564 |
|---|---|---|---|---|---|
| Passing | 32 of 36 (89%) | 83 of 104 (80%) | 158 of 172 (92%) | 151 of 156 (97%) | 202 of 218 (93%) |

Fix tests recovered per issue (runs):

| Arm | #149 | #576 | #578 | #566 | #564 |
|---|---|---|---|---|---|
| Qwen4 off | 25% (3) | 24% (3) | 14% (3) | 13% (3) | 12% (3) |
| Qwen4 low | 25% (3) | 11% (3) | 5% (3) | 0% (3) | 12% (3) |
| Qwen4 high | 25% (3) | 3% (3) | 5% (3) | 0% (3) | 12% (3) |
| Qwen4 xhigh | 50% (3) | 25% (3) | 5% (3) | 20% (3) | 12% (3) |
| Ergo medium | 75% (1) | 14% (1) | 14% (1) | -20% (1) |  |
| Sonnet | 50% (3) | 54% (3) | 17% (3) | -7% (3) | 12% (3) |

Hidden-test share per issue (runs):

| Arm | #149 | #576 | #578 | #566 | #564 |
|---|---|---|---|---|---|
| Qwen4 off | 92% (3) | 89% (3) | 93% (3) | 97% (3) | 93% (3) |
| Qwen4 low | 92% (3) | 86% (3) | 92% (3) | 96% (3) | 93% (3) |
| Qwen4 high | 92% (3) | 82% (3) | 92% (3) | 96% (3) | 93% (3) |
| Qwen4 xhigh | 94% (3) | 90% (3) | 92% (3) | 97% (3) | 93% (3) |
| Ergo medium | 97% (1) | 87% (1) | 93% (1) | 95% (1) |  |
| Sonnet | 94% (3) | 97% (3) | 93% (3) | 96% (3) | 93% (3) |
