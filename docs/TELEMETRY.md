# Nemo telemetry

Nano, Nano Trellis and Flash expose Prometheus text at `GET /metrics` only when
started with `RELAY_METRICS=1`; otherwise it returns 404. Metrics are
process-local, reset on restart, and cover requests from every client. Qwen,
Glimmer and the echo engines do not yet expose these metrics. The endpoint has
the same network exposure as the API; it adds no authentication. No prompts,
outputs or metric labels are recorded.

`GET /health` is always on: HTTP 200 while the engine thread is running and
503 if it has stopped. It reports `status`, `engine`, `engine_state`,
`slots_total`, and `context_tokens`; when metrics are enabled it additionally
reports `requests_running`, `requests_waiting`, `instance_id`, and
`process_start_time_seconds`. Scheduler-thread liveness is not a GPU readiness
or model correctness check. Neither endpoint runs inference or queries the GPU.
Release builds use panic unwinding so the worker's liveness guard can mark a
panicked thread stopped; a process-level abort or kill cannot serve health.
The worker does not restart itself after a fatal error or panic. Configure a
supervisor to restart the process when `/health` returns 503; supervising only
process exit will not recover a stopped worker.

| Metric | Meaning |
| --- | --- |
| `relay_process_start_time_seconds` | Unix time when this telemetry instance was created, before model loading; re-baseline when it changes. |
| `relay_slots_total`, `relay_context_tokens` | Loaded engine's configured slot count and context per slot. |
| `relay_requests_waiting` | Jobs submitted to the scheduler but not yet admitted, including its input channel. |
| `relay_requests_running` | Admitted jobs until their slot is released, including image encoding. |
| `relay_requests_prefilling` | Admitted requests before their first sampled token, including image encoding and prefix restoration. |
| `relay_requests_decoding` | Admitted requests after their first sampled token. |
| `relay_live_prefill_tokens_total` | Newly processed prompt positions across all slots, excluding restored prefix tokens. |
| `relay_live_generation_tokens_total` | Scheduler-emitted non-stop tokens across all slots. |
| `relay_requests_completed_total` | Successfully finished generation requests with usable statistics. |
| `relay_requests_completed_without_stats_total` | Successful responses without usable engine statistics. |
| `relay_requests_cancelled_total` | Requests cancelled by a disconnected client. |
| `relay_requests_cancelled_without_stats_total` | Cancelled requests without usable engine statistics; a subset of cancellations. |
| `relay_requests_failed_total` | Non-cancelled generation errors. |
| `relay_stats_requests_total` | Requests with usable engine statistics, including cancelled requests. |
| `relay_stats_cached_tokens_total`, `relay_stats_prefill_seconds_total`, `relay_stats_decode_seconds_total` | Sums from those returned statistics. |
| `relay_drafted_tokens_total`, `relay_accepted_tokens_total` | Drafted and accepted tokens from those returned statistics. |
| `relay_prompt_tokens_total` | Prompt tokens of those requests, including restored prefix tokens. |
| `relay_cached_prompt_tokens_total` | Their prompt tokens restored from prefix cache. |
| `relay_prefill_tokens_total` | Their prompt tokens not restored from prefix cache. |
| `relay_generation_tokens_total` | Their API completion tokens. |
| `relay_decode_tokens_total` | Their API completion tokens after the first token. |
| `relay_prefill_seconds_total` | Sum of sequence initialization to first token, or finish if no token. |
| `relay_decode_seconds_total` | Sum of first token to finish. |

Only successful, non-disconnected requests for which the engine returned valid
statistics are credited. Stop and length completions are included; errors,
disconnects and requests with `max_tokens: 0` are not. A stop-string
completion that returns no engine statistics is excluded. Token counts follow
the server's usage convention: stop IDs are excluded, hidden tokens count, and
speculative drafts not emitted as output do not count. A completion is
accounted once, regardless of streaming usage events. A connection reset,
response-write failure, or cancellation acted on by the engine counts as a
cancellation. Final accounting does not classify an otherwise completed
request as cancelled merely because it observes TCP EOF.

By default, Nano, Trellis and Flash treat TCP read EOF as a disconnect while
waiting or generating, even with metrics disabled. This cancels abandoned
queued and prefill work, but also stops clients that half-close their write
side while still expecting a response. Set `RELAY_ALLOW_TCP_HALF_CLOSE=1`
at startup to allow those clients: EOF alone will no longer cancel work.
With that opt-in, graceful full closes can remain undetected until a write
fails, or be missed if writes succeed before the disconnect is reported.

The two `relay_live_*` counters include work from requests later cancelled or
failed, and scheduler-emitted tokens are not necessarily delivered to a
client. Speculative drafts not emitted are excluded. Pending local progress is
published about every 250 ms at scheduler boundaries and on job release; long
GPU passes can delay publication. Their delta divided by scrape interval is
aggregate throughput across slots. Phase gauges transition on admission, first
token and release. A stopped request can briefly enter decoding before release.
No cached-prefill live rate is inferred.

The other token counters advance on completion, not during a stream. Delta rates are
completed-request window rates, not live throughput. Timing sums are
per-request wall times, including batch scheduling and contention; prefill
starts **after** admission, image encoding and prefix restoration for Nano and
Trellis; Flash's prefill time begins after dequeue and includes prefix restore.
The decode
token count excludes the first completion token to match the first-token
timing boundary. Concurrent requests overlap, so sums are not GPU busy time.
Rates formed from timing sums describe the completed requests, not aggregate
instantaneous engine throughput. The active/waiting gauges are sampled
independently and can briefly straddle a scheduler transition.

No cache occupancy or free-pool metric is exposed: retained prefix positions
and checkpoints do not establish physical KV pool occupancy.
