---
paths:
  - "benchmarks/**"
  - "docs/dev/benchmarks.rst"
  - "modal_app.py"
  - "docs/benchmarks/**"
  - ".github/workflows/benchmark.yml"
---

# Benchmarks

- Every benchmark here runs on Modal, never locally, and measures only the production artifacts on the volume. A benchmark that reads the server's code or artifacts belongs here, even when it also reads the library's; one that reads only the library's belongs in `alphauniverse`.
- `text_search_quality` chooses methods on its development half; its sealed half runs once, when the user asks.
- If the code under test needs artifacts the volume does not hold yet, name the `generate_*` jobs that build them, in order, and wait for the user to ask for that build: they write to the volume the deployed app serves from.
- A pull request whose goals list a run posts it on the pull request: the workflow run's link in the description, the report in a collapsed comment. It commits no report. After a round of such pull requests, one docs pull request reruns the scripts on `main` and replaces the reports.
- A change expected to affect performance lists a benchmark run among the goals in its issue, and agreeing to the goals is the user asking for that run. Otherwise a benchmark run happens only when the user asks. It is started by hand, with `modal run` or from the Benchmark workflow, never by a push, a pull request or a schedule.
- The pattern follows Modal's benchmarking tool, [`stopwatch`](https://github.com/modal-labs/stopwatch): `modal run` starts an ephemeral copy of the serving function from the checked-out source, and a client in a separate container sends it requests. The server takes its image, CPU, memory and concurrency from `fastapi_app`'s definition, so the two cannot drift.
- Latency is measured by that client, so it includes Modal's ingress but not the network of whoever started the run.
- Cold and warm are separate measurements. Cold is a request to a freshly started container; warm discards its warm-up requests, then reports p50, p95 and the run count.
- A run's report records the commits, the dataset revision, the server's CPU, memory and concurrency settings from the constants `fastapi_app` is defined with, the thread configuration, the CPU identity of each container it ran in, the date, and the peak memory and end-of-run resident split of every process that runs the measured work, except `backend_performance`'s server, which its client cannot read.
- Compare memory with a container's limit through `resident_anonymous_mib`: pages of memory-mapped files do not count against Modal's limit.
- `docs/dev/benchmarks.rst` draws every figure from the reports in `docs/benchmarks/` when the docs build, and names each report's commit and date; it never types a figure. It does not show figures from code that no longer exists.
- Committing a report is the only step that updates the page: each script's plot, a function in `docs/benchmark_plots.py` that `docs/dev/benchmarks.rst` calls, reads only its report's keys and shows whatever the report holds. A change to a script that renames or drops a key its plot reads updates the plot in the same pull request, and the docs build in CI checks it against the committed report.
