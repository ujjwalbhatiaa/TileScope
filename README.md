# TileScope

**Can a CPU compute attention without storing a quadratic matrix?** TileScope runs two C++17 implementations side by side and lets you inspect their score storage, latency and numerical differences. No model weights, GPU or Python packages required.

![Dense and streaming score storage for a 4096-token sequence](overview.svg)

**Try it in 30 seconds.** Download the repository, unzip it and open [index.html](index.html) in a browser. Choose a mask, change context length, then step through the last query. All 375 timed trials are embedded in the report. It works offline.

## What changed at 4,096 tokens?

One head, 64 features, causal mask, synthetic FP32 data. Each time below is the median of five timed runs on an arm64 Mac with Apple Clang 21.0.0, Darwin 27.3.0 and `-O3`.

| Implementation | Workers | Score storage | Median | Max absolute difference from dense |
|---|---:|---:|---:|---:|
| Materialized | 1 | 64 MiB | 137.68 ms | Reference |
| Streaming, 64 keys | 1 | 256 B | 133.37 ms | 1.79 × 10⁻⁷ |
| Streaming, 64 keys | 4 | 1 KiB | 37.14 ms | 1.79 × 10⁻⁷ |

The main single-worker result is the space saving. At 256 tokens the same streaming plan was slightly slower than dense (0.55 vs 0.54 ms). Going from one streaming worker to four gave **3.59×** throughput at 4,096 tokens. That comparison isolates parallelism with the same tile size. The dense baseline is single-threaded.

Score storage counts float elements in the allocated score arrays. Q, K, V and output contribute another 4 MiB in every 4,096-token plan. These figures exclude thread stacks, runtime state, allocator overhead and the benchmark's comparison copy. They do not measure peak process memory.

## Reproduce

Use a C++17 compiler with threads and Make. Python 3.9+ builds the report. Node 18+ runs the optional report logic tests.

```sh
make test                  # independently check both kernels
make sanitize              # AddressSanitizer and UndefinedBehaviorSanitizer
make bench
./bench                    # causal CSV to stdout
./bench full               # bidirectional
./bench local              # causal, last 128 keys including the current one
python3 report.py          # rebuild index.html from the three recorded CSVs
node report.test.js        # exercise 60 display settings
```

Run `make report` to **replace the recorded CSVs and HTML** with a fresh experiment on your own machine. The README table describes the original run. Expect timings to vary.

### Use the header

```cpp
#include "attention.hpp"
#include <iostream>

int main() {
    using namespace tilescope;
    Input x{3, 1, {0,0,0}, {1,2,3}, {2,4,9}};
    auto y = stream(x, Mask{true, 0}, Plan{2, 1});
    for (float value : y) std::cout << value << ' ';  // 2 3 5
}
```

Inputs are nonempty row-major N × D arrays. Use finite values with representable FP32 intermediates. A window of zero removes the distance limit. A positive window requires a causal mask. The worker count includes the caller and is capped at N. Requests outside 1–256 workers are rejected.

## Why tile boundaries preserve the result

For a single query, each score is the scaled dot product of the query and one visible key. Keep three quantities for all keys visited so far.

- **m** is the largest score seen.
- **L** is the sum of weights exp(score − m).
- **A** is the sum of those weights times their value vectors, accumulated directly into the output row.

When a tile raises the maximum from m to m′, multiply both L and A by exp(m − m′). Now all prior terms use the same origin as the incoming weights. Add the new terms, discard the tile and divide A by L once at the end. This is the same softmax in exact arithmetic. Floating-point operation order changes, so the tests use an absolute tolerance.

For example, if the old maximum is 2 and the next tile contains a 5, the previous contributions shrink by exp(−3). Updating only the denominator would silently corrupt every output feature. The late-maximum test in [tests.cpp](tests.cpp) exercises that failure.

[attention.hpp](attention.hpp) masks keys before the dot product. Each worker claims four query rows at a time through an atomic cursor, which spreads the expensive tail of a causal sequence across workers. Threads own disjoint output rows and private scratch buffers. There is no cross-thread reduction.

| Path | Score array elements | Dot product and weighted sum work |
|---|---:|---:|
| Dense | N² | O(N²D) |
| Streaming | workers × min(tile, N) | O(N²D) |
| Streaming with window W | workers × min(tile, N) | O(N min(W, N) D) |

The dense implementation deliberately allocates the complete matrix even for masked rows. A row-at-a-time baseline would need only O(N) score storage. Blocking keys bounds that buffer further. Full and causal attention still require quadratic arithmetic.

## Evidence and limits

- [benchmark.cpp](benchmark.cpp) seeds MT19937 with 42 for each length and maps its top 24 bits to [−1, 1). Each plan gets one warm-up. The timed order rotates to put every plan first once. Allocation, initialization and thread launch are included. Workload generation and validation are outside the timer.
- [Causal](results.csv), [full](full.csv) and [128-key window](local.csv) data cover five lengths, five plans and three masks. Every timed output was checked against dense with a 2 × 10⁻⁵ absolute error limit. The largest recorded difference was 2.24 × 10⁻⁷. The raw trials retain outliers.
- [Tests](tests.cpp) use a separate long-double implementation for 200 seeded shape and mask combinations, plus explicit edge cases, causal isolation, malformed input and deterministic thread-count comparisons. On some platforms long double has double precision.
- This is a single-head CPU forward pass. It does not measure model serving, backpropagation, GPU performance or speed relative to optimized BLAS or framework kernels. A useful next experiment would compare a packed triangular baseline and a vectorized multi-query block on the same hardware.

### Background and provenance

The algorithm draws on [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) and the tiling idea in [FlashAttention](https://arxiv.org/abs/2205.14135). The implementation uses a single query row at a time and runs on a CPU. No external kernel, model or dataset is bundled.

Developed with AI assistance from OpenAI Codex, including implementation, tests and documentation. Benchmark numbers come from executing the included code.
