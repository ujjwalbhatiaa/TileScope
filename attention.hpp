#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace tilescope {
using Matrix = std::vector<float>;

struct Input {
    size_t n, d;
    Matrix q, k, v;
    // Inputs are finite row-major matrices. Dot products must fit in float.
    void validate() const {
        if (!n || !d || n > q.max_size() / d ||
            q.size() != n*d || k.size() != n*d || v.size() != n*d)
            throw std::invalid_argument("expected three nonempty N x D matrices");
    }
};

struct Mask {
    bool causal = true;
    size_t window = 0; // 0 includes the whole past
    size_t begin(size_t i) const { return window && i >= window ? i+1-window : 0; }
    size_t end(size_t i, size_t n) const { return causal ? i+1 : n; }
    void validate() const {
        if (!causal && window) throw std::invalid_argument("window requires causal attention");
    }
};

inline float score(const Input& x, size_t i, size_t j, float scale) {
    const float *q = &x.q[i*x.d], *k = &x.k[j*x.d];
    float sum = 0;
    for (size_t t=0; t<x.d; ++t) sum += q[t] * k[t];
    return sum * scale;
}

inline void add(float* dst, const float* src, float weight, size_t d) {
    for (size_t t=0; t<d; ++t) dst[t] += weight * src[t];
}

// Materialize a score matrix, normalize in place, then multiply by V.
// Both algorithms skip masked dot products and use identical float arithmetic there.
inline Matrix dense(const Input& x, Mask mask = {}) {
    x.validate();
    mask.validate();
    const auto n=x.n, d=x.d;
    if (n > Matrix().max_size()/n) throw std::length_error("score matrix too large");
    Matrix scores(n*n), out(n*d);
    const float scale = 1/std::sqrt(float(d));
    for (size_t i=0; i<n; ++i) {
        float* row = &scores[i*n];
        const size_t lo = mask.begin(i), hi = mask.end(i,n);
        for (size_t j=lo; j<hi; ++j) row[j] = score(x,i,j,scale);
        float peak = *std::max_element(row+lo,row+hi), sum = 0;
        for (size_t j=lo; j<hi; ++j) sum += (row[j] = std::exp(row[j]-peak));
        for (size_t j=lo; j<hi; ++j) row[j] /= sum;
    }
    for (size_t i=0; i<n; ++i)
        for (size_t j=mask.begin(i); j<mask.end(i,n); ++j)
            add(&out[i*d], &x.v[j*d], scores[i*n+j], d);
    return out;
}

struct Plan {
    size_t tile = 64, workers = 1;
    void validate() const {
        if (!tile || !workers || workers>256) throw std::invalid_argument("invalid tile or worker count");
    }
    size_t width(size_t n) const { return std::min(tile,n); }
    size_t threads(size_t n) const { return std::min(workers,n); }
};

namespace detail {
// The output row doubles as the running numerator. Each tile may raise
// the maximum, so the old denominator AND numerator need the same correction.
inline void row(const Input& x, Mask mask, size_t i, float scale, Matrix& scratch, float* out) {
    const size_t hi = mask.end(i,x.n);
    float peak = -std::numeric_limits<float>::infinity(), sum = 0;
    for (size_t start = mask.begin(i); start < hi; ) {
        size_t count = std::min(hi-start, scratch.size());
        float next = peak;
        for (size_t j=0; j<count; ++j) {
            scratch[j] = score(x,i,start+j,scale);
            next = std::max(next, scratch[j]);
        }
        if (next > peak) {
            float correction = std::exp(peak-next);
            sum *= correction;
            for (size_t t=0; t<x.d; ++t) out[t] *= correction;
            peak = next;
        }
        for (size_t j=0; j<count; ++j) {
            float w = std::exp(scratch[j]-peak);
            sum += w;
            add(out, &x.v[(start+j)*x.d], w, x.d);
        }
        start += count;
    }
    for (size_t t=0; t<x.d; ++t) out[t] /= sum;
}
} // namespace detail

inline Matrix stream(const Input& x, Mask mask = {}, Plan p = {}) {
    x.validate();
    mask.validate();
    p.validate();
    Matrix out(x.n*x.d);
    const size_t workers=p.threads(x.n);
    std::vector<Matrix> buffers(workers);
    for (auto& b: buffers) b.resize(p.width(x.n));
    const float scale = 1/std::sqrt(float(x.d));
    std::atomic<size_t> cursor{0};
    // Late causal rows are more expensive. Claim small chunks dynamically.
    auto run = [&](size_t id) {
        for (;;) {
            size_t first = cursor.fetch_add(4, std::memory_order_relaxed);
            if (first >= x.n) return;
            for (size_t i=first; i<std::min(x.n, first+4); ++i)
                detail::row(x,mask,i,scale,buffers[id],&out[i*x.d]);
        }
    };
    std::vector<std::thread> pool;
    try {
        for (size_t i=1; i<workers; ++i) pool.emplace_back(run,i);
    } catch (...) {
        for (auto& t: pool) t.join();
        throw;
    }
    run(0);
    for (auto& t: pool) t.join();
    return out;
}
} // namespace tilescope
