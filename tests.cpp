#include "attention.hpp"
#include <iostream>
#include <random>

using namespace tilescope;
namespace {
size_t checks = 0;
void require(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
    ++checks;
}

template<class Fn> void rejects(Fn fn) {
    try { fn(); } catch (const std::invalid_argument&) { ++checks; return; }
    throw std::runtime_error("accepted invalid input");
}

// Independent oracle. Enumerate every key, decide visibility separately,
// accumulate in long double and normalize before the weighted reduction.
Matrix oracle(const Input& x, Mask m) {
    Matrix result;
    for (size_t i=0; i<x.n; ++i) {
        std::vector<long double> logits(x.n,-INFINITY);
        for (size_t j=0; j<x.n; ++j) {
            if ((m.causal && j>i) || (m.window && i-j>=m.window)) continue;
            long double value=0;
            for (size_t t=0; t<x.d; ++t)
                value += static_cast<long double>(x.q[i*x.d+t])*x.k[j*x.d+t];
            logits[j] = value/std::sqrt(static_cast<long double>(x.d));
        }
        auto maximum = *std::max_element(logits.begin(),logits.end());
        long double denom=0;
        for (auto& v: logits) denom += (v=std::exp(v-maximum));
        for (size_t t=0; t<x.d; ++t) {
            long double v=0;
            for (size_t j=0; j<x.n; ++j) v += logits[j]/denom*x.v[j*x.d+t];
            result.push_back(float(v));
        }
    }
    return result;
}

void near(const Matrix& a, const Matrix& b) {
    require(a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin(),
        [](float x,float y){return std::abs(x-y) <= 2e-5f;}), "oracle mismatch");
}

void examples() {
    Input x{4,1,{0,0,0,0},{1,2,3,4},{1,3,5,7}};
    near(stream(x),{1,2,3,4});
    near(stream(x,{true,2}),{1,2,4,6});
    near(stream(x,{false,0}),{4,4,4,4});
    near(stream(x,{true,1}),x.v);
    x.q={1,1,1,1};
    x.k={-2000,-1000,1000,1001};
    near(stream(x,{}, {1,2}),oracle(x,{}));
    near(stream(x,{false,0},{2,1}),oracle(x,{false,0}));
    x.k={1,2,3,4};
    auto before=stream(x);
    x.v.back()=500;
    x.k.back()=800;
    auto after=stream(x);
    require(std::equal(before.begin(),before.end()-1,after.begin()),"future token leaked");
    require(before.back()!=after.back(),"future perturbation had no effect");
    rejects([&]{stream(x,{}, {0,1});});
    rejects([&]{stream(x,{}, {5,0});});
    rejects([&]{stream(x,{}, {1,257});});
    rejects([&]{dense(x,{false,2});});
    rejects([&]{stream(x,{false,1});});
    rejects([]{dense(Input{});});
    x.v.pop_back();
    rejects([&]{stream(x);});
    x.n=std::numeric_limits<size_t>::max();
    x.d=2;
    rejects([&]{dense(x);});
}

void differential() {
    std::mt19937 rng(827);
    for (size_t n: {1,2,7,16,17,33,65,127}) {
        for (size_t d: {1,3,16,31,64}) {
            Input x{n,d,Matrix(n*d),Matrix(n*d),Matrix(n*d)};
            for (auto m: {&x.q,&x.k,&x.v})
                for (auto& v: *m) v=float(int(rng()%4001)-2000)/1000;
            for (Mask mask: {Mask{}, Mask{false,0}, Mask{true,1}, Mask{true,7}, Mask{true,200}}) {
                auto expected=oracle(x,mask);
                near(dense(x,mask),expected);
                for (size_t tile: {1,3,16,64,200}) near(stream(x,mask,{tile,1}),expected);
                auto parallel=stream(x,mask,{7,4});
                near(parallel,expected);
                require(parallel==stream(x,mask,{7,1}),"thread count changed result");
            }
        }
    }
}
} // namespace

int main() {
    examples();
    differential();
    std::cout << checks << " checks passed across 200 seeded shape/mask cases and edge tests\n";
}
