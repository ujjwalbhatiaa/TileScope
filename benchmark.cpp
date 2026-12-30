#include "attention.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <string>

using namespace tilescope;
using Clock = std::chrono::steady_clock;

// Convert the top 24 bits explicitly for repeatability across standard libraries.
Input workload(size_t n, size_t d) {
    Input x{n,d,Matrix(n*d),Matrix(n*d),Matrix(n*d)};
    std::mt19937 rng(42);
    for (Matrix* m: {&x.q,&x.k,&x.v})
        for (auto& v: *m) v = float(rng() >> 8) / 8388608.f - 1.f;
    return x;
}

int main(int argc, char** argv) {
    Mask mask;
    if (argc==2 && std::string(argv[1])=="full") mask.causal=false;
    else if (argc==2 && std::string(argv[1])=="local") mask.window=128;
    else if (argc!=1) {
        std::cerr << "Usage: ./bench [full|local]\n";
        return 2;
    }
    const char* mode = mask.window ? "local128" : mask.causal ? "causal" : "full";
    std::cout << "mask,n,d,method,tile,workers,score_bytes,max_abs_error,t1_ms,t2_ms,t3_ms,t4_ms,t5_ms\n";
    for (size_t n: {256,512,1024,2048,4096}) {
        auto x = workload(n,64);
        auto reference = dense(x,mask);
        const std::vector<Plan> plans{{0,1},{16,1},{64,1},{256,1},{64,4}};
        std::vector<std::vector<double>> samples(plans.size());
        std::vector<float> errors(plans.size());
        // Warm up once, then rotate the first implementation across trials.
        for (size_t r=0; r<=5; ++r) {
            for (size_t offset=0; offset<plans.size(); ++offset) {
                size_t k = (offset+r)%plans.size();
                auto p = plans[k];
                auto start = Clock::now();
                auto y = p.tile ? stream(x,mask,p) : dense(x,mask);
                auto finish = Clock::now();
                if (r) samples[k].push_back(std::chrono::duration<double,std::milli>(finish-start).count());
                for (size_t i=0; i<y.size(); ++i) {
                    float err=std::abs(y[i]-reference[i]);
                    if (!(err <= 2e-5f)) throw std::runtime_error("numerical check failed");
                    errors[k]=std::max(errors[k],err);
                }
            }
        }
        for (size_t k=0; k<plans.size(); ++k) {
            auto p=plans[k];
            size_t bytes=sizeof(float)*(p.tile ? p.width(n)*p.threads(n) : n*n);
            std::cout << mode << ',' << n << ',' << x.d << ',' << (p.tile?"stream":"dense")
                      << ',' << p.tile << ',' << p.workers << ',' << bytes << ',' << errors[k];
            for (double t: samples[k]) std::cout << ',' << t;
            std::cout << std::endl;
        }
    }
}
