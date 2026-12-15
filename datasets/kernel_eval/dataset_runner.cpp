/**
 * Runner for kernel evaluation using the sampling based estimator.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sampling_simulation.h"

namespace {

struct Pair {
    long long id = 0;
    int n = 0;
    std::vector<double> x, xp;
};

std::vector<Pair> read_pairs(const std::string& path) {
    // Reads input pairs into vector of pair structs (each pair is two vectors with id)
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);

    std::string header;
    std::getline(f, header);
    std::stringstream hs(header);
    std::string tok;
    int n_fields = 0;
    while (std::getline(hs, tok, ',')) ++n_fields;
    const int n = (n_fields - 2) / 2;

    std::vector<Pair> pairs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ls(line);
        std::string field;
        Pair p;
        std::getline(ls, field, ',');
        p.id = std::atoll(field.c_str());
        std::getline(ls, field, ',');
        p.n = std::atoi(field.c_str());
        p.x.resize(p.n);
        p.xp.resize(p.n);
        for (int i = 0; i < p.n; ++i) {
            std::getline(ls, field, ',');
            p.x[i] = std::strtod(field.c_str(), nullptr);
        }
        for (int i = 0; i < p.n; ++i) {
            std::getline(ls, field, ',');
            p.xp[i] = std::strtod(field.c_str(), nullptr);
        }
        pairs.push_back(std::move(p));
    }
    return pairs;
}

}  

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s <pairs.csv> <out.csv> <T> <delta> "
                     "[seed_base]\n",
                     argv[0]);
        return 1;
    }
    const std::string pairs_path = argv[1];
    const std::string out_path = argv[2];
    const long long S = std::atoll(argv[3]);
    const double delta = std::strtod(argv[4], nullptr);

    unsigned long long seed_base = 1012154ull;

    std::vector<Pair> pairs = read_pairs(pairs_path);

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(out, "pair_id,S,delta,k_hat,W,Wp,t_ms\n");

    for (const Pair& p : pairs) {
        const auto t0 = std::chrono::steady_clock::now();
        // Build the phix tables once (O(n W)).
        PhiXEval hx(p.x, delta, true);
        PhiXEval hxp(p.xp, delta, true);
        const unsigned long long seed = seed_base + (unsigned long long)p.id;


        const KernelSamplingResult r =
            kernel_sampled(hx, hxp, (std::size_t)S, seed);
        const double t_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(out, "%lld,%lld,%.6g,%.10f,%lld,%lld,%.3f\n",
                     p.id, S, delta, r.kernelv_unbiased, r.K, r.Kp, t_ms);
        std::fflush(out);
        std::fprintf(stderr, "  pair %2lld T=%-8lld k_hat=%.6f  "
                             "(M=%lld Mp=%lld) %.1f ms\n",
                     p.id, S, r.kernelv_unbiased, r.K, r.Kp, t_ms);
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    return 0;
}
