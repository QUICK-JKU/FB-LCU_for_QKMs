/**
 * Runner for sampling algorithm for error study
 */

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
    const std::string pairs_path = argv[1];
    const std::string out_path = argv[2];

    // S grid: CLI args, or default powers of two 2048 .. 2^22.
    std::vector<long long> S_grid;
    if (argc >= 4) {
        for (int i = 3; i < argc; ++i) S_grid.push_back(std::atoll(argv[i]));
    } else {
        for (long long S = 2048; S <= (1LL << 22); S *= 2) S_grid.push_back(S);
    }

    const double delta = 1.0;  // integer features: the grid is exact.
    std::vector<Pair> pairs = read_pairs(pairs_path);

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(out, "pair_id,S,k_hat\n");

    for (const Pair& p : pairs) {
        // Build phixtables and then run sampling for each given gridpoint
        PhiXEval hx(p.x, delta, true);
        PhiXEval hxp(p.xp, delta, true);
        const unsigned long long seed = 5451542 + (unsigned long long)p.id;
        for (long long S : S_grid) {
            const KernelSamplingResult r = kernel_sampled(hx, hxp, (std::size_t)S, seed);
            std::fprintf(out, "%lld,%lld,%.10f\n", p.id, S, r.kernelv_unbiased);
            std::fflush(out);
            std::fprintf(stderr, "  pair %2lld S=%-8lld k_hat=%.6f\n",
                         p.id, S, r.kernelv_unbiased);
        }
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    return 0;
}
