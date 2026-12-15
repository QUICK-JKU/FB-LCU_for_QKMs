/**
 * Reads pairs x, x' from supplied csv and runs the sampling-based kernel
 * simulation (sampling_simulation.h).
 *
 * Input pairs
 *   pair_id,n,x1,...,xn,xp1,...,xpn
 * Output results
 *   pair_id,n,k_simulated
 *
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
    // Reads input pairs into vector of pair structs (each pair is two vectors with id)
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string header;
    std::getline(f, header);
    // header: pair_id,n,x1,...,xn,xp1,...,xpn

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

}  // namespace

int main(int argc, char** argv) {
    // Reads pairs from csv - outputs results so they can be compared in python
    const std::string pairs_path = argv[1];
    const std::string out_path = argv[2];
    const double delta = (argc >= 4) ? std::strtod(argv[3], nullptr) : 1.0;
    const double eps = (argc >= 5) ? std::strtod(argv[4], nullptr) : 0.05;
    const double eta = (argc >= 6) ? std::strtod(argv[5], nullptr) : 0.01;
    const unsigned long long seed =
        (argc >= 7) ? std::strtoull(argv[6], nullptr, 10) : 45454545ull;

    std::vector<Pair> pairs = read_pairs(pairs_path);
    std::fprintf(stderr, "loaded %zu pairs; delta=%.4g eps=%.4g eta=%.4g seed=%llu\n",
                 pairs.size(), delta, eps, eta, seed);

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(out, "pair_id,n,k_simulated\n");

    // Run simulation and write output
    for (std::size_t pi = 0; pi < pairs.size(); ++pi) {
        const Pair& p = pairs[pi];
        const double k = iqp_kernel(p.x, p.xp, eps, eta, delta, true, seed + 101ull * (unsigned long long)(p.id + 1));
        std::fprintf(out, "%lld,%d,%.15f\n", p.id, p.n, k);
        std::fflush(out);
        std::fprintf(stderr, "  [%zu/%zu] n=%d  k_simulated=%.10f\n",
                     pi + 1, pairs.size(), p.n, k);
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    return 0;
}