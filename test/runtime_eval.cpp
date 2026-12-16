/**
 * Entrypoint for runtime evaluation of the cpp implementations
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "exact_simulation.h"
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

    // reused csv handling
    // header: pair_id,n,x1,...,xn,xp1,...,xpn
    std::stringstream hs(header);
    std::string tok;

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

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  

int main(int argc, char** argv) {
    // <pairs.csv> <out.csv> [eps] [eta]
    const std::string pairs_path = argv[1];
    const std::string out_path = argv[2];
    const double eps = (argc >= 4) ? std::strtod(argv[3], nullptr) : 0.05;
    const double eta = (argc >= 5) ? std::strtod(argv[4], nullptr) : 0.05;
    const bool run_exact = (argc < 6) || (std::atoi(argv[5]) != 0);
    const double delta = 1.0;  // integer features: the grid is exact.

    std::vector<Pair> pairs = read_pairs(pairs_path);
    const long long S = samples_needed(eps, eta);
    std::fprintf(stderr, "loaded %zu pairs; delta=1 eps=%.4g eta=%.4g -> S=%lld run_exact=%d\n",
                 pairs.size(), eps, eta, S, (int)run_exact);

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(out, "pair_id,n,W,Wp,S,k_cpp_exact,t_cpp_exact_ms,k_cpp_fast,t_cpp_fast_ms\n");

    for (std::size_t pi = 0; pi < pairs.size(); ++pi) {
        const Pair& p = pairs[pi];

        PhiXEval hx(p.x, delta, true);
        PhiXEval hxp(p.xp, delta, true);

        // Deterministic dequantized kernel, O(W^4) (skipped when run_exact == 0).
        double k_exact = std::nan("");
        double t_exact = 0.0;
        if (run_exact) {
            const double t0 = now_ms();
            k_exact = iqp_kernel_simulated(p.x, p.xp, delta);
            t_exact = now_ms() - t0;
        }

        // Table-sampled kernel at estimated shot num.
        const double t2 = now_ms();
        const KernelSamplingResult r = kernel_sampled(
            hx, hxp, static_cast<std::size_t>(S),
            12345ull + static_cast<unsigned long long>(p.id));
        const double t3 = now_ms();

        std::fprintf(out, "%lld,%d,%lld,%lld,%lld,%.10f,%.3f,%.10f,%.3f\n",
                     p.id, p.n, hx.M, hxp.M, S,
                     k_exact, t_exact, r.kernelv_unbiased, t3 - t2);
        std::fflush(out);
        std::fprintf(stderr, "  [%zu/%zu] n=%d W=%lld Wp=%lld  exact %.3f ms  fast %.3f ms\n",
                     pi + 1, pairs.size(), p.n, hx.M, hxp.M, t_exact, t3 - t2);
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    return 0;
}
