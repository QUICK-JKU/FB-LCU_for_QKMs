
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <omp.h>

using Complex = std::complex<double>;


// for result saving
struct KernelSamplingResult {
    Complex A{0, 0};
    double se_A = 0.0;
    double kernelv = 0.0;
    double kernelv_unbiased = 0.0;
    double se_kernel = 0.0;
    long long S = 0;
    long long K = 0;
    long long Kp = 0;
};

/**
 * Contains setup, sampling + fixed evaulation for expressions of the form <b|phi(x)>
 */
class PhiXEval {
public:

    std::size_t n;
    double delta;
    std::vector<double> x;
    std::vector<long long> d;
    std::vector<double> h;
    std::vector<long long> R;
    long long M;
    double theta; // for rescaling with pennylane convention
    std::vector<Complex> T0; // T_0(nu)
    std::vector<std::vector<double>> Pdist;

    PhiXEval(const std::vector<double>& x, double delta, bool round_weights)
        : n(x.size()), delta(delta), x(x), d(n), h(n), R(n + 1, 0) {
        /**
         * n num features
         * delta grid spacing
         * x feature vector
         * d features on grid (rounded in constructor)
         * h lin rotation angle (pennylane convention)
         */

        long long Wll = 0;
        // Round features and infer M
        for (std::size_t i = 0; i < n; ++i) {
            d[i] = std::llround(x[i] / delta);
            if (!round_weights && std::abs((double)d[i] * delta - x[i]) > 1e-9) {
                throw std::invalid_argument(
                    "x is not on the grid delta; pass round_weights=true to round");
            }
            Wll += std::llabs(d[i]);
            h[i] = 0.5 * x[i];
        }
        M = Wll;

        theta = 0.25; // Pennylane convention rescaling

        // Number of "active" nus
        for (long long t = (long long)n - 1; t >= 0; --t) {
            R[t] = R[t + 1] + std::llabs(d[t]);
        }

        // T_0(nu) base cases for recursion = e^(i delta nu)^2
        // Algorithm only stores M+1 of those (instead of M+1) since not all of them will be nonzero
        T0.resize(M + 1);
        for (std::size_t j = 0; j <= (std::size_t)M; ++j) {
            const double v = 2.0 * (double)j - (double)M;
            T0[j] = std::exp(Complex(0.0, theta * (delta * v) * (delta * v)));
        }

        // Pdist[t] = R_t(nu): distribution of nu = sum_{i>=t} d_i r_i over
        // r_i = +-1 (sums to 1).  Built by the R-recursion
        //   R_{t-1}(nu) = 1/2 [R_t(nu - d_t) + R_t(nu + d_t)],
        // starting from R_n(0) = 1 (the empty sum).

        // Pdist[t] = distribution of v = sum_{i>=t} d_i z_i (sums to 1).

        // R(nu) recursive evaluation step (can be done before sampling)
        // Saved as Pdist with only as many values as can be nonzero/reached
        // Index translation nu = 2*j - sum of later d_i
        Pdist.resize(n + 1);
        Pdist[n] = {1.0};
        for (long long l = (long long)n - 1; l >= 0; --l) {
            const std::size_t shift = (std::size_t)std::llabs(d[l]); // next stepsize decides how far away it could step
            const std::vector<double>& later = Pdist[l + 1]; // l+1 step

            Pdist[l].assign(later.size() + shift, 0.0);

            for (std::size_t j = 0; j < later.size(); ++j) {
                Pdist[l][j] += 0.5 * later[j];
                Pdist[l][j + shift] += 0.5 * later[j];
            }
        }
    }

    struct WalkResult {
        std::vector<int8_t> spins;  // count*n, +-1 (empty for evaluate)
        std::vector<double> logp;   // count: log |<b|phi(x)>|^2
        std::vector<double> phase;  // arg <b|phi(x)> (without the middle-phase factor exp(i (x.s+(x.s)^2)))
    };

    // Evaluation of the recursion for sampling
    // Instead of the overlap, we compute the log of its magnitude and the phase
    // for numerical stability reasons
    // Draws "count" bitstrings from p(b) = |<b|phi(x)>|^2
    // returns the bitstrings in spin-var convention
    // returns log |<b|phi(x)>|^2 and arg <b|phi(x)> per sample.
    WalkResult sample(std::size_t count, unsigned long long seed) const {
        WalkResult out;
        out.spins.assign(count * n, 0);
        out.logp.assign(count, 0.0);
        out.phase.assign(count, 0.0);

        run_blocks(count, seed, true, std::vector<int8_t>{},
                   &out.spins, out.logp, out.phase);
        return out;
    }

    // Evaluation of the recursion only for computing overlap
    // Sampling is assumed to be done already and the bistring is supplied 
    // as spin variables
    WalkResult evaluate(const std::vector<int8_t>& spins) const {
        const std::size_t count = spins.size() / n;
        WalkResult out;
        out.logp.assign(count, 0.0);
        out.phase.assign(count, 0.0);
        run_blocks(count, 0, false, spins, nullptr,
                   out.logp, out.phase);
        return out;
    }


private:
    // Runs recursive evaluation/sampling. 
    // Process is divided into blocks for openmp parallelization
    void run_blocks(std::size_t count, unsigned long long seed, bool draw,
                    const std::vector<int8_t>& spins_in,
                    std::vector<int8_t>* spins_out,
                    std::vector<double>& logp_out,
                    std::vector<double>& phase_out) const {

        // Blocks split up depending on count and then distributed accross threads
        // We try to get at least 16 blocks so they can be parallized with 16 cores                
        const std::size_t n_blocks = std::max<std::size_t>(16, count / 64);
        std::vector<std::pair<std::size_t, std::size_t>> blocks;  // (offset, rows)
        const std::size_t base = count / n_blocks;
        const std::size_t rem = count % n_blocks;
        std::size_t offset = 0;

        // Splitting and recording of offset/rows mapping of the blocks
        for (std::size_t b = 0; b < n_blocks; ++b) {
            const std::size_t rows = base + (b < rem ? 1 : 0);
            if (rows > 0) blocks.push_back({offset, rows});
            offset += rows;
        }

        // Parallel evaluation/sampling
        #pragma omp parallel for schedule(dynamic)
        for (long long bi = 0; bi < (long long)blocks.size(); ++bi) {
            // Block for this thread
            const std::size_t off = blocks[bi].first;
            const std::size_t rows = blocks[bi].second;


            std::vector<int8_t> blk_spins; // Output sample bitvectors for the whole block
            std::vector<double> blk_logp, blk_phase; // Output phases + log magnitutes for the whole block
            const int8_t* given = draw ? nullptr : &spins_in[off * n];

            // Recursive formula for one block
            walk_block(given, rows, seed + off, draw ? &blk_spins : nullptr,
                       blk_logp, blk_phase);
            // Output writing
            for (std::size_t c = 0; c < rows; ++c) {
                logp_out[off + c] = blk_logp[c];
                phase_out[off + c] = blk_phase[c];
                if (draw) {
                    std::memcpy(&(*spins_out)[(off + c) * n], &blk_spins[c * n], n);
                }
            }
        }
    }

    // One block of `rows` bit strings through the n-step table recursion.
    // If given_spins is non-null, follow those bitstrings (evaluate mode); 
    // Otherwise draw them new and return them 
    // The T-table T_l(nu) (paper Eq. "T recursion") is stored column-major per
    // sample: index = v * rows + c, where row v corresponds to the lattice
    // point nu = 2v - R[t+1] at step t (only the first R[t+1]+1 rows are
    // active).  The weight table R_l(nu) (paper Eq. "R recursion") is Pdist.
    // Numerical-stability adaptation (not in the paper's algorithm): the
    // amplitudes |T_l(nu)| decay exponentially, so after each bit draw the
    // chosen branch is rescaled by 1/sqrt(M0+M1) to keep entries order-one;
    // the discarded factors are accumulated in logp, which at the end equals
    // log |T_n(0)|^2 = log |<b|phi(x)>|^2 (up to the middle-phase factor).
    void walk_block(const int8_t* given_spins, std::size_t rows,
                    unsigned long long rng_seed,
                    std::vector<int8_t>* out_spins,
                    std::vector<double>& out_logp,
                    std::vector<double>& out_phase) const {

        const bool draw = (given_spins == nullptr);
        out_logp.resize(rows);
        out_phase.resize(rows);
        if (draw && out_spins) out_spins->resize(rows * n);
        const std::size_t V0 = (std::size_t)M + 1;
        // Table for recursion over T_l
        // Adressing as: v*rows + c - with v being the coordinate in the recursion 
        // and c being the identifier to which sample it belongs
        // c is used as ending coordinate since we loop it as innermost loops in the implementation below
        // mapping v to R_l(nu): v = (nu + R[t+1]) / 2
        std::vector<Complex> table(V0 * rows); 
        for (std::size_t c = 0; c < rows; ++c) {
            for (std::size_t v = 0; v < V0; ++v) table[v * rows + c] = T0[v];
        }

        // scratch space for the branch for smapling = 1
        std::vector<Complex> work_a(V0 * rows);
        std::vector<double> M0(rows, 0.0), M1(rows, 0.0); // marginal probabilities
        std::vector<double> logp(rows, 0.0); // returned log probabilities
        std::vector<double> scale(rows, 0.0); // per sampler rescale for numerical stability
        std::vector<char> take0(rows, 0); // taken bit
        std::mt19937_64 rng(rng_seed); 
        std::uniform_real_distribution<double> dist(0.0, 1.0);

        for (std::size_t t = 0; t < n; ++t) {
            const long long dval = d[t];
            const long long ad = std::llabs(dval);

            // Indexing resolution for block/row indexing
            const std::size_t plus = (std::size_t)((ad + dval) / 2);
            const std::size_t minus = (std::size_t)((ad - dval) / 2);
            const std::size_t Psize = (std::size_t)R[t + 1] + 1; // number of active nu's
            const std::vector<double>& P = Pdist[t + 1]; // factors for weighting (R_l)
            const Complex eip = std::exp(Complex(0.0, h[t]));
            const Complex eim = std::exp(Complex(0.0, -h[t]));

            // Recursive evaluation for T
            for (std::size_t j = 0; j < Psize; ++j) {
                // Left and right branches (indexing)
                const std::size_t srcp = (plus + j) * rows;
                const std::size_t srcm = (minus + j) * rows;
                const std::size_t dst = j * rows;
                for (std::size_t c = 0; c < rows; ++c) {
                    // Evaluation of branches and update/cache for next step
                    const Complex a = 0.5 * eip * table[srcp + c];
                    const Complex b = 0.5 * eim * table[srcm + c];
                    table[dst + c] = a + b;
                    work_a[dst + c] = a - b;
                }
            }

            // Marginal probabilities
            // M0 is temporary marginal for b_t = 0
            // M1 is temporary marginal for b_t = 1
            std::fill(M0.begin(), M0.end(), 0.0);
            std::fill(M1.begin(), M1.end(), 0.0);
            for (std::size_t j = 0; j < Psize; ++j) {
                const double w = P[j];
                const std::size_t base = j * rows;
                for (std::size_t c = 0; c < rows; ++c) {
                    const double ar = table[base + c].real();
                    const double ai = table[base + c].imag();
                    M0[c] += w * (ar * ar + ai * ai);
                    const double br = work_a[base + c].real();
                    const double bi = work_a[base + c].imag();
                    M1[c] += w * (br * br + bi * bi);
                }
            }

            // Draw (sample mode) or follow (evaluate mode) the bit b_t from the
            // exact conditional probability p_tilde(b_t | b_1..b_{t-1}) =
            // M / (M0 + M1) (chain rule).  Record the rescale factor and the
            // logp increment log(M / (M0+M1)) -- their product telescopes to
            // |T_n(0)|^2 = |<b|phi(x)>|^2.

            // Draw bit (if in sampling mode)
            // probability is evaluated as M / (M0 + M1) (this saves summing over nu)
            for (std::size_t c = 0; c < rows; ++c) {
                const double both = M0[c] + M1[c];
                bool t0;
                if (draw) {
                    // sampling
                    t0 = (dist(rng) * both < M0[c]);
                } else {
                    // eval
                    t0 = (given_spins[c * n + t] == 1);
                }

                take0[c] = t0 ? 1 : 0;
                if (draw && out_spins) (*out_spins)[c * n + t] = t0 ? 1 : -1;
                const double M = t0 ? M0[c] : M1[c];

                // saves 1/sqrt(prob) scale - will be applied later
                scale[c] = (M > 0.0) ? 1.0 / std::sqrt(M) : 0.0;
                if (M > 0.0) {
                    logp[c] += std::log(M / (both > 0.0 ? both : 1.0));
                } else {
                    logp[c] = -std::numeric_limits<double>::infinity();
                }
            }

            // Rescale table values (does not affect phase)
            for (std::size_t j = 0; j < Psize; ++j) {
                const std::size_t base = j * rows;
                for (std::size_t c = 0; c < rows; ++c) {
                    Complex val = take0[c] ? table[base + c] : work_a[base + c];
                    table[base + c] = val * scale[c];
                }
            }
        }

        // Final: T_n(0) = table[0] (row 0 <-> nu = 0), which equals
        // <b|phi(x)> up to the middle-phase factor exp(i (x.s + (x.s)^2))
        for (std::size_t c = 0; c < rows; ++c) {
            out_logp[c] = logp[c];
            out_phase[c] = std::arg(table[c]);
        }
    }
};

// (global-phase-dropped) layer phase 1/2 (x.z) + 1/4 (x.z)^2
inline double layer_phase(const std::vector<double>& x, const int8_t* s) {
    double g = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) g += x[i] * (double)s[i];
    return 0.5 * g + 0.25 * g * g;
}

// used for rewriting final overlap
inline double sech_half(double x) {
    const double e = std::exp(-0.5 * std::abs(x));
    return 2.0 * e / (1.0 + e * e);
}

// Final statistics from all samples
inline KernelSamplingResult estimate_ns(const std::vector<Complex>& X,
                                   long long K, long long Kp) {
    const std::size_t m = X.size();

    Complex mean(0, 0);
    for (const auto& v : X) mean += v;
    mean /= (double)m;

    // bias correction (get sample variance)
    double ss = 0.0;
    for (const auto& v : X) {
        const Complex diff = v - mean;
        ss += std::norm(diff);
    }
    const double var_A = ss / (double)(m - 1) / (double)m;

    const double kernelv = std::norm(mean);
    const Complex along =
        (std::abs(mean) > 0.0) ? std::conj(mean) / std::abs(mean) : Complex(1, 0);
    std::vector<double> y(m);
    double mean_y = 0.0;
    for (std::size_t c = 0; c < m; ++c) {
        y[c] = (X[c] * along).real();
        mean_y += y[c];
    }
    mean_y /= (double)m;
    double ssy = 0.0;
    for (std::size_t c = 0; c < m; ++c) ssy += (y[c] - mean_y) * (y[c] - mean_y);
    const double var_along = (ssy / (double)(m - 1)) / (double)m;

    KernelSamplingResult r;
    r.A = mean;
    r.se_A = std::sqrt(var_A);
    r.kernelv = kernelv;
    r.kernelv_unbiased = kernelv - var_A;
    r.se_kernel = std::sqrt(4.0 * kernelv * var_along + var_A * var_A);
    r.S = (long long)m;
    r.K = K; // M+1
    r.Kp = Kp; // M+1
    return r;
}

inline KernelSamplingResult kernel_sampled(const PhiXEval& hx,
                                         const PhiXEval& hxp,
                                         std::size_t S, unsigned long long seed) {
    
    const std::size_t n = hx.n;

    // Per-sample 50/50 decision
    std::vector<int8_t> from_xp(S, 0);
    {
        std::vector<unsigned long long> coin_seeds(S);
        for (std::size_t c = 0; c < S; ++c) coin_seeds[c] = seed + 7919ull * (c + 1);
        #pragma omp parallel for schedule(dynamic)
        for (long long c = 0; c < (long long)S; ++c) {
            std::mt19937_64 rng(coin_seeds[c]);
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            from_xp[c] = (dist(rng) < 0.5) ? 0 : 1;
        }
    }

    // Split the samples
    std::vector<std::size_t> idx_x, idx_xp;
    idx_x.reserve(S);
    idx_xp.reserve(S);
    for (std::size_t c = 0; c < S; ++c) {
        if (from_xp[c]) idx_xp.push_back(c);
        else idx_x.push_back(c);
    }

    auto draw_group = [&](const std::vector<std::size_t>& idx,
                          const PhiXEval& hc, unsigned long long group_seed,
                          PhiXEval::WalkResult& out) {
        // sample using fixed thread independent seed
        PhiXEval::WalkResult tmp = hc.sample(idx.size(), group_seed);
        out.spins = std::move(tmp.spins);
        out.logp = std::move(tmp.logp);
        out.phase = std::move(tmp.phase);
    };

    PhiXEval::WalkResult out_x, out_xp;
    draw_group(idx_x, hx, seed + 1000003ull, out_x);
    draw_group(idx_xp, hxp, seed + 2000011ull, out_xp);

    // Evaluate the other overlap using the fixed drawn bit string
    PhiXEval::WalkResult ev_x_on_xp = hx.evaluate(out_xp.spins);
    PhiXEval::WalkResult ev_xp_on_x = hxp.evaluate(out_x.spins);

    // For all shots gather samples
    std::vector<Complex> X(S);
    std::vector<std::size_t> pos_x(S), pos_xp(S);
    std::size_t cx = 0, cxp = 0;
    // Indexing which came from left and which one from right
    for (std::size_t c = 0; c < S; ++c) {
        if (from_xp[c]) pos_xp[c] = cxp++;
        else pos_x[c] = cx++;
    }
    #pragma omp parallel for schedule(dynamic)
    for (long long c = 0; c < (long long)S; ++c) {
        const bool xp_src = from_xp[c] != 0;
        const std::size_t j = xp_src ? pos_xp[c] : pos_x[c];
        const int8_t* z = (xp_src ? out_xp.spins.data() : out_x.spins.data()) + j * n;
        const double logp_x = xp_src ? ev_x_on_xp.logp[j] : out_x.logp[j];
        const double phase_x = xp_src ? ev_x_on_xp.phase[j] : out_x.phase[j];
        const double logp_xp = xp_src ? out_xp.logp[j] : ev_xp_on_x.logp[j];
        const double phase_xp = xp_src ? out_xp.phase[j] : ev_xp_on_x.phase[j];

        // Remaining phases (in front of respective phi(x) = middle of circuit)
        const double middle = (layer_phase(hxp.x, z) - layer_phase(hx.x, z));
        // Total angle using the phase from the samles
        const double ang = middle + phase_xp - phase_x;
        // Total log overlap
        const double dlogp = logp_x - logp_xp;
        double sech;
        if (std::isinf(dlogp) || std::isnan(dlogp)) {
            sech = 0.0;  // at least one amplitude is zero => term is 0
        } else {
            sech = sech_half(dlogp);
        }
        // Final overlap estimate from this sampling process
        X[c] = std::exp(Complex(0.0, ang)) * sech;
    }

    return estimate_ns(X, hx.M, hxp.M);
}


inline long long samples_needed(double eps, double eta, double k_upper = 0.5) {
    const double k = std::min(std::max(k_upper, 0.0), 0.5);
    const double k1mk = k * (1.0 - k);
    const double sqrt_kpe = std::sqrt(k + eps);// sqrt(k + eps)
    const double term_var = 16.0 * k1mk / (eps * eps);// 16(1-k)k / eps^2
    const double term_range =
        (std::pow(2.0, 3.5) * sqrt_kpe + 48.0 * k1mk) / (3.0 * eps);
    return (long long)std::ceil((term_var + term_range) * std::log(4.0 / eta));
}

inline double iqp_kernel(const std::vector<double>& x,
                                      const std::vector<double>& xp,
                                      double eps, double eta,
                                      double delta, bool round_weights,
                                      unsigned long long seed) {
    PhiXEval hx(x, delta, round_weights);
    PhiXEval hxp(xp, delta, round_weights);
    const long long S = samples_needed(eps, eta);
    KernelSamplingResult r = kernel_sampled(hx, hxp, (std::size_t)S, seed);
    return r.kernelv_unbiased;
}