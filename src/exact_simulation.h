#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <omp.h>

using Complex = std::complex<double>;

#pragma omp declare reduction (cplx_add: Complex : omp_out = omp_out + omp_in)

/**
 * Precomputes required variables for one input x (into supplied vraibles)
 */
inline void init_params(const std::size_t n, const std::vector<double>& x, double delta, Complex& C, std::vector<Complex>& c, std::vector<double>& s) {
    // Round features and infer M
    std::vector<long long> d(n);
    long long M = 0;

    // get M as sum of individual magnites (of the rounded values)
    for (int i = 0; i < n; ++i) {
        d[i] = (long long)(std::llround(x[i] / delta));
        M += std::llabs(d[i]);
    }

    C = 1/ std::pow(((double)(M + 1)),2);

    // Fourier coefficients
    c.assign(M+1, Complex(0.0, 0.0));
    for (long g = 0; g < M+1; g++) {
        double input = (double)(M - 2*g);
        double quadratic = (std::pow(delta * input, 2)) * 0.25; // quadratic part is divided in pennylance rot. convention
        for (long m = 0; m < M+1; m++) {
            double linear = (M_PI * m * input)/(M+1);
            c[m] += std::exp(Complex(0.0, quadratic - linear));
        }
    }

    // Exponents pi m d_i/(M+1) + x_i/2
    s.assign(n * (M+1), 0.0);
    for (int i = 0; i < n; ++i) {
        const double di = (double)(d[i]);
        for (long m = 0; m < M+1; ++m) {
            s[i * (M+1) + m] = M_PI * di * (double)(m)/(double)(M+1) + x[i] * 0.5; // 1/2 convention pennylane
        }
    }
    
}


/**
 * Single-qubit factor h(k0,k1,k2,k3) 
 */
inline Complex h(double s1, double s2, double sp1, double sp2) {
    const double d = sp1 - s2;
    return Complex(std::cos(d) * std::cos(sp2 - s1),
                   std::sin(d) * std::cos(sp2 + s1));
}

/**
 * Sums up terms for 4-way sum 
 */
inline Complex sum_up(const std::vector<double>& s, const std::vector<double>& sp, const std::vector<Complex>& c, const std::vector<Complex>& cp) {
    Complex total_sum(0.0, 0.0);
    const std::size_t n = s.size() / c.size();
    const std::size_t K = c.size(); // M+1
    const std::size_t Kp = cp.size(); // Mp + 1

    const std::size_t total = K*K*Kp*Kp; // Sum is taken over all tuple indices for openmp

    std::vector<Complex> cj(K);
    for (std::size_t k = 0; k < K; ++k) {
        cj[k] = std::conj(c[k]);
    }

    #pragma omp parallel for schedule(dynamic, 64) reduction(cplx_add:total_sum)
    for (std::size_t idx = 0; idx < total; ++idx) {
        // Unpack index.
        const std::size_t m2p = idx % Kp;
        const std::size_t m1p = (idx / Kp) % Kp;
        const std::size_t m2 = (idx / (Kp * Kp)) % K;
        const std::size_t m1 = idx / (K * Kp * Kp);

        // cacl. product
        Complex term = cj[m1] * cj[m2] * cp[m1p] * cp[m2p];
        for (std::size_t i = 0; i < n; ++i) {
            term *= h(s[i * K + m1], s[i * K + m2], sp[i * Kp + m1p], sp[i * Kp + m2p]);
        }
        total_sum += term;
    }
    return total_sum;
}


/**
 * Sim. iqp kernel classically (exact vrsion)
 * x, xp = data x, x' (assumed to be of same length (length of x))
 * delta = grid spacing
 * 
 * returns kernel value
 */
inline double iqp_kernel_simulated(const std::vector<double>& x, const std::vector<double>& xp, double delta) {

    
    std::size_t n = x.size();
    
    // Precomputed vars

    // Coefficients global
    Complex coeff_M, coeff_Mp;

    // Fourier coefficients
    // saved as array [m]
    std::vector<Complex> c, cp;

    // Exponents: pi m d_i/(M+1) + x_i/2 (for rounded features d_i)
    // saved as array [i][m] (flattened) s[i][m] = s[i*(M+1) + m]
    std::vector<double> s, sp;

    // (const std::size_t n, const std::vector<double>& x, double delta, Complex& C, std::vector<Complex>& c, std::vector<double>& s)
    init_params(n, x, delta, coeff_M, c, s);
    init_params(n, xp, delta, coeff_Mp, cp, sp);

    // compute sum
    const Complex A = coeff_M * coeff_Mp * sum_up(s, sp, c, cp);
    return std::norm(A);  
}