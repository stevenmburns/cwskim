// cwskim._accel: C++ for the stages that cost most on a slow computer.
//
// Optional, like momwire's accelerators: every caller imports it inside
// try/except ImportError and falls back to the NumPy code, which stays the
// reference the tests compare against. On a fast x86 NumPy's per-call cost
// hardly matters; on the PolarFire SoC's 600 MHz RISC-V cores it is most of
// the time, and these functions replace dozens of small NumPy calls with one.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using cf = std::complex<float>;

namespace {

// --- FFT ----------------------------------------------------------------------
// Iterative radix-2, decimation in time, single precision. The channelizer's
// frame length is always a power of two. Twiddles and the bit-reversal order
// are made once per length and kept.

struct FftPlan {
    int n = 0;
    std::vector<uint32_t> rev;    // bit-reversed index of each input
    std::vector<float> twr, twi;  // stage by stage: for len = 4, 8, ..., n, the len/2 twiddles
                                  // exp(-2 pi i j / len), j < len/2, one after the other

    explicit FftPlan(int n_) : n(n_), rev(n_) {
        int bits = 0;
        while ((1 << bits) < n) ++bits;
        for (int i = 0; i < n; ++i) {
            uint32_t r = 0;
            for (int b = 0; b < bits; ++b)
                if (i & (1 << b)) r |= 1u << (bits - 1 - b);
            rev[i] = r;
        }
        for (int len = 4; len <= n; len <<= 1)
            for (int j = 0; j < len / 2; ++j) {
                double a = -2.0 * M_PI * j / len;
                twr.push_back(static_cast<float>(std::cos(a)));
                twi.push_back(static_cast<float>(std::sin(a)));
            }
    }

    // x holds the input already in bit-reversed order; transforms in place.
    void run(cf* xc) const {
        float* x = reinterpret_cast<float*>(xc);           // interleaved re, im
        for (int i = 0; i < n; i += 2) {                   // first stage: twiddle 1, no multiplies
            const float ar = x[2 * i], ai = x[2 * i + 1], br = x[2 * i + 2], bi = x[2 * i + 3];
            x[2 * i] = ar + br; x[2 * i + 1] = ai + bi;
            x[2 * i + 2] = ar - br; x[2 * i + 3] = ai - bi;
        }
        const float* wr = twr.data();
        const float* wi = twi.data();
        for (int len = 4; len <= n; len <<= 1) {
            const int half = len >> 1;
            for (int i = 0; i < n; i += len) {
                float* a = x + 2 * i;
                float* b = x + 2 * (i + half);
                for (int j = 0; j < half; ++j) {
                    const float vr = b[2 * j] * wr[j] - b[2 * j + 1] * wi[j];
                    const float vi = b[2 * j] * wi[j] + b[2 * j + 1] * wr[j];
                    const float ur = a[2 * j], ui = a[2 * j + 1];
                    a[2 * j] = ur + vr; a[2 * j + 1] = ui + vi;
                    b[2 * j] = ur - vr; b[2 * j + 1] = ui - vi;
                }
            }
            wr += half;
            wi += half;
        }
    }
};

const FftPlan& plan_for(int n) {
    static std::map<int, std::unique_ptr<FftPlan>> plans;
    auto it = plans.find(n);
    if (it == plans.end()) it = plans.emplace(n, std::make_unique<FftPlan>(n)).first;
    return *it->second;
}

// --- channelizer --------------------------------------------------------------

// Powers of `count` frames, the same as channelizer.Stft.process's NumPy path:
// frame f is buf[f*hop : f*hop + n] times the window, transformed, shifted so
// bin 0 is -fs/2, and |X|^2 * scale^2. One pass per frame, all in float.
py::array_t<float> stft_powers(py::array_t<cf, py::array::c_style | py::array::forcecast> buf,
                               py::array_t<float, py::array::c_style | py::array::forcecast> window,
                               int hop, int count, float scale) {
    const int n = static_cast<int>(window.size());
    if (n < 2 || (n & (n - 1))) throw std::invalid_argument("frame length must be a power of two");
    if (hop < 1 || count < 0) throw std::invalid_argument("bad hop or count");
    if (count > 0 && static_cast<py::ssize_t>(count - 1) * hop + n > buf.size())
        throw std::invalid_argument("not enough samples for that many frames");
    const FftPlan& plan = plan_for(n);
    py::array_t<float> out({static_cast<py::ssize_t>(count), static_cast<py::ssize_t>(n)});
    const cf* in = buf.data();
    const float* win = window.data();
    float* o = out.mutable_data();
    const float s2 = scale * scale;
    const int halfn = n / 2;
    {
        py::gil_scoped_release release;
        std::vector<cf> x(n);
        for (int f = 0; f < count; ++f) {
            const cf* frame = in + static_cast<py::ssize_t>(f) * hop;
            for (int i = 0; i < n; ++i) x[plan.rev[i]] = frame[i] * win[i];
            plan.run(x.data());
            float* row = o + static_cast<py::ssize_t>(f) * n;
            for (int k = 0; k < n; ++k) {                  // fftshift: bin k goes to (k + n/2) mod n
                const float p = (x[k].real() * x[k].real() + x[k].imag() * x[k].imag()) * s2;
                row[(k + halfn) & (n - 1)] = p;
            }
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_accel, m) {
    m.doc() = "C++ for cwskim's costliest stages (optional; NumPy is the fallback)";
    m.def("stft_powers", &stft_powers, py::arg("buf"), py::arg("window"), py::arg("hop"), py::arg("count"),
          py::arg("scale"), "Short-time FFT powers, as channelizer.Stft.process computes them.");
}
