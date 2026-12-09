// cwskim._accel: C++ for the stages that cost most on a slow computer.
//
// Optional, like momwire's accelerators: every caller imports it inside
// try/except ImportError and falls back to the NumPy code, which stays the
// reference the tests compare against. On a fast x86 NumPy's per-call cost
// hardly matters; on the PolarFire SoC's 600 MHz RISC-V cores it is most of
// the time, and these functions replace dozens of small NumPy calls with one.

#define POCKETFFT_NO_MULTITHREADING
#include "third_party/pocketfft/pocketfft_hdronly.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <pybind11/stl.h>

#if defined(__linux__)               // receive_iq needs recvmmsg and ppoll
#include <errno.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
using cf = std::complex<float>;

namespace {

// --- FFT ----------------------------------------------------------------------
// pocketfft (third_party/pocketfft, BSD; the FFT NumPy and SciPy use), in single
// precision. NumPy 1.x's FFT works in double whatever it is given, and makes a
// pass over the whole block for each step around it; here each frame is
// windowed, transformed and turned into powers while it is in cache. On the
// PolarFire board pocketfft is 1.2-1.4x faster than a plain radix-2.

using Fft = pocketfft::detail::pocketfft_c<float>;

const Fft& plan_for(size_t n) {
    static std::map<size_t, std::unique_ptr<Fft>> plans;
    auto it = plans.find(n);
    if (it == plans.end()) it = plans.emplace(n, std::make_unique<Fft>(n)).first;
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
    const Fft& plan = plan_for(static_cast<size_t>(n));
    py::array_t<float> out({static_cast<py::ssize_t>(count), static_cast<py::ssize_t>(n)});
    const cf* in = buf.data();
    const float* win = window.data();
    float* o = out.mutable_data();
    const float s2 = scale * scale;
    const int halfn = n / 2;
    {
        py::gil_scoped_release release;
        std::vector<cf> x(n);
        auto* xc = reinterpret_cast<pocketfft::detail::cmplx<float>*>(x.data());
        for (int f = 0; f < count; ++f) {
            const cf* frame = in + static_cast<py::ssize_t>(f) * hop;
            for (int i = 0; i < n; ++i) x[i] = frame[i] * win[i];
            plan.exec(xc, 1.0f, true);
            float* row = o + static_cast<py::ssize_t>(f) * n;
            for (int k = 0; k < n; ++k) {                  // fftshift: bin k goes to (k + n/2) mod n
                const float p = (x[k].real() * x[k].real() + x[k].imag() * x[k].imag()) * s2;
                row[(k + halfn) & (n - 1)] = p;
            }
        }
    }
    return out;
}

// --- decoder --------------------------------------------------------------------
// CwDecoder._feed's array stage, as its NumPy path does it, in float32 where that
// does: the six-second level, smoothing, the key-down level, thresholds with
// hysteresis, and where the key state changes. The decoder's state machine (runs,
// glitches, speed, symbols) stays in Python; it gets the edges.

using farr = py::array_t<float, py::array::c_style | py::array::forcecast>;

std::vector<float> vec(const farr& a) { return std::vector<float>(a.data(), a.data() + a.size()); }

py::array_t<float> arr(const float* p, size_t n) {
    py::array_t<float> a(static_cast<py::ssize_t>(n));
    std::copy(p, p + n, a.mutable_data());
    return a;
}

// percentile_rows(a[None], q)[0]: linear interpolation between the two order statistics.
float percentile(std::vector<float> v, double q) {
    const size_t n = v.size();
    if (!n) return 0.0f;
    const double pos = q / 100 * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, n - 1);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const float a = v[lo];
    const float b = hi == lo ? a : *std::min_element(v.begin() + lo + 1, v.end());
    return a + static_cast<float>(pos - lo) * (b - a);
}

py::tuple key_block(const farr& hist_in, const farr& amp_in, int hist_len, const farr& tail_in,
                    const farr& wait_in, const farr& smh_in, int span, int w, double noise, double min_snr,
                    int start, double floor_frac, double floor_noise) {
    std::vector<float> amp = vec(amp_in), hist = vec(hist_in), tail = vec(tail_in);
    std::vector<float> wait = vec(wait_in), smh = vec(smh_in);
    const size_t na = amp.size();
    // the last six seconds and their 95th percentile
    hist.insert(hist.end(), amp.begin(), amp.end());
    if (hist.size() > static_cast<size_t>(hist_len)) hist.erase(hist.begin(), hist.end() - hist_len);
    const double long_sig = hist.empty() ? 0.0 : static_cast<double>(percentile(hist, 95));
    const bool valid = long_sig > min_snr * noise;
    // moving average over span frames, carrying the tail across blocks
    std::vector<float> x(tail);
    x.insert(x.end(), amp.begin(), amp.end());
    const size_t need = static_cast<size_t>(span - 1);
    if (tail.size() < need) x.insert(x.begin(), need - tail.size(), x.empty() ? 0.0f : x[0]);
    std::vector<float> sm(na);
    const float k = 1.0f / static_cast<float>(span);
    for (size_t j = 0; j < na; ++j) {
        const size_t s0 = x.size() - na + j + 1 - span;
        float acc = 0.0f;
        for (int i = 0; i < span; ++i) acc += x[s0 + i] * k;
        sm[j] = acc;
    }
    std::vector<float> new_tail(x.end() - std::min<size_t>(16, x.size()), x.end());
    // frames decided now, and their key-down level: the largest over w + span frames
    std::vector<float> buf(wait);
    buf.insert(buf.end(), sm.begin(), sm.end());
    const size_t n = buf.size() > static_cast<size_t>(span) ? buf.size() - span : 0;
    std::vector<float> z;
    const size_t np_ = std::min<size_t>(w - 1, smh.size());
    z.assign(static_cast<size_t>(w - 1) - np_, buf.empty() ? 0.0f : buf[0]);
    z.insert(z.end(), smh.end() - np_, smh.end());
    z.insert(z.end(), buf.begin(), buf.end());
    const double fl = std::max({floor_frac * long_sig, std::min(0.45 * long_sig, floor_noise * noise), 3.2 * noise});
    const float floor_f = static_cast<float>(fl), nf = static_cast<float>(noise);
    std::vector<int8_t> state(n);
    int8_t cur = static_cast<int8_t>(start);
    for (size_t i = 0; i < n; ++i) {
        float local = *std::max_element(z.begin() + i, z.begin() + i + w + span);
        local = std::max(local, floor_f);
        if (valid) {
            const float hi = nf + 0.55f * (local - nf), lo = nf + 0.40f * (local - nf);
            if (buf[i] > hi) cur = 1;
            else if (buf[i] < lo) cur = 0;
        } else {
            cur = 0;
        }
        state[i] = cur;
    }
    smh.insert(smh.end(), buf.begin(), buf.begin() + n);
    if (smh.size() > 400) smh.erase(smh.begin(), smh.end() - 400);
    std::vector<int> edges;
    int prev = start, last_one = -1;
    for (size_t i = 0; i < n; ++i) {
        if (state[i] != prev) edges.push_back(static_cast<int>(i));
        prev = state[i];
        if (state[i]) last_one = static_cast<int>(i);
    }
    return py::make_tuple(arr(hist.data(), hist.size()), long_sig, valid, arr(new_tail.data(), new_tail.size()),
                          arr(buf.data() + n, buf.size() - n), arr(smh.data(), smh.size()), static_cast<int>(n),
                          edges, last_one);
}

// The decoder's two-group split of marks or gaps: sort, take logs, and split where the
// variance between the groups is largest (decoder.otsu), trying splits first..n-1-last.
// Returns (split, exp(mean below), exp(mean above), exp(mean of all)); split 0 if none.
std::tuple<int, double, double, double> split_log(std::vector<double> v, int first, int last) {
    const int n = static_cast<int>(v.size());
    std::sort(v.begin(), v.end());
    std::vector<double> c(n);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) c[i] = acc += std::log(v[i]);
    const double gmean = n ? std::exp(acc / n) : 0.0;
    int best = 0;
    double bv = -1.0, m1b = 0.0, m2b = 0.0;
    for (int i = first; i < n - last; ++i) {
        const double m1 = c[i - 1] / i, m2 = (c[n - 1] - c[i - 1]) / (n - i);
        const double val = static_cast<double>(i) * (n - i) * (m1 - m2) * (m1 - m2);
        if (val > bv) { bv = val; best = i; m1b = m1; m2b = m2; }
    }
    if (!best) return {0, 1.0, 1.0, gmean};
    return {best, std::exp(m1b), std::exp(m2b), gmean};
}

#if defined(__linux__)
// --- radio --------------------------------------------------------------------
// HL2Source's receive loop: at 192 ksps with two receivers the radio sends 2,700
// packets a second, and Python's work per packet took a whole RISC-V core. This
// takes every waiting packet with recvmmsg, checks the sequence numbers and
// unpacks the samples (as sources.parse_packets does), without the GIL.

double now_s() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

// Receive whole packets until max_samples would be exceeded or wait_s has passed.
// last_seq is the last sequence number seen, or -1. Returns (samples (n, nrx)
// complex64, packets lost, gaps, last_seq, packets received).
py::tuple receive_iq(int fd, int nrx, int max_samples, double wait_s, long long last_seq) {
    if (nrx < 1 || nrx > 12) throw std::invalid_argument("1 to 12 receivers");
    const int step = 6 * nrx + 2, nsamp = 504 / step, per_packet = 2 * nsamp;
    py::array_t<cf> out({static_cast<py::ssize_t>(std::max(max_samples, 0)), static_cast<py::ssize_t>(nrx)});
    cf* o = out.mutable_data();
    long long lost = 0, gaps = 0, packets = 0;
    int n = 0, err = 0;
    {
        py::gil_scoped_release release;
        constexpr int BATCH = 64;
        static thread_local std::vector<uint8_t> store(BATCH * 2048);
        mmsghdr msgs[BATCH];
        iovec iov[BATCH];
        const double deadline = now_s() + wait_s;
        const float s23 = 1.0f / 8388608.0f;
        while (n + per_packet <= max_samples) {
            const int want = std::min(BATCH, (max_samples - n) / per_packet);
            for (int i = 0; i < want; ++i) {
                iov[i] = {store.data() + i * 2048, 2048};
                msgs[i] = {};
                msgs[i].msg_hdr.msg_iov = &iov[i];
                msgs[i].msg_hdr.msg_iovlen = 1;
            }
            const int got = recvmmsg(fd, msgs, want, MSG_DONTWAIT, nullptr);
            if (got < 0) {
                if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { err = errno; break; }
                const double left = deadline - now_s();
                if (left <= 0) break;
                pollfd pfd{fd, POLLIN, 0};
                timespec ts{static_cast<time_t>(left), static_cast<long>((left - std::floor(left)) * 1e9)};
                ppoll(&pfd, 1, &ts, nullptr);
                continue;
            }
            for (int i = 0; i < got; ++i) {
                const uint8_t* p = store.data() + i * 2048;
                if (msgs[i].msg_len != 1032 || p[0] != 0xEF || p[1] != 0xFE || p[2] != 0x01 || p[3] != 0x06) continue;
                const uint32_t seq = (uint32_t(p[4]) << 24) | (uint32_t(p[5]) << 16) | (uint32_t(p[6]) << 8) | p[7];
                if (last_seq >= 0 && seq != ((static_cast<uint32_t>(last_seq) + 1) & 0xFFFFFFFFu)) {
                    lost += (seq - static_cast<uint32_t>(last_seq) - 1) & 0xFFFFFFFFu;
                    ++gaps;
                }
                last_seq = seq;
                ++packets;
                for (int f = 0; f < 2; ++f) {
                    const uint8_t* fr = p + 8 + 512 * f;
                    if (fr[0] != 0x7F || fr[1] != 0x7F || fr[2] != 0x7F) continue;
                    for (int k = 0; k < nsamp; ++k, ++n) {
                        const uint8_t* b = fr + 8 + k * step;
                        for (int r = 0; r < nrx; ++r, b += 6) {
                            int32_t vi = (int32_t(b[0]) << 16) | (int32_t(b[1]) << 8) | b[2];
                            int32_t vq = (int32_t(b[3]) << 16) | (int32_t(b[4]) << 8) | b[5];
                            vi = (vi ^ 0x800000) - 0x800000;
                            vq = (vq ^ 0x800000) - 0x800000;
                            o[static_cast<size_t>(n) * nrx + r] = cf(static_cast<float>(vi) * s23, -(static_cast<float>(vq) * s23));
                        }
                    }
                }
            }
        }
    }
    if (err) throw std::system_error(err, std::generic_category(), "recvmmsg");
    out.resize({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(nrx)});
    return py::make_tuple(out, lost, gaps, last_seq, packets);
}

#endif  // __linux__

// --- station finder -------------------------------------------------------------

// decoder.percentile_rows: each row's q-th percentile, linear interpolation, the
// same float32 arithmetic. Any strides (the skimmer passes a slice of its ring).
py::array_t<float> percentile_rows(py::array_t<float> a, double q) {
    if (a.ndim() != 2) throw std::invalid_argument("a must be 2-D");
    auto v = a.unchecked<2>();
    const py::ssize_t rows = v.shape(0), n = v.shape(1);
    py::array_t<float> out(rows);
    float* o = out.mutable_data();
    if (!n) {
        std::fill(o, o + rows, 0.0f);
        return out;
    }
    const double pos = q / 100 * static_cast<double>(n - 1);
    const py::ssize_t lo = static_cast<py::ssize_t>(std::floor(pos));
    const py::ssize_t hi = std::min(lo + 1, n - 1);
    const float t = static_cast<float>(pos - static_cast<double>(lo));
    {
        py::gil_scoped_release release;
        std::vector<float> row(static_cast<size_t>(n));
        for (py::ssize_t r = 0; r < rows; ++r) {
            for (py::ssize_t i = 0; i < n; ++i) row[i] = v(r, i);
            std::nth_element(row.begin(), row.begin() + lo, row.end());
            const float x = row[lo];
            const float y = hi == lo ? x : *std::min_element(row.begin() + lo + 1, row.end());
            o[r] = x + t * (y - x);
        }
    }
    return out;
}

// Skimmer._push, keeping each bin's sum: write a block of frames (rows of p) into
// the ring of the last H frames (one row per bin), overwriting the oldest, and
// add each frame to its bin's sum, less the frame it replaces. The noise level is
// then the median of sums / filled, without reading the whole ring (8 MB at
// 192 ksps, four times the U54s' L2) on every block. Sums are in double, so the
// running total doesn't drift. Returns (pos, filled).
std::pair<int, int> ring_push(py::array_t<float, py::array::c_style> ring, py::array_t<double, py::array::c_style> sums,
                              int pos, int filled, py::array_t<float, py::array::c_style | py::array::forcecast> p) {
    if (ring.ndim() != 2 || p.ndim() != 2 || p.shape(1) != ring.shape(0) || sums.size() != ring.shape(0))
        throw std::invalid_argument("shapes: ring (bins, H), sums (bins,), p (frames, bins)");
    const int bins = static_cast<int>(ring.shape(0)), H = static_cast<int>(ring.shape(1));
    int m = static_cast<int>(p.shape(0));
    const float* src = p.data() + static_cast<size_t>(std::max(0, m - H)) * bins;   // only the last H frames matter
    m = std::min(m, H);
    float* r = ring.mutable_data();
    double* sum = sums.mutable_data();
    {
        py::gil_scoped_release release;
        constexpr int TILE = 16;                 // bins per pass: one cache line of each frame
        for (int b0 = 0; b0 < bins; b0 += TILE) {
            const int b1 = std::min(bins, b0 + TILE);
            int c = pos, f = filled;
            for (int j = 0; j < m; ++j) {
                const float* row = src + static_cast<size_t>(j) * bins;
                const bool full = f == H;
                for (int b = b0; b < b1; ++b) {
                    float& slot = r[static_cast<size_t>(b) * H + c];
                    if (full) sum[b] -= slot;
                    slot = row[b];
                    sum[b] += row[b];
                }
                if (!full) ++f;
                if (++c == H) c = 0;
            }
        }
    }
    return {(pos + m) % H, std::min(H, filled + m)};
}

}  // namespace

PYBIND11_MODULE(_accel, m) {
    m.doc() = "C++ for cwskim's costliest stages (optional; NumPy is the fallback)";
    m.def("stft_powers", &stft_powers, py::arg("buf"), py::arg("window"), py::arg("hop"), py::arg("count"),
          py::arg("scale"), "Short-time FFT powers, as channelizer.Stft.process computes them.");
    m.def("key_block", &key_block, "CwDecoder._feed's array stage: levels, smoothing, key state and its edges.");
#if defined(__linux__)
    m.def("receive_iq", &receive_iq, py::arg("fd"), py::arg("nrx"), py::arg("max_samples"), py::arg("wait_s"),
          py::arg("last_seq"), "HL2Source's receive loop: (samples, lost, gaps, last_seq, packets).");
#endif
    m.def("percentile_rows", &percentile_rows, py::arg("a"), py::arg("q"),
          "Each row's q-th percentile (linear interpolation), as decoder.percentile_rows.");
    m.def("ring_push", &ring_push, py::arg("ring"), py::arg("sums"), py::arg("pos"), py::arg("filled"), py::arg("p"),
          "Skimmer._push, keeping each bin's sum: returns (pos, filled).");
    m.def("split_log", &split_log, py::arg("values"), py::arg("first") = 1, py::arg("last") = 0,
          "Two-group split of log values (decoder.otsu): (split, short, long, geometric mean).");
}
