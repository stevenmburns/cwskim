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

#if defined(__linux__)               // receive_iq needs recvmmsg and ppoll; FabricStft, UIO and mmap
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <fstream>
#include <string>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <deque>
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

// CwDecoder's array stage (_key_states in NumPy), with its state kept here between blocks: the last hist_len
// amplitudes and their 95th percentile, the smoothing's tail, the smoothed frames not yet decided and the last 400
// decided. Passing that state in and out as arrays cost more than the work itself on the board (a NumPy array is
// 14 us to make there), and so did the percentile: the window is also kept sorted, a block merged in (and the values
// leaving skipped) in one pass, so the percentile's two order statistics are read where they are.
class KeyState {
public:
    explicit KeyState(int hist_len) : hist_len_(hist_len)
    {
        if (hist_len < 1) throw std::invalid_argument("hist_len must be at least 1");
    }
    KeyState clone() const { return *this; }
    // One block of amplitudes. Returns (sig, valid, frames decided, indexes where the key state changes, index of the
    // last key-down frame or -1), with the same arithmetic as _key_states.
    py::tuple step(const farr& amp_in, int span, int w, double noise, double min_snr, int start, double floor_frac,
                   double floor_noise)
    {
        if (span < 1 || w < 2) throw std::invalid_argument("span must be at least 1 and w at least 2");
        const float* amp = amp_in.data();
        const size_t na = static_cast<size_t>(amp_in.size());
        // the last six seconds and their 95th percentile
        slide(amp, na);
        const double long_sig = hist_.empty() ? 0.0 : static_cast<double>(p95());
        const bool valid = long_sig > min_snr * noise;
        // moving average over span frames, carrying the tail across blocks
        std::vector<float> x(tail_);
        x.insert(x.end(), amp, amp + na);
        const size_t need = static_cast<size_t>(span - 1);
        if (tail_.size() < need) x.insert(x.begin(), need - tail_.size(), x.empty() ? 0.0f : x[0]);
        std::vector<float> sm(na);
        const float k = 1.0f / static_cast<float>(span);
        for (size_t j = 0; j < na; ++j) {
            const size_t s0 = x.size() - na + j + 1 - span;
            float acc = 0.0f;
            for (int i = 0; i < span; ++i) acc += x[s0 + i] * k;
            sm[j] = acc;
        }
        tail_.assign(x.end() - std::min<size_t>(16, x.size()), x.end());
        // frames decided now, and their key-down level: the largest over w + span frames
        std::vector<float> buf(wait_);
        buf.insert(buf.end(), sm.begin(), sm.end());
        const size_t n = buf.size() > static_cast<size_t>(span) ? buf.size() - span : 0;
        std::vector<float> z;
        const size_t np_ = std::min<size_t>(w - 1, smh_.size());
        z.assign(static_cast<size_t>(w - 1) - np_, buf.empty() ? 0.0f : buf[0]);
        z.insert(z.end(), smh_.end() - np_, smh_.end());
        z.insert(z.end(), buf.begin(), buf.end());
        const double fl = std::max({floor_frac * long_sig, std::min(0.45 * long_sig, floor_noise * noise), 3.2 * noise});
        const float floor_f = static_cast<float>(fl), nf = static_cast<float>(noise);
        py::list edges;
        int8_t cur = static_cast<int8_t>(start), prev = cur;
        int last_one = -1;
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
            if (cur != prev) edges.append(static_cast<int>(i));
            prev = cur;
            if (cur) last_one = static_cast<int>(i);
        }
        smh_.insert(smh_.end(), buf.begin(), buf.begin() + n);
        if (smh_.size() > 400) smh_.erase(smh_.begin(), smh_.end() - 400);
        wait_.assign(buf.begin() + n, buf.end());
        return py::make_tuple(long_sig, valid, static_cast<int>(n), edges, last_one);
    }

private:
    // hist_ gains the block and loses what falls out of the window; sorted_ follows it in one merge
    void slide(const float* amp, size_t na)
    {
        std::vector<float> in(amp, amp + na), out;
        for (size_t j = 0; j < na; ++j) hist_.push_back(amp[j]);
        while (hist_.size() > static_cast<size_t>(hist_len_)) {
            out.push_back(hist_.front());
            hist_.pop_front();
        }
        std::sort(in.begin(), in.end());
        std::sort(out.begin(), out.end());
        merged_.clear();
        merged_.reserve(hist_.size());
        size_t i = 0, j = 0, o = 0;
        while (i < sorted_.size() || j < in.size()) {
            if (i < sorted_.size() && o < out.size() && sorted_[i] == out[o]) {   // one leaving value: skip it
                ++i;
                ++o;
            } else if (j < in.size() && (i == sorted_.size() || in[j] < sorted_[i])) {
                merged_.push_back(in[j++]);
            } else {
                merged_.push_back(sorted_[i++]);
            }
        }
        if (o != out.size() || merged_.size() != hist_.size())
            throw std::runtime_error("KeyState: a value left the window that was not in it (NaN?)");
        sorted_.swap(merged_);
    }
    // percentile(hist, 95): the order statistics at lo and lo + 1, interpolated
    float p95() const
    {
        const size_t n = sorted_.size();
        const double pos = 95.0 / 100 * static_cast<double>(n - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(lo + 1, n - 1);
        const float a = sorted_[lo], b = sorted_[hi];
        return a + static_cast<float>(pos - static_cast<double>(lo)) * (b - a);
    }
    int hist_len_;
    std::deque<float> hist_;
    std::vector<float> sorted_, merged_;              // hist_ in order; the next sorted_, kept for its capacity
    std::vector<float> tail_, wait_, smh_;
};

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
// the ring of the last H frames (one row per frame), overwriting the oldest, and
// add each frame to its bin's sum, less the frame it replaces. The noise level is
// then the median of sums / filled, without reading the whole ring (8 MB at
// 192 ksps, four times the U54s' L2) on every block. Sums are in double, so the
// running total doesn't drift. A frame is one contiguous row: with a row per bin
// instead, each frame touched a page per two bins, and the page walks made this
// the board's second costliest step. Returns (pos, filled).
void ring_row(float* slot, double* sum, const float* row, int bins, bool full, float scale) {
    for (int b = 0; b < bins; ++b) {
        const float v = row[b] * scale;
        if (full) sum[b] -= slot[b];
        slot[b] = v;
        sum[b] += v;
    }
}

std::pair<int, int> ring_push(py::array_t<float, py::array::c_style> ring, py::array_t<double, py::array::c_style> sums,
                              int pos, int filled, py::array_t<float, py::array::c_style | py::array::forcecast> p) {
    if (ring.ndim() != 2 || p.ndim() != 2 || p.shape(1) != ring.shape(1) || sums.size() != ring.shape(1))
        throw std::invalid_argument("shapes: ring (H, bins), sums (bins,), p (frames, bins)");
    const int H = static_cast<int>(ring.shape(0)), bins = static_cast<int>(ring.shape(1));
    int m = static_cast<int>(p.shape(0));
    const float* src = p.data() + static_cast<size_t>(std::max(0, m - H)) * bins;   // only the last H frames matter
    m = std::min(m, H);
    float* r = ring.mutable_data();
    double* sum = sums.mutable_data();
    {
        py::gil_scoped_release release;
        int c = pos, f = filled;
        for (int j = 0; j < m; ++j) {
            ring_row(r + static_cast<size_t>(c) * bins, sum, src + static_cast<size_t>(j) * bins, bins, f == H, 1.0f);
            if (f < H) ++f;
            if (++c == H) c = 0;
        }
    }
    return {(pos + m) % H, std::min(H, filled + m)};
}

// decoder.percentile_cols: each column's q-th percentile over the rows of a (frames, bins), as percentile_rows
// computes it for rows; only the columns in cols when given. The rows may be strided (every second frame of the
// skimmer's ring). Columns are gathered a tile at a time, a few cache lines of each row, so the reads stay sequential.
py::array_t<float> percentile_cols(py::array_t<float> a, double q, py::object cols_in) {
    if (a.ndim() != 2) throw std::invalid_argument("a must be 2-D");
    if (a.strides(1) != static_cast<py::ssize_t>(sizeof(float))) throw std::invalid_argument("a's rows must be contiguous");
    const py::ssize_t n = a.shape(0), bins = a.shape(1), rs = a.strides(0) / static_cast<py::ssize_t>(sizeof(float));
    const bool every = cols_in.is_none();
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> cols;
    if (!every) cols = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(cols_in);
    if (!every && (!cols || cols.ndim() != 1)) throw std::invalid_argument("cols must be None or 1-D integers");
    const int64_t* cp = every ? nullptr : cols.data();
    const py::ssize_t nc = every ? bins : cols.size();
    for (py::ssize_t i = 0; !every && i < nc; ++i)
        if (cp[i] < 0 || cp[i] >= bins) throw std::out_of_range("column out of range");
    py::array_t<float> out(nc);
    float* o = out.mutable_data();
    if (!n) {
        std::fill(o, o + nc, 0.0f);
        return out;
    }
    const float* base = a.data();
    const double pos = q / 100 * static_cast<double>(n - 1);
    const py::ssize_t lo = static_cast<py::ssize_t>(std::floor(pos));
    const py::ssize_t hi = std::min(lo + 1, n - 1);
    const float t = static_cast<float>(pos - static_cast<double>(lo));
    {
        py::gil_scoped_release release;
        constexpr py::ssize_t TILE = 64;
        std::vector<float> tile(static_cast<size_t>(TILE * n));
        for (py::ssize_t c0 = 0; c0 < nc; c0 += TILE) {
            const py::ssize_t w = std::min(TILE, nc - c0);
            for (py::ssize_t i = 0; i < n; ++i) {
                const float* row = base + i * rs;
                if (every)
                    for (py::ssize_t k = 0; k < w; ++k) tile[k * n + i] = row[c0 + k];
                else
                    for (py::ssize_t k = 0; k < w; ++k) tile[k * n + i] = row[cp[c0 + k]];
            }
            for (py::ssize_t k = 0; k < w; ++k) {
                float* v = tile.data() + k * n;
                std::nth_element(v, v + lo, v + n);
                const float x = v[lo];
                const float y = hi == lo ? x : *std::min_element(v + lo + 1, v + n);
                o[c0 + k] = x + t * (y - x);
            }
        }
    }
    return out;
}

}  // namespace

#if defined(__linux__)
// --- the channelizer in the PolarFire board's fabric ------------------------------
// FabricStft does stft_powers's work in the FPGA fabric of a PolarFire SoC Discovery Kit whose design has the
// channelizer (PolarFire-Discovery, Channelizer.hdl; make ref-build CHAN=yes) and whose overlay is loaded
// (Apps/chan: a UIO device named chan-window). The fabric DMA controller (UIO dma-controller@60010000) copies the
// samples from a u-dma-buf buffer into the channelizer's window and each frame's powers back out, through the cached
// view of the buffer (udmabuf-ddr-c0), which the fabric sees coherently.
//
// Samples go in as 18-bit integers, x * gain rounded and clipped; the fabric's powers are |FFT(x gain w 2^KEEP)|^2
// in float32, from -fs/2 up, with the window w as 2^16 w rounded. One process holds the channelizer at a time (an
// exclusive flock on the window and on the DMA controller); a second FabricStft fails to open.
//
// The window holds a sample back while two frames wait to be read, and a held write would stall the DMA controller.
// So process() never sends a sample past the one that makes the next frame due before it has read that frame.

class FabricStft {
public:
    FabricStft(py::array_t<float, py::array::c_style | py::array::forcecast> window, int hop, float gain)
        : n_(static_cast<int>(window.size())), hop_(hop), gain_(gain), due_(n_)
    {
        if (n_ < 16 || (n_ & (n_ - 1))) throw std::invalid_argument("frame length must be a power of two");
        if (hop < 1 || hop > 65535) throw std::invalid_argument("hop must be 1 to 65535");
        win_fd_ = open_locked(uio("chan-window"), "the channelizer's window (chan-window: load the overlay, Apps/chan)");
        dma_fd_ = open_locked(uio("dma-controller@60010000"), "the fabric DMA controller");
        w_ = static_cast<volatile uint32_t*>(map(win_fd_, 0x4000, "chan-window"));
        dma_ = static_cast<volatile uint32_t*>(map(dma_fd_, 0x1000, "the DMA controller"));
        buf_fd_ = ::open("/dev/udmabuf-ddr-c0", O_RDWR);
        if (buf_fd_ < 0) throw std::system_error(errno, std::generic_category(), "/dev/udmabuf-ddr-c0");
        buf_ = static_cast<uint32_t*>(map(buf_fd_, BufBytes, "/dev/udmabuf-ddr-c0"));
        const uint32_t params = w_[RegParams];
        if ((1 << (params & 0xFF)) != n_ || ((params >> 8) & 0xFF) != 18 || ((params >> 16) & 0xFF) != 2)
            throw std::runtime_error("the channelizer is " + std::to_string(1 << (params & 0xFF)) +
                                     " points, IN_W " + std::to_string((params >> 8) & 0xFF) + ", KEEP " +
                                     std::to_string((params >> 16) & 0xFF) + "; this needs " + std::to_string(n_) +
                                     ", 18 and 2");
        // Every event can interrupt (Board/Peripherals.md in PolarFire-Discovery): an event the mask holds back never
        // leaves the controller's queue, and without the mask the controller stops after one copy. The kernel clears
        // only the completion event, so copy() clears any error itself.
        dma_[DmaIntMask] = 0xF;
        w_[RegHop] = static_cast<uint32_t>(hop);
        w_[RegWinAddr] = 0;
        const float* wp = window.data();
        for (int i = 0; i < n_; ++i) {
            const double v = std::ldexp(static_cast<double>(wp[i]), 16);
            const long q = static_cast<long>(v >= 0 ? std::floor(v + 0.5) : -std::floor(-v + 0.5));
            if (q < -(1L << 17) || q >= (1L << 17)) throw std::invalid_argument("window values must be in (-2, 2)");
            w_[RegWinData] = static_cast<uint32_t>(q) & 0x3FFFF;
        }
        w_[RegControl] = 1;              // a fresh stream: no samples, no frames
        w_[RegStatus] = StatusUnderflow;
    }

    ~FabricStft()
    {
        if (buf_) ::munmap(buf_, BufBytes);
        if (w_) ::munmap(const_cast<uint32_t*>(w_), 0x4000);
        if (dma_) ::munmap(const_cast<uint32_t*>(dma_), 0x1000);
        for (int fd : {buf_fd_, dma_fd_, win_fd_})
            if (fd >= 0) ::close(fd);
    }

    int n() const { return n_; }
    long long frames() const { return frames_; }

    // Where process() spent its time, in seconds: wall time of converting the samples, waiting for each frame, the
    // DMA chains (a frame's powers out and the next samples in), and handing each frame on (scaling it into an array
    // or the ring); the thread's CPU time over the chains (the rest is computation, all CPU); and the counts of
    // copies and chains.
    py::dict timing() const
    {
        py::dict d;
        for (int i = 0; i < NT; ++i) d[TNames[i]] = t_[i];
        d["copies"] = copies_;
        d["chains"] = chains_;
        d["copy_cpu"] = copy_cpu_;
        return d;
    }

    // The frames m more samples would complete: frame k is due once due_ + k hop samples have been sent.
    long long frames_for(long long m) const { return sent_ + m < due_ ? 0 : 1 + (sent_ + m - due_) / hop_; }
    // Feeds samples and returns the frames they complete, (frames, n) powers times out_scale.
    py::array_t<float> process(py::array_t<cf, py::array::c_style | py::array::forcecast> iq, float out_scale)
    {
        const long long count = frames_for(iq.size());
        py::array_t<float> a({static_cast<py::ssize_t>(count), static_cast<py::ssize_t>(n_)});
        float* o = a.mutable_data();
        long long made = 0;
        {
            py::gil_scoped_release release;
            run(iq.data(), iq.size(), [&](const float* p) {
                float* row = o + static_cast<size_t>(made++) * n_;
                for (int k = 0; k < n_; ++k) row[k] = p[k] * out_scale;
            });
        }
        return a;
    }
    // Feeds samples and puts the frames they complete, times out_scale, straight into the skimmer's history ring
    // (H, n) and its running sums, as ring_push would: one pass over each frame instead of two. They must be at
    // most H frames (frames_for). Returns (frames, pos, filled).
    py::tuple process_ring(py::array_t<cf, py::array::c_style | py::array::forcecast> iq, float out_scale,
                           py::array_t<float, py::array::c_style> ring, py::array_t<double, py::array::c_style> sums,
                           int pos, int filled)
    {
        if (ring.ndim() != 2 || ring.shape(1) != n_ || sums.size() != n_)
            throw std::invalid_argument("shapes: ring (H, n), sums (n,)");
        const int H = static_cast<int>(ring.shape(0));
        const long long count = frames_for(iq.size());
        if (count > H) throw std::invalid_argument("more frames than the ring holds: use process");
        float* r = ring.mutable_data();
        double* sum = sums.mutable_data();
        int c = pos, f = filled;
        {
            py::gil_scoped_release release;
            run(iq.data(), iq.size(), [&](const float* p) {
                ring_row(r + static_cast<size_t>(c) * n_, sum, p, n_, f == H, out_scale);
                if (f < H) ++f;
                if (++c == H) c = 0;
            });
        }
        return py::make_tuple(count, c, f);
    }

private:
    // Streams m samples through the channelizer, handing each frame's powers (in the DMA buffer) to sink.
    template <class Sink> void run(const cf* x, long long m, Sink sink)
    {
        // Each DMA chain reads the frame that is due, if one is, and then sends the samples up to the next one: one
        // interrupt a frame. A frame still due when the samples run out is read on its own, so each call returns the
        // frames its samples complete.
        const float lim = static_cast<float>((1 << 17) - 1);
        long long at = 0;
        bool due = false;                                // a frame is complete in the fabric and not yet read
        while (at < m) {
            // the samples up to the one that makes the next frame due, at most what the buffer holds
            const long long take = std::min({m - at, due_ - sent_, static_cast<long long>(SampleWords / 2)});
            double t0 = now();
            const float* xf = reinterpret_cast<const float*>(x + at);
            for (long long i = 0; i < 2 * take; ++i)             // re, im, re, im ...
                buf_[i] = static_cast<uint32_t>(to_input(xf[i] * gain_, lim));
            double t1 = now();
            t_[TConvert] += t1 - t0;
            xfers_.clear();
            if (due) {
                wait_ready();
                t0 = now();
                t_[TWait] += t0 - t1;
                t1 = t0;
                add_powers();
            }
            for (uint32_t done = 0, bytes = static_cast<uint32_t>(take * 8); done < bytes; done += MaxCopy)
                xfers_.push_back({BufPhys + done, WinSamples, std::min(MaxCopy, bytes - done)});
            chain();
            t0 = now();
            t_[TDma] += t0 - t1;
            if (due) {
                read_frame(sink);
                t_[TSink] += now() - t0;
                due = false;
            }
            at += take;
            sent_ += take;
            if (sent_ == due_) {
                due = true;
                due_ += hop_;
            }
        }
        if (due) {
            double t0 = now();
            wait_ready();
            double t1 = now();
            t_[TWait] += t1 - t0;
            xfers_.clear();
            add_powers();
            chain();
            t0 = now();
            t_[TDma] += t0 - t1;
            read_frame(sink);
            t_[TSink] += now() - t0;
        }
    }
    void wait_ready()
    {
        for (int spin = 0; !(w_[RegStatus] & StatusReady); ++spin)
            if (spin > 1000000) throw std::runtime_error("the channelizer's frame never became ready");
    }
    void add_powers()
    {
        for (uint32_t done = 0, bytes = static_cast<uint32_t>(n_) * 4; done < bytes; done += MaxCopy)
            xfers_.push_back({WinPowers, BufPhys + PowerOffset + done, std::min(MaxCopy, bytes - done)});
    }
    template <class Sink> void read_frame(Sink& sink)
    {
        if (w_[RegStatus] & StatusUnderflow) throw std::runtime_error("a power read found the channelizer empty");
        sink(reinterpret_cast<const float*>(buf_ + PowerOffset / 4));
        ++frames_;
    }
    static constexpr unsigned RegControl = 0x2000 / 4, RegHop = 0x2004 / 4, RegWinAddr = 0x2008 / 4,
                              RegWinData = 0x200C / 4, RegStatus = 0x2010 / 4, RegParams = 0x2018 / 4;
    static constexpr uint32_t StatusReady = 1, StatusUnderflow = 2;
    static constexpr uint32_t WinSamples = 0x60020000u, WinPowers = 0x60021000u;
    static constexpr uint32_t BufPhys = 0x88000000u;     // udmabuf-ddr-c0
    static constexpr size_t BufBytes = 1u << 20;         // samples in the first half; a frame of powers, then descriptors
    static constexpr uint32_t PowerOffset = 1u << 19;
    static constexpr size_t SampleWords = PowerOffset / 4;
    static constexpr uint32_t DescOffset = 3u << 18;     // the chains' external descriptors, after the powers
    static constexpr size_t MaxDescs = (BufBytes - DescOffset) / 32;
    // The largest copy into or out of the channelizer: each of its windows is 4 KB, and an incrementing copy that ran
    // past one would reach the next.
    static constexpr uint32_t MaxCopy = 4096;
    // CoreAXI4DMAController (Board/Peripherals.md, Apps/common/dma_controller.hpp in PolarFire-Discovery)
    static constexpr unsigned DmaStart = 0x04 / 4, DmaIntStatus = 0x10 / 4, DmaIntMask = 0x14 / 4, DmaIntClear = 0x18 / 4,
                              DmaDesc0 = 0x60 / 4;
    // A descriptor's configuration: DESCRIPTOR_VALID, DEST_DATA_READY, SOURCE_DATA_VALID, and incrementing destination
    // and source; INTR_ON_PROCESS for the last of a chain (the controller interrupts at a chain's end anyway), CHAIN and
    // EXT_DESC_NEXT for the others (the next is an external descriptor, in DDR, in the same format).
    static constexpr uint32_t DmaCopy = (1u << 15) | (1u << 14) | (1u << 13) | (1u << 2) | 1u;
    static constexpr uint32_t DmaLast = 1u << 12, DmaChainExt = (1u << 11) | (1u << 10);
    struct Xfer {
        uint32_t src, dst, bytes;
    };

    static std::string uio(const char* name)
    {
        for (int i = 0; i < 32; ++i) {
            std::ifstream f("/sys/class/uio/uio" + std::to_string(i) + "/name");
            std::string s;
            if (f && std::getline(f, s) && s == name) return "/dev/uio" + std::to_string(i);
        }
        throw std::runtime_error(std::string("no UIO device named ") + name);
    }

    static int open_locked(const std::string& path, const char* what)
    {
        const int fd = ::open(path.c_str(), O_RDWR | O_SYNC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), std::string(what) + " " + path);
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            throw std::runtime_error(std::string(what) + " is in use by another process");
        }
        return fd;
    }

    static void* map(int fd, size_t bytes, const char* what)
    {
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), std::string("mmap ") + what);
        return p;
    }

    // Runs xfers_ as one chain: the first on internal descriptor 0, the rest on external descriptors in the buffer, each
    // pointing to the next; then waits for the chain's one interrupt (UIO: poll, then read the count).
    void chain()
    {
        const size_t k = xfers_.size();
        if (!k) return;
        if (k - 1 > MaxDescs) throw std::runtime_error("too many copies for one DMA chain");
        const double c0 = cpu();
        copies_ += static_cast<long long>(k);
        ++chains_;
        volatile uint32_t* ext = buf_ + DescOffset / 4;
        for (size_t i = 1; i < k; ++i) {                // external descriptor i - 1 holds copy i
            volatile uint32_t* e = ext + (i - 1) * 8;
            e[1] = xfers_[i].bytes;
            e[2] = xfers_[i].src;
            e[3] = xfers_[i].dst;
            e[4] = i + 1 < k ? BufPhys + DescOffset + static_cast<uint32_t>(i) * 32 : 0;
            e[0] = DmaCopy | (i + 1 < k ? DmaChainExt : DmaLast);
        }
        io_fence();                                      // the samples and descriptors reach memory before the copy starts
        volatile uint32_t* d = dma_ + DmaDesc0;
        d[1] = xfers_[0].bytes;
        d[2] = xfers_[0].src;
        d[3] = xfers_[0].dst;
        d[4] = k > 1 ? BufPhys + DescOffset : 0;
        d[0] = DmaCopy | (k > 1 ? DmaChainExt : DmaLast);
        dma_[DmaStart] = 1;
        pollfd p{dma_fd_, POLLIN, 0};
        uint32_t events;
        const bool done = ::poll(&p, 1, 2000) > 0 && ::read(dma_fd_, &events, 4) == 4;
        const uint32_t err = dma_[DmaIntStatus] & 0xE;
        if (!done && !err) throw std::runtime_error("the DMA controller did not finish a chain of copies within 2 s");
        if (err) {
            dma_[DmaIntClear] = err;
            throw std::runtime_error("the DMA controller reported an error copying to or from the channelizer");
        }
        io_fence();                                      // and the powers are read after it finished
        copy_cpu_ += cpu() - c0;
    }
    // A sample's part as the channelizer takes it: rounded to the nearest integer, ties away from zero, and clipped
    // to IN_W (18) bits. On RISC-V one conversion rounds that way (rmm) and saturates; clipping the integer after it
    // gives the same as clipping the float before, without the float compares and the branch on the sign.
    static int32_t to_input(float v, float lim)
    {
#if defined(__riscv)
        (void)lim;
        int32_t q;
        asm("fcvt.w.s %0, %1, rmm" : "=r"(q) : "f"(v));
        constexpr int32_t hi = (1 << 17) - 1, lo = -(1 << 17);
        return q > hi ? hi : q < lo ? lo : q;
#else
        const float c = std::clamp(v, -lim - 1, lim);
        return static_cast<int32_t>(c + (c < 0 ? -0.5f : 0.5f));
#endif
    }
    static double now()
    {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec + 1e-9 * t.tv_nsec;
    }

    static double cpu()
    {
        timespec t;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
        return t.tv_sec + 1e-9 * t.tv_nsec;
    }

    static void io_fence()
    {
#if defined(__riscv)
        asm volatile("fence iorw, iorw" ::: "memory");   // orders memory against the device's registers too
#else
        __sync_synchronize();
#endif
    }

    int n_, hop_;
    float gain_;
    int win_fd_ = -1, dma_fd_ = -1, buf_fd_ = -1;
    volatile uint32_t* w_ = nullptr;
    volatile uint32_t* dma_ = nullptr;
    uint32_t* buf_ = nullptr;
    long long sent_ = 0, frames_ = 0;
    enum { TConvert, TWait, TDma, TSink, NT };
    static constexpr const char* TNames[NT] = {"convert", "wait", "dma", "sink"};
    std::vector<Xfer> xfers_;
    long long chains_ = 0;
    double t_[NT] = {};
    double copy_cpu_ = 0;
    long long copies_ = 0;
    long long due_;                                      // samples sent when the next frame is due
};
#endif  // __linux__

PYBIND11_MODULE(_accel, m) {
    m.doc() = "C++ for cwskim's costliest stages (optional; NumPy is the fallback)";
    m.def("stft_powers", &stft_powers, py::arg("buf"), py::arg("window"), py::arg("hop"), py::arg("count"),
          py::arg("scale"), "Short-time FFT powers, as channelizer.Stft.process computes them.");
    py::class_<KeyState>(m, "KeyState", "CwDecoder's array stage, with its state: levels, smoothing, key state.")
        .def(py::init<int>(), py::arg("hist_len"))
        .def("step", &KeyState::step, py::arg("amp"), py::arg("span"), py::arg("w"), py::arg("noise"),
             py::arg("min_snr"), py::arg("start"), py::arg("floor_frac"), py::arg("floor_noise"))
        .def("clone", &KeyState::clone);
#if defined(__linux__)
    m.def("receive_iq", &receive_iq, py::arg("fd"), py::arg("nrx"), py::arg("max_samples"), py::arg("wait_s"),
          py::arg("last_seq"), "HL2Source's receive loop: (samples, lost, gaps, last_seq, packets).");
    py::class_<FabricStft>(m, "FabricStft", "The channelizer in a PolarFire board's fabric (see channelizer.py)")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast>, int, float>(),
             py::arg("window"), py::arg("hop"), py::arg("gain"))
        .def("process", &FabricStft::process, py::arg("iq"), py::arg("out_scale"))
        .def("process_ring", &FabricStft::process_ring, py::arg("iq"), py::arg("out_scale"), py::arg("ring"),
             py::arg("sums"), py::arg("pos"), py::arg("filled"))
        .def("frames_for", &FabricStft::frames_for, py::arg("m"))
        .def_property_readonly("n", &FabricStft::n)
        .def_property_readonly("frames", &FabricStft::frames)
        .def("timing", &FabricStft::timing);
#endif
    m.def("percentile_rows", &percentile_rows, py::arg("a"), py::arg("q"),
          "Each row's q-th percentile (linear interpolation), as decoder.percentile_rows.");
    m.def("percentile_cols", &percentile_cols, py::arg("a"), py::arg("q"), py::arg("cols") = py::none(),
          "Each column's q-th percentile over the rows (cols: only those columns).");
    m.def("ring_push", &ring_push, py::arg("ring"), py::arg("sums"), py::arg("pos"), py::arg("filled"), py::arg("p"),
          "Skimmer._push, keeping each bin's sum: returns (pos, filled).");
    m.def("split_log", &split_log, py::arg("values"), py::arg("first") = 1, py::arg("last") = 0,
          "Two-group split of log values (decoder.otsu): (split, short, long, geometric mean).");
}
