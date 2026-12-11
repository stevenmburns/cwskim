// chan_test.cpp tests the channelizer in the fabric (../channelizer, in a board design built by ../Makefile) through its window at 0x6002_0000: the registers, then a stream of samples in
// and powers out, first with the processor's own loads and stores and then with the fabric DMA controller, every power compared bit for bit with the model's (the vectors that
// tools/export_vectors.py writes).
//
//   chan_test [vectors (default /tmp/chan_vectors.bin)]
//
// Load the overlay first (make load in this folder): the program finds the window and the DMA controller by their UIO names.
//
// The window holds a sample back (WREADY low) while two frames wait to be read, and a held write would stall whoever made it, processor or DMA controller. So the test never lets
// that happen: it sends the samples up to the one that makes the next frame due, waits for that frame (STATUS.READY), reads it, and goes on. At most one frame waits at a time.
// Samples go in from, and powers out to, the cached view of the u-dma-buf buffer (udmabuf-ddr-c0, at 0x8800_0000), which the fabric DMA sees coherently (Board/Peripherals.md in ../PolarFire-Discovery).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "dma_controller.hpp"

namespace {

constexpr std::uint32_t Window = 0x60020000u, Samples = Window, Powers = Window + 0x1000;
constexpr unsigned RegControl = 0x2000, RegHop = 0x2004, RegWinAddr = 0x2008, RegWinData = 0x200C, RegStatus = 0x2010, RegFrames = 0x2014, RegParams = 0x2018;
constexpr std::uint32_t StatusReady = 1, StatusUnderflow = 2, StatusPaired = 4;
constexpr std::uint32_t BufferPhys = 0x88000000u;              // udmabuf-ddr-c0
constexpr std::uint32_t SampleOffset = 0, PowerOffset = 1u << 20;  // where in the buffer each goes

std::string uioByName(const char *name)
{
    for (int i = 0; i < 16; ++i) {
        std::ifstream f("/sys/class/uio/uio" + std::to_string(i) + "/name");
        std::string s;
        if (f && std::getline(f, s) && s == name) return "/dev/uio" + std::to_string(i);
    }
    return {};
}

double now()
{
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

struct Vectors {
    unsigned log2n = 0, hop = 0, frames = 0, count = 0;
    std::vector<std::int32_t> window, samples;   // samples: re, im pairs
    std::vector<std::uint32_t> powers;           // float32 bits, frames * N

    bool load(const char *path)
    {
        std::ifstream f(path, std::ios::binary);
        char magic[4];
        std::uint32_t h[4];
        if (!f.read(magic, 4) || std::memcmp(magic, "CHN1", 4) || !f.read(reinterpret_cast<char *>(h), sizeof h)) return false;
        log2n = h[0]; hop = h[1]; frames = h[2]; count = h[3];
        const unsigned n = 1u << log2n;
        window.resize(n); samples.resize(2 * count); powers.resize(std::size_t(frames) * n);
        return f.read(reinterpret_cast<char *>(window.data()), n * 4) && f.read(reinterpret_cast<char *>(samples.data()), samples.size() * 4)
               && f.read(reinterpret_cast<char *>(powers.data()), powers.size() * 4);
    }
};

}  // namespace

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/tmp/chan_vectors.bin";
    Vectors v;
    if (!v.load(path)) { std::printf("cannot read the vectors %s (make vectors, then make run-test)\n", path); return 2; }
    const unsigned n = 1u << v.log2n;

    const std::string win = uioByName("chan-window"), dmaPath = uioByName("dma-controller@60010000");
    if (win.empty() || dmaPath.empty()) { std::printf("no UIO device chan-window or dma-controller@60010000: load the overlay (make load)\n"); return 2; }
    const int wfd = ::open(win.c_str(), O_RDWR | O_SYNC), bfd = ::open("/dev/udmabuf-ddr-c0", O_RDWR);
    void *wm = wfd < 0 ? MAP_FAILED : ::mmap(nullptr, 0x4000, PROT_READ | PROT_WRITE, MAP_SHARED, wfd, 0);
    void *bm = bfd < 0 ? MAP_FAILED : ::mmap(nullptr, 2u << 20, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
    DmaController dma(dmaPath.c_str());
    if (wm == MAP_FAILED || bm == MAP_FAILED || !dma.ok()) { std::printf("cannot map %s, /dev/udmabuf-ddr-c0 and %s\n", win.c_str(), dmaPath.c_str()); return 2; }
    auto *w = static_cast<volatile std::uint32_t *>(wm);
    auto *buf = static_cast<volatile std::uint32_t *>(bm);
    auto reg = [&](unsigned off) -> volatile std::uint32_t & { return w[off / 4]; };

    int failures = 0, checks = 0;
    auto check = [&](bool ok, const std::string &what) {
        ++checks;
        if (!ok) ++failures;
        std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
        return ok;
    };

    std::printf("window %s, DMA controller %s, vectors: N %u, hop %u, %u frames\n", win.c_str(), dmaPath.c_str(), n, v.hop, v.frames);

    // ---- the registers
    const std::uint32_t params = reg(RegParams);
    // bits 31 to 24: the bands sharing the channelizer (0 in a build from before them); this test uses whichever BAND is set
    if (!check((params & 0xFFFFFF) == (v.log2n | 18u << 8 | 2u << 16), "PARAMS says LOG2N " + std::to_string(params & 0xFF) + ", IN_W 18, KEEP 2, as the vectors need, and " + std::to_string(params >> 24) + " bands")) return 1;
    reg(RegHop) = 123;
    check(reg(RegHop) == 123, "HOP reads back");
    reg(RegWinAddr) = 5;
    check(reg(RegWinAddr) == 5, "WIN_ADDR reads back");

    auto setup = [&]() {
        reg(RegHop) = v.hop;
        reg(RegWinAddr) = 0;
        for (unsigned i = 0; i < n; ++i) reg(RegWinData) = static_cast<std::uint32_t>(v.window[i]) & 0x3FFFF;
        reg(RegControl) = 1;
        reg(RegStatus) = StatusUnderflow;
    };
    setup();
    check(reg(RegWinAddr) == 0, "WIN_ADDR went round the whole window");
    check(reg(RegStatus) == StatusPaired && reg(RegFrames) == 0, "after a reset: between samples, no frame, no underflow");

    // ---- a stream: send(first, last) puts samples [first, last) in, read(f) takes frame f out into `got`
    std::vector<std::uint32_t> got(n);
    auto stream = [&](const char *how, auto send, auto read) {
        setup();
        unsigned sent = 0, bad = 0, firstBad = ~0u, frameReady = 0;
        double sendTime = 0, readTime = 0;
        for (unsigned f = 0; f < v.frames; ++f) {
            const unsigned due = n + f * v.hop;
            double t0 = now();
            if (!send(sent, due)) return;
            sent = due;
            double t1 = now();
            sendTime += t1 - t0;
            unsigned spin = 0;
            while (!(reg(RegStatus) & StatusReady) && ++spin < 1000000) {}
            if (spin >= 1000000) { check(false, std::string(how) + ": frame " + std::to_string(f) + " became ready"); return; }
            ++frameReady;
            t0 = now();
            if (!read(f)) return;
            readTime += now() - t0;
            unsigned wrong = 0;
            for (unsigned i = 0; i < n; ++i) wrong += got[i] != v.powers[std::size_t(f) * n + i];
            if (wrong && firstBad == ~0u) firstBad = f;
            bad += wrong;
        }
        check(frameReady == v.frames && bad == 0,
              std::string(how) + ": every power of all " + std::to_string(v.frames) + " frames is the model's" +
                  (bad ? " (" + std::to_string(bad) + " differ, first in frame " + std::to_string(firstBad) + ")" : ""));
        const std::uint32_t status = reg(RegStatus);
        check(reg(RegFrames) == v.frames && status == StatusPaired, std::string(how) + ": FRAMES counts them, no underflow, between samples (STATUS " + std::to_string(status) + ")");
        std::printf("      %u samples in %.2f ms, %u powers out in %.2f ms\n", sent, sendTime * 1e3, v.frames * n, readTime * 1e3);
    };

    // with the processor's loads and stores
    stream("processor", [&](unsigned a, unsigned b) {
               for (unsigned i = a; i < b; ++i) {
                   reg(0) = static_cast<std::uint32_t>(v.samples[2 * i]);
                   reg(0) = static_cast<std::uint32_t>(v.samples[2 * i + 1]);
               }
               return true;
           },
           [&](unsigned) {
               for (unsigned i = 0; i < n; ++i) got[i] = w[0x1000 / 4];
               return true;
           });

    // with the DMA controller, through the cached buffer: copies of at most 4 KB
    for (unsigned i = 0; i < 2 * v.count; ++i) buf[SampleOffset / 4 + i] = static_cast<std::uint32_t>(v.samples[i]);
    double dmaUs = 0;
    unsigned copies = 0;
    stream("DMA", [&](unsigned a, unsigned b) {
               for (std::uint32_t at = a * 8, end = b * 8; at < end;) {
                   const std::uint32_t bytes = std::min<std::uint32_t>(DmaController::MaxBytes, end - at);
                   const double us = dma.copy(BufferPhys + SampleOffset + at, Samples, bytes);
                   ++copies;
                   if (us <= 0) return check(false, "a copy of samples into the window");
                   dmaUs += us;
                   at += bytes;
               }
               return true;
           },
           [&](unsigned) {
               for (std::uint32_t at = 0; at < n * 4; at += DmaController::MaxBytes) {
                   const std::uint32_t bytes = std::min<std::uint32_t>(DmaController::MaxBytes, n * 4 - at);
                   buf[(PowerOffset + at + bytes) / 4 - 1] = 0xDEADBEEF;
                   const double us = dma.copy(Powers, BufferPhys + PowerOffset + at, bytes);
                   ++copies;
                   if (us <= 0) return check(false, "a copy of powers out of the window");
                   dmaUs += us;
               }
               for (unsigned i = 0; i < n; ++i) got[i] = buf[PowerOffset / 4 + i];
               return true;
           });
    std::printf("      %u copies of at most 4 KB, none failed\n", copies);
    std::printf("      the DMA copies themselves: %.2f ms, for %.1f ms of signal at 192 ksps\n", dmaUs * 1e-3, (n + (v.frames - 1) * v.hop) / 192.0);

    std::printf("%d of %d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}
