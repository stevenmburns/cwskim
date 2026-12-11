# fabric/app: the channelizer in the fabric, from Linux

`chan_test` tests the channelizer ([../channelizer](../channelizer/README.md)) on the board, through its AXI4 window at
`0x6002_0000`. It needs the board design that `make board` in `..` builds.

```sh
make                                  # chan_test and chan_window.dtbo (in the build image's container: Apps/apps.mk in ../PolarFire-Discovery)
make vectors                          # build/chan_vectors.bin, from the channelizer's model
make load BOARD=root@<board>          # the overlay: /dev/uioN named chan-window
make run-test BOARD=root@<board>
```

If the build image is on another machine, `make remote BUILD_HOST=<host>` compiles `chan_test` and the overlay in that
image over ssh, and `make -o chan_test -o chan_window.dtbo run-test BOARD=root@<board>` then runs the result without
trying to compile it locally.

Load the overlay only on a design with the channelizer: an access to an address that no block answers stalls the processor.

The test checks the registers, then streams 8 frames of 4096 points (hop 960) twice: once with the processor's own loads
and stores, and once with the fabric DMA controller copying samples from the cached `u-dma-buf` buffer into the window
and powers back out to it. Every power must equal the model's bit for bit. It sends samples only up to the one that
makes the next frame due, then reads that frame. So it never makes the window hold a write back, which would stall the
processor or the DMA controller until someone read.

First run, 2026-12-09:

| | Samples in (10,816) | Powers out (32,768) |
|---|---|---|
| Processor loads and stores | 1.3 ms | 5.4 ms |
| DMA controller, 54 copies of up to 4 KB | 1.6 ms | 2.8 ms |

That is 56 ms of signal at 192 ksps. With DMA, each copy waits for its interrupt; the processor is idle during the copy
itself, which is about 3.5 ms of the total.
