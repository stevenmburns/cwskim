# fabric: cwskim's gateware

The channelizer here does cwskim's short-time FFT in the PolarFire SoC Discovery Kit's fabric, and `FabricStft` in
`../src/cwskim/_accel.cpp` streams samples into it and powers out of it with the fabric's DMA controller. The two change
together, so they live in one repository.

| Folder | What it holds |
|---|---|
| [`channelizer/`](channelizer/README.md) | The gateware: RTL, a bit-exact Python model, cocotb tests, a synthesis check, and `board/`, which adds it to the board design |
| [`app/`](app/README.md) | `chan_test`, its test on the board, and the device-tree overlay that gives Linux its window |
| `PolarFire-Discovery/` | A git submodule: [Clifford Heath's PolarFire-Discovery](https://git.polyplex.org/cjh/PolarFire-Discovery), which builds the board design, the Linux image and the programs for the board |

```sh
make submodule   # once, after cloning cwskim (or clone with --recurse-submodules)
make test        # the channelizer's tests: Verilator 5.036 or newer, and cocotb (channelizer/test/requirements-cocotb.txt)
make board       # on the machine with Libero: Microchip's base design with HSS, and the channelizer at 0x6002_0000
make board-check
make program CONFIRM=yes   # on the machine with the board
make app         # chan_test and its overlay, in PolarFire-Discovery's build image
```

`make board` is PolarFire-Discovery's `make ref-build REF_DEMO= REF_HSS=yes` with `FIC0_ADDON=channelizer/board`. That
option puts a block kept outside PolarFire-Discovery on slave 2 of the FIC0 interconnect; `channelizer/board/Makefile`
says what the folder gives it. The build goes into `build/board` here, not into the submodule.

The submodule follows the branch `fic0-addon` of the fork https://git.polyplex.org/stevenmburns/PolarFire-Discovery,
which adds `FIC0_ADDON` to Clifford's main. When his main has it, point the submodule back at his repository.
