# Makefile: cocotb tests of the channelizer gateware (../rtl), with Verilator.
#
#   make                 all of them: the FFT at 16 and 256 points, the channelizer at 256 and 4096
#   make fft LOG2N=8     the FFT alone (test_fft.py, top fft_r2sdf)
#   make chan LOG2N=8    the whole channelizer (test_channelizer.py, top channelizer)
#   make block LOG2N=8   the channelizer behind its AXI4 window (test_block.py, top chan_block)
#   make model           the Python model against NumPy (pytest test_model.py)
#
# Each size builds in its own folder (sim_build/<top>_<LOG2N>). cocotb's Makefiles find their Python
# through cocotb-config on PATH, so the targets put $(VENV)/bin first on PATH for cocotb.mk. It needs cocotb 2.x and NumPy in the
# cwskim repository's .venv (requirements-cocotb.txt) and Verilator 5.036 or newer on PATH; VENV=... points
# at another virtual environment.

HERE  := $(abspath $(CURDIR))
HDL   := $(abspath $(HERE)/..)
ROOT  := $(abspath $(HDL)/../..)
VENV  ?= $(ROOT)/.venv
LOG2N ?= 8
HOP   ?= 60

RTL := $(addprefix $(HDL)/rtl/,channelizer.sv stft_framer.sv fft_r2sdf.sv fft_r2sdf_stage.sv fft_twiddle_rom.sv power_reorder.sv ram_sdp.sv chan_block.sv)
ROM := $(HDL)/rtl/fft_twiddle_rom.sv

.PHONY: all fft chan block model clean
all: model
	$(MAKE) fft LOG2N=4
	$(MAKE) fft LOG2N=8
	$(MAKE) chan LOG2N=8 HOP=60
	$(MAKE) chan LOG2N=12 HOP=960
	$(MAKE) block LOG2N=8 HOP=60
	$(MAKE) block LOG2N=12 HOP=960

# the twiddle ROMs are generated, not kept in git
$(ROM): $(HDL)/model/gen_twiddles.py
	python3 $< --out $@

fft: $(ROM)
	PATH="$(VENV)/bin:$$PATH" $(MAKE) -f $(HERE)/cocotb.mk TOP=fft_r2sdf TESTS=test_fft LOG2N=$(LOG2N) RTL="$(RTL)" VENV=$(VENV)

chan: $(ROM)
	PATH="$(VENV)/bin:$$PATH" $(MAKE) -f $(HERE)/cocotb.mk TOP=channelizer TESTS=test_channelizer LOG2N=$(LOG2N) HOP=$(HOP) RTL="$(RTL)" VENV=$(VENV)

block: $(ROM)
	PATH="$(VENV)/bin:$$PATH" $(MAKE) -f $(HERE)/cocotb.mk TOP=chan_block TESTS=test_block LOG2N=$(LOG2N) HOP=$(HOP) RTL="$(RTL)" VENV=$(VENV)

model:
	$(VENV)/bin/python -m pytest -q $(HERE)/test_model.py

clean:
	rm -rf sim_build results*.xml __pycache__
