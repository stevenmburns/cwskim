# Makefile: synthesis alone of the channelizer with Libero's Synplify Pro, on the machine that has Libero
# (Libero/README.md in ../../PolarFire-Discovery). It reports the resources and Synplify's timing estimate; nothing is placed or programmed.
#
#   make synth                  LOG2N=12, a 100 MHz clock
#   make synth LOG2N=11 MHZ=125
#   make report                 the summary of the last run (build/report.txt)

include ../../PolarFire-Discovery/tools/common.mk
include ../../PolarFire-Discovery/Libero/libero.mk

LOG2N ?= 12
MHZ   ?= 100
BUILD := build/$(LOG2N)
SRR    = $(BUILD)/channelizer_syn/synthesis/channelizer.srr

.PHONY: synth report clean
synth: libero-check
	rm -rf $(BUILD) && mkdir -p $(BUILD)/rtl
	cp ../rtl/*.sv $(BUILD)/rtl/
	python3 ../model/gen_twiddles.py --out $(BUILD)/rtl/fft_twiddle_rom.sv
	sed -i 's/parameter int LOG2N = 12,/parameter int LOG2N = $(LOG2N),/' $(BUILD)/rtl/channelizer.sv
	grep -q "parameter int LOG2N = $(LOG2N)," $(BUILD)/rtl/channelizer.sv
	cp synth.tcl $(BUILD)/
	cd $(BUILD) && $(LIBERO) script:synth.tcl "script_args:$(MHZ)" logfile:build.log >build.out 2>&1 || true
	@test -f $(SRR) || { echo "No Synplify report: see $(BUILD)/build.log"; exit 1; }
	$(MAKE) --no-print-directory report

report:
	@grep -E -i "^@E|error" $(SRR) | head -20 || true
	@sed -n '/Performance Summary/,/Clock Relationships/p' $(SRR) | head -20
	@sed -n '/Resource Usage Report/,/Mapper successful/p' $(SRR) | head -80

clean:
	rm -rf build
