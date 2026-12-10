# cocotb.mk: one cocotb run (Makefile runs it with TOP, TESTS, LOG2N, HOP, RTL and the venv on PATH).

SIM ?= verilator
TOPLEVEL_LANG ?= verilog
COCOTB_TOPLEVEL := $(TOP)
COCOTB_TEST_MODULES := $(TESTS)
SIM_BUILD := sim_build/$(TOP)_$(LOG2N)
COCOTB_RESULTS_FILE := results_$(TOP)_$(LOG2N).xml
VERILOG_SOURCES := $(RTL)
COMPILE_ARGS += -GLOG2N=$(LOG2N) -Wno-fatal
# the tests read the sizes from the environment
export LOG2N
export HOP

include $(shell cocotb-config --makefiles)/Makefile.sim
