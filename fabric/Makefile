# fabric/Makefile: cwskim's gateware, the channelizer, and the board design that carries it. The board design is
# Microchip's base design as PolarFire-Discovery builds it (the submodule PolarFire-Discovery), with channelizer/board
# as its FIC0 add-on. Run "make" here to list the targets; README.md says more.

PFD         := PolarFire-Discovery
ADDON       := $(abspath channelizer/board)
BOARD_BUILD ?= $(abspath build/board)

.DEFAULT_GOAL := help
.PHONY: help submodule board board-check program test app

help:
	@echo "cwskim's gateware (README.md). The board targets need Libero, as PolarFire-Discovery's Board/README.md says."
	@echo "  make submodule     fetch PolarFire-Discovery at the commit this repository pins"
	@echo "  make board         build the base design with HSS and the channelizer into $(BOARD_BUILD) (about an hour)"
	@echo "  make board-check   check that build: flow finished, timing met, job exported"
	@echo "  make program       program its job (PolarFire-Discovery's make program: CONFIRM=yes, and FPEXPRESS= or JOB= as there)"
	@echo "  make test          the channelizer's cocotb tests and its model's (channelizer/test; Verilator and cocotb)"
	@echo "  make app           chan_test and the overlay, for the board (app/README.md)"

submodule:
	git -C .. submodule update --init fabric/$(PFD)

$(PFD)/Board/Makefile:
	@echo "$(PFD) is empty: run make submodule"; exit 1

board: $(PFD)/Board/Makefile
	$(MAKE) -C $(PFD)/Board ref-build REF_DEMO= REF_HSS=yes FIC0_ADDON=$(ADDON) REF_BUILD=$(BOARD_BUILD)

board-check: $(PFD)/Board/Makefile
	$(MAKE) -C $(PFD)/Board ref-check-build REF_BUILD=$(BOARD_BUILD)

program: $(PFD)/Board/Makefile
	$(MAKE) -C $(PFD)/Board program REF_BUILD=$(BOARD_BUILD)

test:
	$(MAKE) -C channelizer/test

app: $(PFD)/Board/Makefile
	$(MAKE) -C app
