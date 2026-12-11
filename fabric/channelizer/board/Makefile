# Makefile: the channelizer as a block of the board design. PolarFire-Discovery's Board/Makefile takes this folder as
# FIC0_ADDON (its rule ref-fic0-addon-patch, and ../../Makefile here, which runs it) and puts the block on slave 2 of the
# FIC0 interconnect, with:
#   end_addr   the window's last address: 16 KB at 0x6002_0000
#   hdl.tcl    appended to the build copy's script_support/hdl_source.tcl
#   fic0.tcl   inserted into its FIC_0_PERIPHERALS.tcl
#
#   make hdl OUT=<folder>   copy the channelizer's SystemVerilog into the folder and generate its twiddle ROM there

HERE := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
RTL  := ram_sdp.sv fft_r2sdf_stage.sv fft_r2sdf.sv stft_framer.sv power_reorder.sv channelizer.sv chan_block.sv chan_top.sv

.PHONY: hdl
hdl:
	@test -n "$(OUT)" || { echo "Name the folder: make hdl OUT=<folder>"; exit 1; }
	cp $(addprefix $(HERE)/../rtl/,$(RTL)) $(OUT)/
	python3 $(HERE)/../model/gen_twiddles.py --out $(OUT)/fft_twiddle_rom.sv
