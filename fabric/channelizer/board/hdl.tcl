# Appended to script_support/hdl_source.tcl in the build copy of Microchip's reference design (make ref-build CHAN=yes, see
# Board/README.md): the channelizer's SystemVerilog (Channelizer.hdl/rtl, which the Makefile copied into script_support/hdl).
project_settings -verilog_mode SYSTEM_VERILOG
foreach f {ram_sdp fft_twiddle_rom fft_r2sdf_stage fft_r2sdf stft_framer power_reorder channelizer chan_block chan_top} {
    import_files -library work -hdl_source hdl/$f.sv
}
