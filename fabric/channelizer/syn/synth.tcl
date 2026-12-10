# synth.tcl: synthesis alone (Synplify Pro, through Libero) of the channelizer as the top, for its size and a first
# timing estimate. The Makefile runs it in build/<LOG2N>/, with the RTL beside it in rtl/ (the size set in channelizer.sv). No place and route: the top's ports
# are not pins of the board.

set MHZ   [lindex $argv 0]
set prj   channelizer_syn

file delete -force ./$prj
new_project -name $prj -location ./$prj -family PolarFireSoC -die MPFS095T -package FCSG325 \
    -die_voltage 1.0 -speed -1 -part_range EXT -hdl VERILOG
project_settings -verilog_mode SYSTEM_VERILOG

foreach f {ram_sdp fft_twiddle_rom fft_r2sdf_stage fft_r2sdf stft_framer power_reorder channelizer} {
    import_files -library work -hdl_source ./rtl/$f.sv
}
build_design_hierarchy
set_root -module {channelizer::work}
# Libero's default maps every ROM to logic; let the twiddle tables' syn_romstyle put the large ones in LSRAM
configure_tool -name {SYNTHESIZE} -params {ROM_TO_LOGIC:false}

set period [format %.3f [expr {1000.0 / $MHZ}]]
set sdc [open ./channelizer.sdc w]
puts $sdc "create_clock -name clk -period $period \[get_ports clk\]"
close $sdc
import_files -sdc ./channelizer.sdc
organize_tool_files -tool {SYNTHESIZE} -file ./$prj/constraint/channelizer.sdc -module {channelizer::work} -input_type {constraint}

if {[catch {run_tool -name {SYNTHESIZE}} err]} { puts "SYNTHESIZE failed: $err" }
save_project
puts "synth.tcl finished"
