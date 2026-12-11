# Inserted into script_support/components/FIC_0_PERIPHERALS.tcl before its last lines (FIC0_ADDON in PolarFire-Discovery's Board/Makefile):
# the channelizer (../rtl/chan_top.sv) as an HDL core with an AXI4 slave interface, on slave 2 of FIC0_INITIATOR (16 KB at 0x6002_0000, which
# the Makefile turns into an AXI4 slave), and on the FIC0 clock and reset, as the DMA controller and the fabric RAM are.
create_hdl_core -file {hdl/chan_top.sv} -module {chan_top} -library {work} -package {}
hdl_core_add_bif -hdl_core_name {chan_top} -bif_definition {AXI4:AMBA:AMBA4:slave} -bif_name {AXI_TARGET} -signal_map {\
"AWID:AXI_AWID" \
"AWADDR:AXI_AWADDR" \
"AWLEN:AXI_AWLEN" \
"AWSIZE:AXI_AWSIZE" \
"AWBURST:AXI_AWBURST" \
"AWLOCK:AXI_AWLOCK" \
"AWCACHE:AXI_AWCACHE" \
"AWPROT:AXI_AWPROT" \
"AWQOS:AXI_AWQOS" \
"AWREGION:AXI_AWREGION" \
"AWUSER:AXI_AWUSER" \
"AWVALID:AXI_AWVALID" \
"AWREADY:AXI_AWREADY" \
"WDATA:AXI_WDATA" \
"WSTRB:AXI_WSTRB" \
"WLAST:AXI_WLAST" \
"WUSER:AXI_WUSER" \
"WVALID:AXI_WVALID" \
"WREADY:AXI_WREADY" \
"BID:AXI_BID" \
"BRESP:AXI_BRESP" \
"BUSER:AXI_BUSER" \
"BVALID:AXI_BVALID" \
"BREADY:AXI_BREADY" \
"ARID:AXI_ARID" \
"ARADDR:AXI_ARADDR" \
"ARLEN:AXI_ARLEN" \
"ARSIZE:AXI_ARSIZE" \
"ARBURST:AXI_ARBURST" \
"ARLOCK:AXI_ARLOCK" \
"ARCACHE:AXI_ARCACHE" \
"ARPROT:AXI_ARPROT" \
"ARQOS:AXI_ARQOS" \
"ARREGION:AXI_ARREGION" \
"ARUSER:AXI_ARUSER" \
"ARVALID:AXI_ARVALID" \
"ARREADY:AXI_ARREADY" \
"RID:AXI_RID" \
"RDATA:AXI_RDATA" \
"RRESP:AXI_RRESP" \
"RLAST:AXI_RLAST" \
"RUSER:AXI_RUSER" \
"RVALID:AXI_RVALID" \
"RREADY:AXI_RREADY" }
sd_instantiate_hdl_core -sd_name ${sd_name} -hdl_core_name {chan_top} -instance_name {CHAN_0}
sd_connect_pins -sd_name ${sd_name} -pin_names {"CHAN_0:AXI_TARGET" "FIC0_INITIATOR:AXI4mslave2" }
sd_connect_pins -sd_name ${sd_name} -pin_names {"ACLK" "CHAN_0:AXI_ACLK" }
sd_connect_pins -sd_name ${sd_name} -pin_names {"ARESETN" "CHAN_0:AXI_ARESETN" }
