// chan_top: chan_block with the AXI4 port that the FIC0 interconnect's slave 2 has (Board/chan/fic0.tcl maps it onto
// the AXI_TARGET interface): the widths of FIC0_INITIATOR, the signals chan_block does not use tied or ignored.

module chan_top #(
    parameter int LOG2N = 12
) (
    input  logic         AXI_ACLK,
    input  logic         AXI_ARESETN,
    input  logic [8:0]   AXI_AWID,
    input  logic [37:0]  AXI_AWADDR,
    input  logic [7:0]   AXI_AWLEN,
    input  logic [2:0]   AXI_AWSIZE,
    input  logic [1:0]   AXI_AWBURST,
    input  logic [1:0]   AXI_AWLOCK,
    input  logic [3:0]   AXI_AWCACHE,
    input  logic [2:0]   AXI_AWPROT,
    input  logic [3:0]   AXI_AWQOS,
    input  logic [3:0]   AXI_AWREGION,
    input  logic [0:0]   AXI_AWUSER,
    input  logic         AXI_AWVALID,
    output logic         AXI_AWREADY,
    input  logic [31:0]  AXI_WDATA,
    input  logic [3:0]   AXI_WSTRB,
    input  logic         AXI_WLAST,
    input  logic [0:0]   AXI_WUSER,
    input  logic         AXI_WVALID,
    output logic         AXI_WREADY,
    output logic [8:0]   AXI_BID,
    output logic [1:0]   AXI_BRESP,
    output logic [0:0]   AXI_BUSER,
    output logic         AXI_BVALID,
    input  logic         AXI_BREADY,
    input  logic [8:0]   AXI_ARID,
    input  logic [37:0]  AXI_ARADDR,
    input  logic [7:0]   AXI_ARLEN,
    input  logic [2:0]   AXI_ARSIZE,
    input  logic [1:0]   AXI_ARBURST,
    input  logic [1:0]   AXI_ARLOCK,
    input  logic [3:0]   AXI_ARCACHE,
    input  logic [2:0]   AXI_ARPROT,
    input  logic [3:0]   AXI_ARQOS,
    input  logic [3:0]   AXI_ARREGION,
    input  logic [0:0]   AXI_ARUSER,
    input  logic         AXI_ARVALID,
    output logic         AXI_ARREADY,
    output logic [8:0]   AXI_RID,
    output logic [31:0]  AXI_RDATA,
    output logic [1:0]   AXI_RRESP,
    output logic         AXI_RLAST,
    output logic [0:0]   AXI_RUSER,
    output logic         AXI_RVALID,
    input  logic         AXI_RREADY
);
    assign AXI_BUSER = '0;
    assign AXI_RUSER = '0;

    chan_block #(.LOG2N(LOG2N), .IN_W(18), .KEEP(2), .IdBits(9)) u_block (
        .aclk(AXI_ACLK), .aresetn(AXI_ARESETN),
        .awid(AXI_AWID), .awaddr(AXI_AWADDR[13:0]), .awlen(AXI_AWLEN), .awsize(AXI_AWSIZE), .awburst(AXI_AWBURST),
        .awvalid(AXI_AWVALID), .awready(AXI_AWREADY),
        .wdata(AXI_WDATA), .wstrb(AXI_WSTRB), .wlast(AXI_WLAST), .wvalid(AXI_WVALID), .wready(AXI_WREADY),
        .bid(AXI_BID), .bresp(AXI_BRESP), .bvalid(AXI_BVALID), .bready(AXI_BREADY),
        .arid(AXI_ARID), .araddr(AXI_ARADDR[13:0]), .arlen(AXI_ARLEN), .arsize(AXI_ARSIZE), .arburst(AXI_ARBURST),
        .arvalid(AXI_ARVALID), .arready(AXI_ARREADY),
        .rid(AXI_RID), .rdata(AXI_RDATA), .rresp(AXI_RRESP), .rlast(AXI_RLAST), .rvalid(AXI_RVALID), .rready(AXI_RREADY)
    );
endmodule
