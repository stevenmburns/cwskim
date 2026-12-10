// ram_sdp: a simple dual-port block RAM (LSRAM) on one clock, one write port and one registered read port.
// When re is high, the word at raddr appears on rdata after the edge; rdata holds while re is low. A read of
// the address written on the same edge returns the old word. Written as CoreIP/core_ram_sdp.sv is, which
// Synplify maps to LSRAM; inferred inside the framer, the sample ring went to the small RAMs instead.

module ram_sdp #(
    parameter int DW = 36,
    parameter int AW = 13
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [DW-1:0] wdata,
    input  logic          re,
    input  logic [AW-1:0] raddr,
    output logic [DW-1:0] rdata
);
    logic [DW-1:0] mem [2**AW] /* synthesis syn_ramstyle = "lsram" */;

    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (re) rdata <= mem[raddr];
    end
endmodule
