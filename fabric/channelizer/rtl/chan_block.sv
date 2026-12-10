// chan_block: the channelizer behind an AXI4 slave window, for the fabric DMA controller and the processor.
//
// It sits on slave 2 of the FIC0 interconnect (16 KB at 0x6002_0000, Board/chan/) and runs on the FIC0 clock. The
// DMA controller copies samples from DDR into the sample window and powers from the power window back to DDR; the
// processor sets it up through the registers. Address bits 13 to 12 choose (the rest of the address inside a window
// is ignored, so FIXED and INCR bursts do the same):
//
//   0x0000  samples   write only. Two beats a sample: the real part, then the imaginary part, each in the low IN_W
//                     bits (sign-extended or not: the high bits are ignored). The imaginary beat waits (WREADY low)
//                     while the channelizer cannot take the sample: no sample or frame is ever lost.
//   0x1000  powers    read only. A beat takes the next power (float32, a frame of N from -fs/2 up). With none ready
//                     for TIMEOUT clocks it returns 0 and sets UNDERFLOW; read a frame when STATUS.READY says one is.
//   0x2000  registers single words:
//             +0x00 CONTROL   write 1 to bit 0: reset the channelizer (frames, the sample pairing, the flags,
//                             every band's stream); the window, the hop and BAND are kept. Write 1 to bit 1: reset
//                             the stream of the band BAND names, and no other's
//             +0x04 HOP       samples between frames (read and write)
//             +0x08 WIN_ADDR  the next window coefficient to write (read and write)
//             +0x0C WIN_DATA  write: coefficient WIN_ADDR = the low 18 bits, round(2^16 w); WIN_ADDR goes up by one
//             +0x10 STATUS    bit 0 READY (a frame of powers is waiting), bit 1 UNDERFLOW (sticky; write 1 to clear),
//                             bit 2 PAIRED (no imaginary part is awaited: the sample stream is between samples)
//             +0x14 FRAMES    frames whose last power has been read, since reset (wraps)
//             +0x18 PARAMS    LOG2N in bits 7 to 0, IN_W in bits 15 to 8, KEEP in bits 23 to 16, BANDS in bits 31 to
//                             24 (0 in a build from before bands)
//             +0x1C BAND      the band the next samples belong to, 0 to BANDS - 1 (read and write). Each band has
//                             its own stream of samples, kept in the framer: change it between samples, and only
//                             once the powers of every frame of the last band have been read, since the powers of
//                             all bands come out of the one power window in the order their frames were due
//   0x3000  nothing: DECERR
//
// Bursts must be 32 bits wide (AxSIZE 2), INCR or FIXED, one at a time in each direction; another size or a WRAP
// burst gets SLVERR on every beat and does nothing. A write beat with a byte strobe other than 4'hF is dropped: 4'h0
// silently (the MSS sends those to pad a burst), others with SLVERR. A read of the sample window or a write to the
// power window gets SLVERR. Register beats that do not name a register read 0 and write nothing.

module chan_block #(
    parameter int LOG2N   = 12,
    parameter int IN_W    = 18,
    parameter int KEEP    = 2,
    parameter int IdBits  = 9,
    parameter int TIMEOUT = 64,
    parameter int BANDS   = 8,
    localparam int BW     = BANDS > 1 ? $clog2(BANDS) : 1
) (
    input  logic              aclk,
    input  logic              aresetn,

    input  logic [IdBits-1:0] awid,
    input  logic [13:0]       awaddr,
    input  logic [7:0]        awlen,
    input  logic [2:0]        awsize,
    input  logic [1:0]        awburst,
    input  logic              awvalid,
    output logic              awready,
    input  logic [31:0]       wdata,
    input  logic [3:0]        wstrb,
    input  logic              wlast,
    input  logic              wvalid,
    output logic              wready,
    output logic [IdBits-1:0] bid,
    output logic [1:0]        bresp,
    output logic              bvalid,
    input  logic              bready,

    input  logic [IdBits-1:0] arid,
    input  logic [13:0]       araddr,
    input  logic [7:0]        arlen,
    input  logic [2:0]        arsize,
    input  logic [1:0]        arburst,
    input  logic              arvalid,
    output logic              arready,
    output logic [IdBits-1:0] rid,
    output logic [31:0]       rdata,
    output logic [1:0]        rresp,
    output logic              rlast,
    output logic              rvalid,
    input  logic              rready
);
    localparam int HOP_W = 16;
    localparam logic [1:0] Okay = 2'b00, SlvErr = 2'b10, DecErr = 2'b11;
    // a burst's kind
    localparam logic [2:0] KSamples = 3'd0, KPowers = 3'd1, KRegs = 3'd2, KDecErr = 3'd3, KSlvErr = 3'd4;

    function automatic logic [2:0] kind(input logic [13:0] a, input logic [2:0] size, input logic [1:0] burst);
        if (a[13:12] == 2'd3) return KDecErr;
        if (size != 3'd2 || burst == 2'b10 || burst == 2'b11) return KSlvErr;
        return {1'b0, a[13:12]};
    endfunction

    // ---- reset: the bus's, or CONTROL bit 0 (one clock)
    logic soft_rst, rst;
    always_ff @(posedge aclk) rst <= !aresetn || soft_rst;

    // ---- the channelizer and its settings
    logic                   s_valid, s_ready;
    logic signed [IN_W-1:0] s_re, re_q;
    logic [HOP_W-1:0]       hop;
    logic                   win_we;
    logic [LOG2N-1:0]       win_addr;
    logic signed [17:0]     win_data;
    logic                   p_valid, p_ready, p_last;
    logic [31:0]            p_data;
    logic                   framer_overrun, power_overrun;   // cannot happen behind this window (flow control)
    logic [LOG2N-1:0]       win_wa;                          // the address of the coefficient on win_data
    logic                   r_underflow;                     // a power read found none for TIMEOUT clocks
    logic [BW-1:0]          band;
    logic                   band_rst;

    channelizer #(.LOG2N(LOG2N), .IN_W(IN_W), .KEEP(KEEP), .HOP_W(HOP_W), .BANDS(BANDS)) u_chan (
        .clk(aclk), .rst, .band, .band_rst, .s_valid, .s_ready, .s_re, .s_im(IN_W'(wdata)), .hop, .win_we, .win_addr(win_wa), .win_data,
        .p_valid, .p_ready, .p_data, .p_last, .framer_overrun, .power_overrun
    );
    assign s_re = re_q;

    // ---- the write channel
    logic              aw_active, b_pending, w_bad, have_re;
    logic [2:0]        aw_kind;
    logic [5:0]        aw_reg;
    logic [IdBits-1:0] bid_q;
    logic [1:0]        bresp_q;
    logic              underflow;

    wire w_full  = wstrb == 4'hF;
    wire w_none  = wstrb == 4'h0;
    // the imaginary beat of a sample waits for the channelizer
    wire w_hold  = aw_kind == KSamples && have_re && w_full && !s_ready;
    assign awready = !aw_active && !b_pending;
    assign wready  = aw_active && !w_hold;
    wire w_take  = wvalid && wready;
    assign s_valid = w_take && aw_kind == KSamples && have_re && w_full;
    assign bid     = bid_q;
    assign bresp   = bresp_q;
    assign bvalid  = b_pending;

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            aw_active <= 1'b0; b_pending <= 1'b0; w_bad <= 1'b0; aw_kind <= '0; aw_reg <= '0; bid_q <= '0; bresp_q <= Okay;
            have_re <= 1'b0; re_q <= '0; hop <= HOP_W'(960); win_addr <= '0; win_we <= 1'b0; win_data <= '0; soft_rst <= 1'b0;
            underflow <= 1'b0; win_wa <= '0; band <= '0; band_rst <= 1'b0;
        end else begin
            soft_rst   <= 1'b0;
            band_rst   <= 1'b0;
            win_we <= 1'b0;
            if (b_pending && bready) b_pending <= 1'b0;
            if (awvalid && awready) begin
                aw_active <= 1'b1;
                aw_kind   <= kind(awaddr, awsize, awburst);
                aw_reg    <= awaddr[7:2];
                bid_q     <= awid;
                w_bad     <= 1'b0;
            end
            if (w_take) begin
                if (!w_full && !w_none) w_bad <= 1'b1;
                if (w_full) begin
                    case (aw_kind)
                        KSamples: begin
                            if (!have_re) re_q <= IN_W'(wdata);
                            have_re <= !have_re;
                        end
                        KRegs: case (aw_reg)
                            6'd0: begin
                                if (wdata[0]) soft_rst <= 1'b1;
                                if (wdata[1]) band_rst <= 1'b1;
                            end
                            6'd1: hop <= wdata[HOP_W-1:0];
                            6'd2: win_addr <= wdata[LOG2N-1:0];
                            6'd3: begin
                                win_we   <= 1'b1;
                                win_wa   <= win_addr;
                                win_data <= wdata[17:0];
                                win_addr <= win_addr + 1'b1;
                            end
                            6'd4: if (wdata[1]) underflow <= 1'b0;
                            6'd7: if (BANDS > 1 && wdata < 32'(BANDS)) band <= wdata[BW-1:0];
                            default: ;
                        endcase
                        default: ;
                    endcase
                end
                if (wlast) begin
                    aw_active <= 1'b0;
                    b_pending <= 1'b1;
                    bresp_q   <= aw_kind == KDecErr ? DecErr
                               : (aw_kind == KSlvErr || aw_kind == KPowers || w_bad || (!w_full && !w_none)) ? SlvErr : Okay;
                end
            end
            if (r_underflow) underflow <= 1'b1;
            if (soft_rst) begin
                have_re   <= 1'b0;
                underflow <= 1'b0;
            end
        end
    end
    // ---- the read channel: one beat at a time, each registered on R
    logic              ar_active;
    logic [2:0]        ar_kind;
    logic [5:0]        ar_reg;
    logic [IdBits-1:0] rid_q;
    logic [7:0]        ar_len, ar_beat;
    logic [31:0]       rdata_q;
    logic [1:0]        rresp_q;
    logic              rvalid_q, rlast_q;
    logic [$clog2(TIMEOUT+1)-1:0] wait_n;
    logic [31:0]       frames;

    assign arready = !ar_active;
    assign rid     = rid_q;
    assign rdata   = rdata_q;
    assign rresp   = rresp_q;
    assign rlast   = rlast_q;
    assign rvalid  = rvalid_q;

    wire r_free    = ar_active && (!rvalid_q || rready) && !(rvalid_q && rlast_q);   // room for the next beat
    wire r_power   = r_free && ar_kind == KPowers;
    assign p_ready = r_power && p_valid;
    wire r_timeout = r_power && !p_valid && wait_n == ($clog2(TIMEOUT+1))'(TIMEOUT);
    assign r_underflow = r_timeout;
    wire r_beat    = r_free && (ar_kind != KPowers || p_valid || r_timeout);

    function automatic logic [31:0] reg_read(input logic [5:0] r);
        case (r)
            6'd1: return 32'(hop);
            6'd2: return 32'(win_addr);
            6'd4: return {29'd0, !have_re, underflow, p_valid};
            6'd5: return frames;
            6'd6: return {8'(BANDS), 8'(KEEP), 8'(IN_W), 8'(LOG2N)};
            6'd7: return 32'(band);
            default: return 32'd0;
        endcase
    endfunction

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            ar_active <= 1'b0; ar_kind <= '0; ar_reg <= '0; rid_q <= '0; ar_len <= '0; ar_beat <= '0;
            rdata_q <= '0; rresp_q <= Okay; rvalid_q <= 1'b0; rlast_q <= 1'b0; wait_n <= '0; frames <= '0;
        end else begin
            if (rvalid_q && rready) begin
                rvalid_q <= 1'b0;
                if (rlast_q) begin
                    ar_active <= 1'b0;
                    rlast_q   <= 1'b0;
                end
            end
            if (arvalid && arready) begin
                ar_active <= 1'b1;
                ar_kind   <= kind(araddr, arsize, arburst);
                ar_reg    <= araddr[7:2];
                rid_q     <= arid;
                ar_len    <= arlen;
                ar_beat   <= '0;
                wait_n    <= '0;
            end
            if (r_power && !p_valid && !r_timeout) wait_n <= wait_n + 1'b1;
            if (r_beat) begin
                rvalid_q <= 1'b1;
                rlast_q  <= ar_beat == ar_len;
                ar_beat  <= ar_beat + 1'b1;
                wait_n   <= '0;
                case (ar_kind)
                    KPowers:  begin rdata_q <= p_valid ? p_data : 32'd0; rresp_q <= Okay; end
                    KRegs:    begin rdata_q <= reg_read(ar_reg);         rresp_q <= Okay; end
                    KDecErr:  begin rdata_q <= 32'd0;                    rresp_q <= DecErr; end
                    default:  begin rdata_q <= 32'd0;                    rresp_q <= SlvErr; end
                endcase
            end
            if (p_ready && p_last) frames <= frames + 1'b1;
            if (rst) frames <= '0;
        end
    end
endmodule
