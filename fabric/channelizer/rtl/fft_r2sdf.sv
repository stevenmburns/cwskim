// fft_r2sdf: a streaming N-point FFT, radix-2 single-path delay feedback, decimation in frequency.
//
// Frames of N complex samples go in one a clock, in natural order; the bins come out one a clock, in
// bit-reversed order, each with its bin number (out_index). Bin k is sum_n x[n] exp(-2 pi i n k / N),
// computed with full growth: the data path is IN_W + LOG2N + 1 bits wide, so no input overflows, and
// the only rounding is one per twiddle multiplication (see fft_r2sdf_stage). There is no scaling to
// choose: weak signals keep every bit, which is what a skimmer looking for signals near the noise wants.
// model/channelizer_model.py computes the same bins bit for bit.
//
// Handshake. The core takes a frame only from the start of one of its N-clock blocks: in_ready is high
// at the start of a block and stays high through a frame, so once a frame has started, the core takes
// each sample the moment it is offered (in_valid may drop inside a frame: the core then waits). The
// bins of a frame come out LAT = N - 2 + 2 LOG2N clocks of work after its first sample. When no frame
// follows, the core feeds itself zeros, in whole blocks, until the last frame's bins are out, and
// in_ready is low while it finishes such a block; the bins of those zeros are not flagged valid.
// Results never wait: the consumer takes out_valid as it comes.

module fft_r2sdf #(
    parameter int LOG2N = 12,
    parameter int IN_W  = 18,
    parameter int F     = 16,
    localparam int N    = 1 << LOG2N,
    localparam int W    = IN_W + LOG2N + 1
) (
    input  logic                 clk,
    input  logic                 rst,
    input  logic                 in_valid,
    output logic                 in_ready,
    input  logic signed [IN_W-1:0] in_re,
    input  logic signed [IN_W-1:0] in_im,
    output logic                 out_valid,
    output logic [LOG2N-1:0]     out_index,
    output logic                 out_last,
    output logic signed [W-1:0]  out_re,
    output logic signed [W-1:0]  out_im
);
    // Clocks of work from a frame's first sample to its first bin. Each stage takes P clocks of work from
    // input to output (its products, then its output register: fft_r2sdf_stage), so stage s sees the
    // stream OFF(s) = N - (N >> s) + P s clocks after stage 0 (each stage delays it by half its block, plus
    // its registers), and the bins leave LAT = N - 2 + P LOG2N clocks after the first sample.
    localparam int P   = 2;
    localparam int LAT = N - 2 + P * LOG2N;
    localparam int PB  = $clog2(LAT + 1);

    logic [LOG2N-1:0] gcount;        // position of the next sample in its block
    logic             in_frame;      // inside a frame: the next sample is part of it
    logic [PB-1:0]    pending;       // clocks of work until the last frame's bins are all out
    logic [31:0]      ecount;        // clocks of work since reset (wraps; only its low bits matter)
    logic             filled;        // the pipeline has done LAT clocks of work
    logic             real_blk [4];  // which recent blocks were frames, not zeros

    assign in_ready = in_frame || gcount == '0;
    wire accept = in_valid && in_ready;
    wire drain  = !in_frame && !accept && (pending != '0 || gcount != '0);
    wire en     = accept || drain;

    // the stages
    logic signed [W-1:0] sr [LOG2N+1];
    logic signed [W-1:0] si [LOG2N+1];
    assign sr[0] = accept ? W'(in_re) : '0;
    assign si[0] = accept ? W'(in_im) : '0;

    for (genvar s = 0; s < LOG2N; s++) begin : g_stage
        // stage s sees the stream N - (N >> s) + P s clocks of work after stage 0
        localparam int OFF = N - (N >> s) + P * s;
        wire [LOG2N-1:0] pos = gcount - LOG2N'(OFF);
        fft_r2sdf_stage #(.LOG2N(LOG2N), .S(s), .W(W), .F(F)) u_stage (
            .clk, .en, .pos,
            .x_re(sr[s]), .x_im(si[s]), .y_re(sr[s+1]), .y_im(si[s+1])
        );
    end

    // which output slot the last stage writes on this clock of work
    wire [31:0]      oslot = ecount - 32'(LAT);
    wire [LOG2N-1:0] opos  = oslot[LOG2N-1:0];

    function automatic logic [LOG2N-1:0] bitrev(input logic [LOG2N-1:0] v);
        for (int i = 0; i < LOG2N; i++) bitrev[i] = v[LOG2N-1-i];
    endfunction

    always_ff @(posedge clk) begin
        out_valid <= 1'b0;
        if (rst) begin
            gcount   <= '0;
            in_frame <= 1'b0;
            pending  <= '0;
            ecount   <= '0;
            filled   <= 1'b0;
            for (int b = 0; b < 4; b++) real_blk[b] <= 1'b0;
        end else if (en) begin
            if (gcount == '0) real_blk[ecount[LOG2N+1:LOG2N]] <= accept;
            gcount <= gcount + 1'b1;
            if (accept) in_frame <= gcount != LOG2N'(N - 1);
            if (accept && gcount == LOG2N'(N - 1)) pending <= PB'(LAT);
            else if (pending != '0) pending <= pending - 1'b1;
            ecount <= ecount + 1'b1;
            if (ecount == 32'(LAT - 1)) filled <= 1'b1;
            if (filled || ecount == 32'(LAT)) begin
                out_valid <= real_blk[oslot[LOG2N+1:LOG2N]];
                out_index <= bitrev(opos);
                out_last  <= opos == LOG2N'(N - 1);
            end
        end
    end
    assign out_re = sr[LOG2N];
    assign out_im = si[LOG2N];
endmodule
