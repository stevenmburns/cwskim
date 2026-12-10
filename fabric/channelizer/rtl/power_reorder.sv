// power_reorder: bins to powers, in the order the skimmer uses, as float32.
//
// It takes the FFT's bins as they come (bit-reversed order, each with its index), computes
// p = re^2 + im^2 exactly, and converts p to an IEEE float32 (rounded to nearest, ties up; p is an
// integer, so it is exact below 2^24). Each power goes into one of two frame buffers at the shifted
// position (index + N/2) mod N, so a frame reads out from -fs/2 to +fs/2 - 1 bin: the layout of
// cwskim's channelizer (np.fft.fftshift). The other buffer reads out meanwhile, as a stream with
// out_ready (out_last on the last power of a frame). If a frame finishes while the buffer it needs is
// still being read, it overwrites it and raises `overrun` (sticky until reset): the reader fell a
// whole frame behind.
//
// The processor scales the powers itself (one constant per frame size and window).

module power_reorder #(
    parameter int LOG2N = 12,
    parameter int W     = 31,
    localparam int N    = 1 << LOG2N
) (
    input  logic                clk,
    input  logic                rst,
    input  logic                in_valid,
    input  logic [LOG2N-1:0]    in_index,
    input  logic                in_last,
    input  logic signed [W-1:0] in_re,
    input  logic signed [W-1:0] in_im,
    output logic                out_valid,
    input  logic                out_ready,
    output logic [31:0]         out_data,
    output logic                out_last,
    output logic                overrun
);
    localparam int PW = 2 * W;                 // re^2 + im^2 < 2^(2W - 1)

    localparam int EW = $clog2(PW) + 1;       // the leading one's position, or -1 for zero

    // integer to float32, round to nearest with ties up, in two clocks: the position e of the leading
    // one (lead), then the shift and the rounding (to_float)
    function automatic logic signed [EW-1:0] lead(input logic [PW-1:0] p);
        lead = -1;
        for (int b = 0; b < PW; b++) if (p[b]) lead = EW'(b);
    endfunction

    function automatic logic [31:0] to_float(input logic [PW-1:0] p, input logic signed [EW-1:0] le);
        int e;
        logic [PW:0] m;
        e = int'(le);
        if (e < 0) return 32'd0;
        if (e <= 23) m = (PW+1)'(p) << (23 - e);
        else begin
            m = (PW+1)'(p >> (e - 23)) + (PW+1)'(p[e - 24]);
            if (m[24]) begin
                m = m >> 1;
                e = e + 1;
            end
        end
        return {1'b0, 8'(e + 127), m[22:0]};
    endfunction

    // ---- stage 1: the squares; stage 1b: the power
    logic             s_valid, s_last;
    logic [LOG2N-1:0] s_addr;
    logic [PW-1:0]    sq_re, sq_im;
    logic             p_valid, p_last;
    logic [LOG2N-1:0] p_addr;
    logic [PW-1:0]    p;
    logic signed [PW-1:0] xr, xi;
    always_comb begin
        xr = PW'(in_re);
        xi = PW'(in_im);
    end
    always_ff @(posedge clk) begin
        s_valid <= in_valid && !rst;
        if (in_valid) begin
            sq_re  <= xr * xr;
            sq_im  <= xi * xi;
            s_addr <= in_index + LOG2N'(N / 2);
            s_last <= in_last;
        end
        p_valid <= s_valid && !rst;
        if (s_valid) begin
            p      <= sq_re + sq_im;
            p_addr <= s_addr;
            p_last <= s_last;
        end
    end

    // ---- stage 2: where the leading one is
    logic             n_valid, n_last;
    logic [LOG2N-1:0] n_addr;
    logic [PW-1:0]    n_p;
    logic signed [EW-1:0] n_e;
    always_ff @(posedge clk) begin
        n_valid <= p_valid && !rst;
        if (p_valid) begin
            n_p    <= p;
            n_e    <= lead(p);
            n_addr <= p_addr;
            n_last <= p_last;
        end
    end

    // ---- stage 3: float, into the frame buffer being filled
    logic [31:0] buf0 [N];
    logic [31:0] buf1 [N];
    logic        wb;                        // the buffer being filled
    logic        full [2];                  // a buffer holds a whole frame not yet read
    logic        rb;                        // the buffer being read
    logic        reading;
    logic        fresh;                     // the next power starts a frame
    logic [LOG2N-1:0] ra;

    wire done_read = reading && (!out_valid || out_ready) && ra == LOG2N'(N - 1);
    wire take      = !reading && full[rb];

    always_ff @(posedge clk) begin
        if (rst) begin
            wb <= 1'b0; rb <= 1'b0; reading <= 1'b0; full[0] <= 1'b0; full[1] <= 1'b0; fresh <= 1'b1;
            overrun <= 1'b0; out_valid <= 1'b0; out_last <= 1'b0;
        end else begin
            if (n_valid) begin
                if (wb) buf1[n_addr] <= to_float(n_p, n_e);
                else    buf0[n_addr] <= to_float(n_p, n_e);
                // a frame that starts on a buffer not yet read out: the reader is a frame behind
                if (fresh && (full[wb] || (reading && rb == wb))) overrun <= 1'b1;
                fresh <= n_last;
                if (n_last) begin
                    full[wb] <= 1'b1;
                    wb <= !wb;
                end
            end
            // reading: one power a clock while the consumer takes them
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (take) begin
                reading <= 1'b1;
                ra      <= '0;
            end else if (reading && (!out_valid || out_ready)) begin
                out_data  <= rb ? buf1[ra] : buf0[ra];
                out_valid <= 1'b1;
                out_last  <= ra == LOG2N'(N - 1);
                ra        <= ra + 1'b1;
                if (done_read) begin
                    reading  <= 1'b0;
                    full[rb] <= 1'b0;
                    rb       <= !rb;
                end
            end
        end
    end
endmodule
