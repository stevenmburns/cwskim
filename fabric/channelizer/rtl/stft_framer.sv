// stft_framer: cut a sample stream into overlapping, windowed frames for the FFT.
//
// Samples arrive at the radio's rate (far below the clock), at most one a clock, and are never refused.
// The framer keeps the last 2N in a ring. After the Nth sample, and then after every `hop` samples, it
// starts a frame: the N newest samples, oldest first, each times its window coefficient. So frame f
// covers samples f*hop .. f*hop + N - 1, as cwskim's channelizer frames them. The ring holds twice a
// frame, so samples that arrive while a frame is read out never land on it.
//
// The window is a RAM that the processor writes (win_we, win_addr, win_data): coefficients are
// round(2^WIN_F w), WIN_W bits signed, so 1.0 is exact. A windowed sample is rounded once and keeps
// KEEP more fractional bits than the input: (x * w + 2^(WIN_F-KEEP-1)) >>> (WIN_F - KEEP), IN_W + KEEP
// bits, which cannot overflow.
//
// Several bands can share the framer (BANDS): each has its own ring and its own count of samples and of samples
// since its last frame, and `band` says whose the sample on s_valid is. A frame keeps the band it was cut from, so
// `band` may change at any sample; band_rst clears that band's stream (its ring position and counts) and no other's.
// The window and the hop are the same for every band. The ring RAM holds 2N samples for each band (BANDS rounded up
// to a power of two).
//
// A frame starts only while start_ok is high (the channelizer lowers it while the power stage has no
// buffer for another frame); frame_start marks the clock it starts. s_ready is low while a sample
// would make a frame due with another still waiting to start: a source that waits for s_ready never
// loses a frame. A frame due while another waits anyway is dropped and raises `overrun` (sticky until
// reset).

module stft_framer #(
    parameter int LOG2N = 12,
    parameter int IN_W  = 18,
    parameter int WIN_W = 18,
    parameter int WIN_F = 16,
    parameter int KEEP  = 2,
    parameter int HOP_W = 16,
    parameter int BANDS = 1,
    localparam int N    = 1 << LOG2N,
    localparam int OW   = IN_W + KEEP,
    localparam int BW   = BANDS > 1 ? $clog2(BANDS) : 1
) (
    input  logic                    clk,
    input  logic                    rst,
    input  logic [BW-1:0]           band,
    input  logic                    band_rst,
    // samples
    input  logic                    s_valid,
    output logic                    s_ready,
    input  logic signed [IN_W-1:0]  s_re,
    input  logic signed [IN_W-1:0]  s_im,
    input  logic                    start_ok,
    output logic                    frame_start,
    // settings
    input  logic [HOP_W-1:0]        hop,
    input  logic                    win_we,
    input  logic [LOG2N-1:0]        win_addr,
    input  logic signed [WIN_W-1:0] win_data,
    // frames, to the FFT
    output logic                    f_valid,
    input  logic                    f_ready,
    output logic signed [OW-1:0]    f_re,
    output logic signed [OW-1:0]    f_im,
    output logic                    overrun
);
    localparam int PW = IN_W + WIN_W;

    localparam int RAW = LOG2N + 1 + $clog2(BANDS);   // the ring RAM's address: the band, then the place in its ring

    // ---- each band's ring of its last 2N samples (re and im in one word, in u_ring below) and its counts
    logic [LOG2N:0]   wp_a    [BANDS];           // where the band's next sample goes
    logic [LOG2N:0]   have_a  [BANDS];           // the band's samples so far, up to N
    logic [HOP_W-1:0] since_a [BANDS];           // its samples since its last frame was due
    wire  [LOG2N:0]   wp    = wp_a[band];
    wire  [LOG2N:0]   have  = have_a[band];
    wire  [HOP_W-1:0] since = since_a[band];

    // ---- when frames are due
    logic             pend;                      // a frame is due and waits to start
    logic [LOG2N:0]   pend_base;                 // its oldest sample
    logic [BW-1:0]    pend_band;                 // and its band
    logic             due;
    wire would_due = (have == (LOG2N+1)'(N - 1)) || (have == (LOG2N+1)'(N) && since == hop - 1'b1);
    always_comb due = s_valid && would_due;
    assign s_ready = !(pend && !start && would_due);

    // ---- reading a frame out
    localparam int DEPTH = 4;
    logic           active;                      // reading a frame
    logic [LOG2N:0] base;
    logic [BW-1:0]  base_band;
    logic [LOG2N:0] i;                           // next sample of the frame to read
    logic           a_valid, b_valid;
    logic signed [IN_W-1:0]  a_re, a_im;
    logic signed [WIN_W-1:0] a_w;
    logic signed [OW-1:0]    b_re, b_im;
    logic signed [OW-1:0]    q_re [DEPTH];
    logic signed [OW-1:0]    q_im [DEPTH];
    logic [2:0]              q_n;                // DEPTH is 4
    logic [$clog2(DEPTH)-1:0] q_rd, q_wr;

    wire start = !active && pend && start_ok;
    assign frame_start = start;
    wire issue = active && (32'(q_n) + 32'(a_valid) + 32'(b_valid)) < DEPTH;
    wire pop   = f_valid && f_ready;
    wire push  = b_valid;

    assign f_valid = q_n != '0;
    assign f_re    = q_re[q_rd];
    assign f_im    = q_im[q_rd];

    function automatic logic signed [OW-1:0] windowed(input logic signed [IN_W-1:0] x, input logic signed [WIN_W-1:0] w);
        logic signed [PW-1:0] p;
        p = PW'(x) * PW'(w) + (PW'(1) <<< (WIN_F - KEEP - 1));
        return OW'(p >>> (WIN_F - KEEP));
    endfunction

    // the RAMs, read with a clock: sample i of the frame and its window coefficient
    wire [LOG2N:0] rp = base + i;                // wraps inside the band's ring
    ram_sdp #(.DW(2 * IN_W), .AW(RAW)) u_ring (
        .clk, .we(s_valid), .waddr(RAW'({band, wp})), .wdata({s_re, s_im}), .re(issue), .raddr(RAW'({base_band, rp})),
        .rdata({a_re, a_im})
    );
    ram_sdp #(.DW(WIN_W), .AW(LOG2N)) u_win (
        .clk, .we(win_we), .waddr(win_addr), .wdata(win_data), .re(issue), .raddr(i[LOG2N-1:0]), .rdata(a_w)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            for (int b = 0; b < BANDS; b++) begin
                wp_a[b] <= '0; have_a[b] <= '0; since_a[b] <= '0;
            end
            pend <= 1'b0; overrun <= 1'b0;
            active <= 1'b0; a_valid <= 1'b0; b_valid <= 1'b0;
            q_n <= '0; q_rd <= '0; q_wr <= '0;
        end else begin
            if (band_rst) begin
                wp_a[band] <= '0; have_a[band] <= '0; since_a[band] <= '0;
            end else if (s_valid) begin
                wp_a[band] <= wp + 1'b1;
                if (have != (LOG2N+1)'(N)) have_a[band] <= have + 1'b1;
                since_a[band] <= due ? '0 : since + 1'b1;
            end
            // a frame due: the N samples of the band up to and including this one
            if (due && !band_rst) begin
                if (pend && !start) overrun <= 1'b1;
                else begin
                    pend <= 1'b1;
                    pend_base <= wp + 1'b1 - (LOG2N+1)'(N);
                    pend_band <= band;
                end
            end else if (start) pend <= 1'b0;

            if (start) begin
                active    <= 1'b1;
                base      <= pend_base;
                base_band <= pend_band;
                i         <= '0;
            end
            // read: ring and window, then the product, then the queue
            a_valid <= issue;
            if (issue) begin
                i    <= i + 1'b1;
                if (i == (LOG2N+1)'(N - 1)) active <= 1'b0;
            end
            b_valid <= a_valid;
            if (a_valid) begin
                b_re <= windowed(a_re, a_w);
                b_im <= windowed(a_im, a_w);
            end
            if (push) begin
                q_re[q_wr] <= b_re;
                q_im[q_wr] <= b_im;
                q_wr <= q_wr + 1'b1;
            end
            if (pop) q_rd <= q_rd + 1'b1;
            q_n <= q_n + (push ? 3'd1 : 3'd0) - (pop ? 3'd1 : 3'd0);
        end
    end
endmodule
