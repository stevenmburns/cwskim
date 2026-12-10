// fft_r2sdf_stage: one stage of the radix-2 single-path delay-feedback FFT (decimation in frequency).
//
// Stage S works on blocks of L = N >> S samples, H = L / 2. For each block the first H samples go into
// a delay line of H; while the second H arrive, the stage puts out the sums a + b (a from the delay
// line, b arriving) and stores the differences a - b. During the first half of the next block it puts
// out those differences times the twiddle W_L^k = exp(-2 pi i k / L), k = 0..H-1, while the new
// block's first half goes into the delay line. So the output stream of each block is its H sums, then
// its H twiddled differences, H clocks later: the in-place DIF butterfly, one sample a clock.
//
// `pos` is the position of the current input within its block (the core derives it from one counter;
// only the low LOG2N - S bits are used). Everything advances on `en` only.
//
// Twiddles are round(2^F cos), round(-2^F sin), rounded half away from zero, F + 2 bits signed, so
// W = 1, -1 and -j are exact; fft_twiddle_rom.sv holds them (model/gen_twiddles.py writes it). A product
// is rounded once: (d * w + 2^(F-1)) >>> F. The data width W leaves room for full growth (the core sets
// it), so nothing here saturates.

module fft_r2sdf_stage #(
    parameter int LOG2N = 12,
    parameter int S     = 0,
    parameter int W     = 31,
    parameter int F     = 16
) (
    input  logic                 clk,
    input  logic                 en,
    input  logic [LOG2N-1:0]     pos,
    input  logic signed [W-1:0]  x_re,
    input  logic signed [W-1:0]  x_im,
    output logic signed [W-1:0]  y_re,
    output logic signed [W-1:0]  y_im
);
    localparam int N   = 1 << LOG2N;
    localparam int LB  = LOG2N - S;          // log2 of the block length L
    localparam int H   = 1 << (LB - 1);      // half block, the delay
    localparam int HB  = (LB > 1) ? LB - 1 : 1;
    localparam int PW  = W + F + 3;          // products and their sums

    // The delay line, a circular buffer of H samples, and the twiddle table are block RAMs with registered reads.
    // Their addresses run one ahead: on a clock of work the stage reads the entries that the next clock of work
    // uses (ptr + 1, k + 1), and on an idle clock the ones that the current position uses, so d and tw always hold
    // the entries of the current position, also after a pause or a reset. The read address never equals the write
    // address of the same clock (H > 1), so the order of read and write does not matter.
    localparam int DW = 2 * W;
    logic [HB-1:0]        ptr = '0;  // where the delay line starts does not matter
    logic signed [W-1:0]  d_re, d_im;

    wire          second = pos[LB-1];                        // the second half of the block
    wire [HB-1:0] k      = (LB > 1) ? pos[HB-1:0] : '0;      // index within the half

    wire signed [W-1:0] s_re = second ? d_re - x_re : x_re;    // what goes into the delay line
    wire signed [W-1:0] s_im = second ? d_im - x_im : x_im;

    if (H > 1) begin : g_ram
        logic [DW-1:0] dl [H];
        wire  [HB-1:0] raddr = en ? ptr + 1'b1 : ptr;
        always_ff @(posedge clk) begin
            if (en) dl[ptr] <= {s_re, s_im};
            {d_re, d_im} <= dl[raddr];
        end
    end else begin : g_reg
        always_ff @(posedge clk) if (en) {d_re, d_im} <= {s_re, s_im};
    end

    // the twiddles of this stage: W_L^k = W_N^(k << S), generated from the model (fft_twiddle_rom.sv)
    logic signed [F+1:0] tw_re, tw_im;
    fft_twiddle_rom #(.LOG2N(LOG2N), .S(S)) u_tw (
        .clk, .en(1'b1), .addr((LB > 1 && en) ? k + 1'b1 : k), .re(tw_re), .im(tw_im)
    );

    // Two clocks of work from input to output (the core's P): the four products of the twiddled difference
    // and the sum a + b are registered, then the products' sums are rounded into y.
    localparam int MW = W + F + 2;           // one product: W-bit data times an (F + 2)-bit twiddle
    logic signed [MW-1:0] m_rr, m_ii, m_ri, m_ir;
    logic signed [W-1:0]  sum_re, sum_im;
    logic                 second_q;
    logic signed [PW-1:0] pr, pi;
    always_comb begin
        pr = PW'(m_rr) - PW'(m_ii) + (PW'(1) <<< (F - 1));
        pi = PW'(m_ri) + PW'(m_ir) + (PW'(1) <<< (F - 1));
    end

    always_ff @(posedge clk) begin
        if (en) begin
            m_rr     <= MW'(d_re) * MW'(tw_re);
            m_ii     <= MW'(d_im) * MW'(tw_im);
            m_ri     <= MW'(d_re) * MW'(tw_im);
            m_ir     <= MW'(d_im) * MW'(tw_re);
            sum_re   <= d_re + x_re;
            sum_im   <= d_im + x_im;
            second_q <= second;
            if (second_q) begin
                y_re <= sum_re;
                y_im <= sum_im;
            end else begin
                y_re <= W'(pr >>> F);
                y_im <= W'(pi >>> F);
            end
            if (H > 1) ptr <= ptr + 1'b1;                    // H is a power of two: it wraps by itself
        end
    end

    if (F != 16) begin : g_f
        initial $fatal(1, "fft_r2sdf_stage: the twiddle tables are for F = 16");
    end
endmodule
