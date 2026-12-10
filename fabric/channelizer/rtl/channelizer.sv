// channelizer: cwskim's short-time FFT in the fabric. IQ samples in, one frame of N float32 powers
// out every `hop` samples.
//
//   samples --> stft_framer --> fft_r2sdf --> power_reorder --> powers
//               (ring, hop,      (N points,     (|X|^2, float32,
//                window)          full growth)    fftshift order)
//
// Frame f is the window times samples f*hop .. f*hop + N - 1; its powers come out from -fs/2 up, as
// cwskim.channelizer.Stft.process lays them out, but unscaled: power k is |X_k|^2 of the integer
// transform of the windowed samples (window coefficients round(2^16 w), KEEP extra bits on the
// windowed samples), so the processor multiplies by one constant to get cwskim's values.
//
// At 192 ksps and N = 4096 (hop 960), a frame is 4096 clocks of FFT work every 960 samples: at
// 100 MHz the core is busy about 4% of the time for one receiver.

module channelizer #(
    parameter int LOG2N = 12,
    parameter int IN_W  = 18,
    parameter int KEEP  = 2,
    parameter int HOP_W = 16,
    parameter int BANDS = 1,                       // bands sharing it (stft_framer): each its own ring of samples
    localparam int BW   = BANDS > 1 ? $clog2(BANDS) : 1,
    localparam int FW   = IN_W + KEEP,             // windowed samples, into the FFT
    localparam int W    = FW + LOG2N + 1           // bins
) (
    input  logic                   clk,
    input  logic                   rst,
    input  logic [BW-1:0]          band,            // the band of the samples on s_valid
    input  logic                   band_rst,        // clears that band's stream, and no other's
    input  logic                   s_valid,
    output logic                   s_ready,         // a sample is taken when s_valid and s_ready are both high
    input  logic signed [IN_W-1:0] s_re,
    input  logic signed [IN_W-1:0] s_im,
    input  logic [HOP_W-1:0]       hop,
    input  logic                   win_we,
    input  logic [LOG2N-1:0]       win_addr,
    input  logic signed [17:0]     win_data,
    output logic                   p_valid,
    input  logic                   p_ready,
    output logic [31:0]            p_data,
    output logic                   p_last,
    output logic                   framer_overrun,
    output logic                   power_overrun
);
    logic                 f_valid, f_ready;
    logic signed [FW-1:0] f_re, f_im;
    logic                 b_valid, b_last;
    logic [LOG2N-1:0]     b_index;
    logic signed [W-1:0]  b_re, b_im;

    // Frames between the framer and the reader: started and not yet read out to their last power. The
    // power stage has two buffers, so at most two may be in flight; the framer waits for a third, and
    // nothing is lost however slowly the powers are read (s_ready holds the samples back meanwhile).
    logic       frame_start;
    logic [1:0] in_flight;
    wire        frame_read = p_valid && p_ready && p_last;
    always_ff @(posedge clk) begin
        if (rst) in_flight <= '0;
        else     in_flight <= in_flight + 2'(frame_start) - 2'(frame_read);
    end

    stft_framer #(.LOG2N(LOG2N), .IN_W(IN_W), .WIN_W(18), .WIN_F(16), .KEEP(KEEP), .HOP_W(HOP_W), .BANDS(BANDS)) u_framer (
        .clk, .rst, .band, .band_rst, .s_valid(s_valid && s_ready), .s_ready, .s_re, .s_im, .start_ok(in_flight < 2'd2), .frame_start,
        .hop, .win_we, .win_addr, .win_data,
        .f_valid, .f_ready, .f_re, .f_im, .overrun(framer_overrun)
    );

    fft_r2sdf #(.LOG2N(LOG2N), .IN_W(FW), .F(16)) u_fft (
        .clk, .rst, .in_valid(f_valid), .in_ready(f_ready), .in_re(f_re), .in_im(f_im),
        .out_valid(b_valid), .out_index(b_index), .out_last(b_last), .out_re(b_re), .out_im(b_im)
    );

    power_reorder #(.LOG2N(LOG2N), .W(W)) u_power (
        .clk, .rst, .in_valid(b_valid), .in_index(b_index), .in_last(b_last), .in_re(b_re), .in_im(b_im),
        .out_valid(p_valid), .out_ready(p_ready), .out_data(p_data), .out_last(p_last), .overrun(power_overrun)
    );
endmodule
