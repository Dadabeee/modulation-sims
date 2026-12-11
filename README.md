# modulation-sims

A compact Python lab, built to be reproducible, that studies **BPSK at real baseband with coherent detection over AWGN**.
It puts a symbol-rate baseline next to a transmitter and receiver that use pulse shaping, draws an eye diagram, and shows
the actual error counts that sit behind each BER point. NumPy does the numerical work, Matplotlib draws the figures,
and `unittest` runs the tests.

## Reproducing the experiments

Python 3.12 and the pinned dependencies are required. Run these from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_demo.py --bits 200000 --seed 2026
```

Windows users should activate with `.venv\Scripts\Activate.ps1` rather than `source`.
Four figures are written to `images/`, two tables of measurements to `results/`, and `results/manifest.json` records
the seeds, the filter and channel settings, and library versions. Nothing is displayed in a graphical window.
CI executes the tests plus a smaller demo without a display, and then uploads the resulting figures and CSVs as an artifact.

The experiments can also be run one at a time with `main_ber.py`, `main_ber_fullchain.py`, `main_eye.py` and
`main_constellation.py`. Both BER scripts take `--bits`, `--seed` and `--output-dir`. To measure rare errors more
precisely, raise the bit budget, for instance `--bits 2000000`.

## Conventions for signal and noise

Mapping is **0 → −1, 1 → +1**. A positive sample at the receiver is decided as 1, anything else as 0.
One uncoded BPSK symbol is carried by each bit.

In the full chain the signal is upsampled by a factor of eight and shaped with a symmetric **root-raised-cosine (RRC)**
pulse of 81 taps and roll-off 0.35. Every pulse satisfies `sum(h**2) = 1`. At the receiver the matched filter is the
time-reversed pulse. Because the convolutions are full linear ones, the tails are kept, and the two group delays of
40 samples each sum to 80 samples. A pair of finite RRC filters only approximates the raised-cosine response: for this
filter the biggest response at a symbol-spaced offset from the centre is roughly 0.00582, so some ISI remains, though
little. [RRC filtering and finite-length effects](https://www.mathworks.com/help/signal/ref/rcosdesign.html).

Every horizontal axis shows **Eb/N0**, not the SNR of the average sample power of the waveform.
With sample time normalized, amplitude A and pulse h:

```text
Eb = A² sum(h²) = 1
gamma_b = 10**(EbN0_dB / 10)
variance of each real noise sample = N0/2 = Eb / (2 gamma_b)
```

Since the matched filter has unit energy, the noise variance is unchanged at each decision sample.
Noise power is never estimated from the payload in use or from the quiet guards.
At eight samples per symbol the nominal average power of the waveform is about 1/8, which means 0 dB Eb/N0 lines up
with roughly −6.02 dB of sample-power SNR. The factor of two that applies to real signals matters here.
[AWGN normalization](https://www.mathworks.com/help/comm/ref/comm.awgnchannel-system-object.html).

## Receiver timing that does not use payload answers

A frame is made of 1,024 known pseudorandom training symbols, at most 50,000 unknown payload bits, plus quiet guards at
both ends. The channel adds a random integer delay anywhere from zero to seven samples.
To choose among those eight phases, the receiver computes a normalized correlation using **only the interior preamble
symbols**. Enough of the training edges are left out that filter tails from the unknown payload cannot influence the
score. Payload BER is never used to pick a phase.

A score is only accepted if the best one reaches 0.45. Training that is noise-only or incomplete gets rejected, and when
acquisition fails the BER measurement stops rather than skipping the failed frame. Think of this as a bounded exercise in
acquisition with a heuristic threshold, not as a calibrated packet detector. See
[known-preamble correlation](https://www.mathworks.com/help/comm/ref/comm.preambledetector-system-object.html).

The model takes the coarse frame position, the symbol rate and the carrier polarity as known. Fractional delays, clock
drift, carrier frequency offsets, fading and coding are all outside its scope. Training uses up 1,024 symbols in every
frame, on top of the quiet guards and filter tails. The Eb that is reported belongs to one data symbol and leaves out the
energy overhead spread across the payload bits. Bits come from a seeded random source; there is no LFSR-based PRBS.

## BER measurements and their uncertainty

Theory for coherent BPSK gives `Pb = Q(sqrt(2 Eb/N0)) = 0.5 erfc(sqrt(Eb/N0))`.
[Analytical BPSK reference](https://www.mathworks.com/help/comm/ug/analytical-expressions-used-in-berawgn-function-and-bit-error-rate-analysis-app.html).

The run committed here sends 200,000 payload bits at each point, starts from base seed 2026, and seeds each point with
`base_seed + point_index`. Acquisition succeeded for all 28 frames of the full chain, and none of them picked the wrong
integer phase. Counts of timing mismatches serve as diagnostics for evaluation and are never fed back into the receiver.

| Eb/N0 (dB) | BER, measured | Errors, full chain | Theory value | Nominal 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| −2 dB | 0.131135 | 26,227 | 0.130644 | 0.129663–0.132621 |
| 0 dB | 0.078220 | 15,644 | 0.078650 | 0.077051–0.079405 |
| 2 dB | 0.038625 | 7,725 | 0.037506 | 0.037789–0.039478 |
| 4 dB | 0.012535 | 2,507 | 0.012501 | 0.012057–0.013032 |
| 6 dB | 0.002445 | 489 | 0.002388 | 0.002238–0.002671 |
| 8 dB | 0.000220 | 44 | 0.000191 | 0.000164–0.000295 |
| 10 dB | 0.000005 | 1 | 0.000003872 | 0.000000883–0.000028324 |

The two-sided Wilson method gives the intervals. When no errors are observed, the one-sided 95% upper bound
`1 - 0.05**(1/N)` is used instead: at 10 dB the symbol-rate run saw 0 errors in 200,000 bits, so the statement is
**BER < 1.49785e-5**, not a claim that the true BER is zero. On the logarithmic axis the plots mark that bound with a
downward triangle. [Binomial interval methods](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

Each interval applies to its own point; they are not simultaneous guarantees. For this seeded run at 2 dB, the intervals
of both models miss the ideal theory. Sampling in a finite Monte Carlo run matters, so rerun with a bigger budget and
different seeds to judge stability. Binomial intervals assume errors are independent. In the full chain that assumption
is only approximate, because pulses are truncated to finite length and all symbols in a frame share one timing estimate;
for that reason its intervals, and the bounds it gives for zero errors, are **nominal**.

![Measured symbol-rate BPSK BER against theory](images/ber_curve.png)

![Measured full-chain BPSK BER against theory](images/fullchain_ber.png)

![Eye diagram aligned using the acquired timing](images/eye_diagram.png)

![Sample constellation for real-baseband BPSK](images/constellation.png)

## Checks and how the source is laid out

Tests exercise mapping, the singular limits and energy of the RRC pulse, noise variance after the matched filter, every
integer phase, independence from the unknown payload, rejection during acquisition, complete counting of errors,
confidence bounds, deterministic frame budgets, and comparisons with theory. The oversampling checks vary the number of
samples per symbol while holding the filter span at ten symbols. Monte Carlo regressions run with fixed seeds and
tolerances of six standard deviations; a nominal 95% interval is never treated as a pass/fail guarantee.

- `dsp/channel.py`: normalization of real AWGN, written out explicitly.
- `dsp/filters.py`: the RRC pulse and full convolution.
- `dsp/receiver.py`: phase acquisition from the preamble, decisions, and strict error counts.
- `dsp/simulation.py`: framed transmitter, channel and receiver, plus the symbol-rate baseline.
- `dsp/statistics.py`: theory and intervals computed from counts.
- `dsp/experiments.py`: CSV export and scientific plots.
- `tests/`: deterministic regressions for the physical and statistical behaviour.

Author: [Dadabee](https://github.com/Dadabeee).
