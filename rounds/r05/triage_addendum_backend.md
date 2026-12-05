# Round r05 (run v2): triage addendum, backend selection (gap r04-g2's cause)

Training workloads only; written 2026-12-02 after S4 (the round's candidate c1 does not depend on it). Experiments X3A,
X3B (node step 260c) and X3C (260d), `rounds/r05/inspect/experiments/x3{a,b,c}/`; autotuner logs in
`x3a/logs_autotune/` and `x3c/logs_autotune/` (`xla_dump_autotune_logs_to`, xla.proto field 576). Timed runs: cold ncu
medians at the A100-PCIE's base clock (765 MHz, `ncu --clock-control base`).

## Question

r04-g2 (rounds/r04/diagnosis.md section 2) left open why XLA's autotuner chooses Triton GEMMs that run 1.2-1.5x slower than
cuBLAS in the timed runs; r04 found the profiled Triton kernel 1.6-1.8x faster than the emitted one and rejected a clock
explanation because cuBLAS's profile matched its timed run. Round r05 shows the same choice on four more shapes
(diagnosis section 6).

## Evidence

1. **The emitted kernel is the profiled configuration.** X3A, v2f_trmm_f32/2048x2048: the isolated candidate after config
   assignment (`dump/*autotuner_1.gemm_fusion_dot.1.after.txt`) is a `__triton_gemm` fusion with block 64x128x16, 3 stages,
   2 warps; the emitted program has the same fusion as a `__triton_nested_gemm_fusion` with output tiles 64x128, the dot's
   contracting tile 16, 3 stages, 2 warps. At e605e44 the autotuner's `TritonBackend::RunHloPasses` runs the same nesting
   (`ConvertTritonGemmConfig`, `xla/backends/gpu/autotuner/triton.cc:358`) and the legacy-emitter options are reserved: one
   emitter, one configuration.
2. **Profiles are taken at uncontrolled clocks.** The same kernels' profiles differ between compiles by the base/boost ratio
   (1410 / 765 = 1.84):

| Shape | X3A (3 timed runs) best profiles | X3C (200 timed runs) best profiles | timed at base clock |
|---|---|---|---|
| trmm_f32 2048^2 | Triton 1416.9 us, cuBLASLt 1784.1 us | cuBLASLt 976.0-1050.9 us | Triton 2622.7 us, cuBLAS 1798 us |
| syrk_f32 2048x4096 | Triton 2275.0, cuBLASLt 3379.5 | cuBLASLt 1855.0, Triton 1944.2 | Triton 3579.6, cuBLAS 3394.8 |
| dense fp16 2048x2048x8192 | cuBLASLt 486.1, Triton 502.1 | Triton 359.0, cuBLASLt 485.6 | Triton 545.0, cuBLAS 476.9 |

   Triton's 1416.9 us for the f32 TRMM (17.18 Gflop) is 12.1 TFLOPS, above the f32 peak at the base clock (10.6 TFLOPS);
   cuBLASLt's 976.0 us in X3C is 17.6 TFLOPS. MEASUREMENT.md section 11 measured on these nodes that the clock holds 765 MHz
   under sustained load and runs up to 1.1-1.4 GHz for about 1.8 s after the GPU wakes. A profile taken in such a burst is up
   to 1.8x shorter than the same kernel's sustained time.
3. **The choice follows which candidates were measured in a burst.** X3A chose Triton for the f32 TRMM (profiled boosted;
   cuBLASLt not); X3C, with 200 timed runs per candidate, profiled cuBLASLt boosted and chose it (timed 1.428x faster than
   v1's Triton program), but for the fp16 GEMM profiled Triton boosted and chose it (timed 0.877x, slower than v1's cuBLAS
   program). Two of the four shapes changed backend between compiles of the same module (the pairing's v4 compiles chose
   Triton for the mixed-input and fp16 GEMMs, X3A's and X3B's v1 compiles cuBLAS).
4. **Where Triton is right, it stays chosen** (the fp16 fused pair, the skinny mixed-input GEMM: X3B 0.877x and 0.439x
   with cuBLAS forced; X3C keeps Triton): the bias decides only where the candidates are within the clock ratio.

## Diagnosis (gap r05-g5)

- **Class:** measurement / backend-selection. **Phase:** P4, the autotuner's profiler (`xla/backends/autotuner/`, the
  profiles of `PickBestConfig`). **Readable:** no expert involved; the evidence is XLA's own profiles and timed runs.
- **Cause:** the autotuner compares candidates profiled at different GPU clocks. On these nodes the clock moves between 765
  MHz (sustained) and up to 1.4 GHz (bursts after idle), so a candidate profiled in a burst looks up to 1.8x faster; the
  timed runs and sustained use run at 765 MHz. This explains r04-g2 (r04's objection fails: X3C's cuBLASLt profiles were
  boosted too) and the four r05 shapes, and why the choice changes between compiles.
- **Explanations considered.** (a) A different kernel profiled than emitted: rejected (evidence 1). (b) The candidate
  computes less: rejected (every chosen program passes the oracle; the timed kernels are the profiled configurations).
  (c) Clock state during profiling: chosen (evidence 2-3).
- **Not a tuning opportunity:** more timed runs (`xla_gpu_autotune_num_timed_runs`, field 571) moves the bias, not removes
  it (X3C: right for f32, wrong for fp16); `xla_gpu_enable_triton_gemm=false` loses up to 2.3x where Triton is right.
- **Rule (to be designed; changes autotuning):** profile all candidates of an instruction at one clock state: for example a
  warm-up that holds the GPU busy past the boost window before profiling and candidates measured in interleaved rounds
  (each candidate's median over rounds), or every profile normalized by a reference kernel measured in the same round. A
  profiler change (rung 2-4, `changes_autotuning` true: the gate would run with `--fresh-autotune`). Reach: every GEMM whose
  Triton and cuBLAS candidates are within 1.8x (f32, f16, bf16 and mixed-input GEMMs across the cumulative suite), in either
  direction.
- **Counterexample:** on a GPU that sustains its boost clock, profiles and runs agree and the choice must not change; and the
  shapes where Triton is right (the fp16 pair, the skinny GEMM) must keep Triton.
- **Status:** no candidate this round. It changes how XLA measures, and the A100s' clock behavior on these nodes is part of
  the question (the experiment's own timing protocol pins the base clock for the same reason): reported to the user with the
  evidence.
