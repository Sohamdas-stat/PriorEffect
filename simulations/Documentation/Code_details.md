# Code and output guide

Paths are relative to `simulations`. Use a C++17 compiler with thread support.
Compile and run inside the corresponding source directory, or pass explicit
input/output paths. Full settings and commands are in `Terminal_commands.txt`;
figure appearance is recorded in `Figure_specifications.txt`.

| Figure | Directory | Simulation source | Plot source | Saved PDF |
| --- | --- | --- | --- | --- |
| 1 | Gaussian | Gaussian_comparison.cpp | Gaussian_comparison_plot.cpp | Gaussian_comparison.pdf |
| 2 | KL-based | Clarke_gaussian_known.cpp | Clarke_gaussian_plot.cpp | Clarke_gaussian_plot.pdf |
| 3 | Poisson | Poisson_CLMRLIN.cpp | Poisson_CLMRLIN_plot.cpp | Poisson_CLMRLIN_plot.pdf |
| 4 | Moment-based | RHWF_versions.cpp | Same executable | RHWF_versions.pdf |
| 5 | Moment-based | Reimherr_comparison.cpp | Same executable | Reimherr_comparison.pdf |

All saved outputs are in each directory's `output_dir`.
Figures 1–3 retain their CSV inputs and can be replotted without running simulations.
For Figures 4–5, the saved PDFs are included; their programs combine simulation
and plotting. The current folder does not contain their replicate data.

## Required supporting files

- Gaussian: keep `Gaussian_comparison_common.hpp`, `Gaussian_plot_font.h`,
  `Gaussian_plot_bold_font.h`, and `DejaVu-font-LICENSE.txt` alongside the sources.
- Moment-based: keep `Reimherr_plot_font.h` and `DejaVu-font-LICENSE.txt` alongside
  both sources.
- Clarke and Poisson source files have no custom header dependencies. Their
  plotters contain embedded fonts and license notices.

## Current Clarke convention

The self-contained simulation runs all three known-variance truncation variants.
Defaults include a 31 × 31 grid, N=20, 10 observed datasets, search sizes 2–8,
seed 20260920, and alpha 0.05. It preserves all-infinite losses as missing ESS
with an explicit status in the raw CSV. The restored legacy plot counts those
results as 8 before averaging and labels the blue scale endpoint `8+`.

## Platform notes

The local commands target macOS with `/usr/bin/clang++`. The Great Lakes examples
contain the original user's paths, Slurm account and resource requests; adapt
these before use elsewhere. GCC 8 needs `-lstdc++fs` at the end of its link
command; do not add this GCC-specific flag to the macOS Clang commands.
