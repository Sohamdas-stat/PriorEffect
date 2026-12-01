# EPSS figures and C++ programs

This folder contains the current sources, required headers/font licenses,
simulation CSVs, and PDFs for Figures 1–5.

- [Code and output guide](Documentation/Code_details.md)
- [Figure specifications](Documentation/Figure_specifications.txt)
- [Terminal commands](Documentation/Terminal_commands.txt)

The four source folders are `Gaussian`, `KL-based`, `Poisson`, and `Moment-based`.
Current results remain in their respective `output_dir` folders.

For local commands after moving this folder, set its absolute path first:

```bash
export SIMULATIONS_DIR="/absolute/path/to/simulations"
```

Then copy the relevant block from the terminal-command document. Compile and run
from the source directory specified by that block. Figure 1–3 plotting blocks
read the included CSVs; simulation blocks overwrite the corresponding results.
Figures 4–5 use programs that combine simulation and plotting.

Local executables, previews, execution logs, notebook checkpoints, macOS metadata,
and old/duplicate results are excluded from this upload folder. No simulations
were rerun during cleanup.
