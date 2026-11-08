#!/usr/bin/env python3
"""Reproduce the supplied prior-density panels on the variance theta=sigma**2.

Run: python3 prior_densities_full.py
Requires numpy, scipy, matplotlib. Saves PNG/PDF; never opens a viewer.
The displayed b=1.01 and A=2.27 are deliberately retained from the reference
image, rather than replaced by the midpoints of the heatmap grids.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(output_dir):
    theta = np.geomspace(1e-4, 1e3, 5000)
    a = 3.0
    styles = (':', '--', '-')
    with plt.rc_context({'font.size': 12, 'axes.titlesize': 15,
                         'axes.labelsize': 13, 'legend.fontsize': 11}):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)
        for ax in axes:
            for b, style in zip((0.01, 1.01, 100.0), styles):
                # IG shape/scale convention: b^a/Gamma(a)*theta^(-a-1)*exp(-b/theta).
                density = np.exp(a*np.log(b)-gammaln(a)-(a+1)*np.log(theta)-b/theta)
                ax.plot(theta, density, style, color='#e41a1c', linewidth=2.5,
                        label=rf'Target: IG(3, $b={b:g}$)')
            for A, style in zip((0.1, 2.27, 50.0), styles):
                # Transform sigma~Half-Cauchy(A) to theta=sigma^2, including Jacobian.
                density = A/(np.pi*np.sqrt(theta)*(A*A+theta))
                ax.plot(theta, density, style, color='#1f77b4', linewidth=2.5,
                        label=rf'Base: Half-C(0, $A={A:g}$)')
            ax.axvline(1, color='black', linestyle='-.', linewidth=1.7,
                       label=r'True $\theta=1$')
            ax.set_xscale('log')
            ax.set_xlim(1e-4, 1e3)
            ax.set_xlabel(r'$\theta=\sigma^2$')
            ax.set_ylabel(r'Prior density $p(\theta)$')
            ax.grid(True, which='both', color='#b0b0b0', alpha=.3)
            ax.legend(loc='upper right', frameon=True)
        axes[0].set_title('Prior densities: original scale')
        axes[0].set_ylim(0, 300)
        axes[1].set_title('Prior densities: logarithm scale')
        axes[1].set_yscale('log')
        axes[1].set_ylim(1e-5, 1e5)
        output_dir.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            path = output_dir / f'prior_densities_full.{ext}'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            print(f'Saved {path}')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent/'results')
    draw(parser.parse_args().output_dir)
