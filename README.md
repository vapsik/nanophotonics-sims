# Nanophotonic simulations showcase

## 1. Light scattering on a silver flake (FDTD, Meep)

Folder: `silver_flake+meep/`

Meep is distributed through conda-forge for Linux and macOS. On Windows, use WSL.

```bash
cd silver_flake+meep
conda env create -f environment.yml
conda activate meep
```

## 2. Nanophotonic devices as LTI systems

Folder: `demultiplexer+Mach-Zehnder/`

A ring resonator, a Mach–Zehnder interferometer and an inverse-designed wavelength demultiplexer analysed as linear filters: impulse responses, transfer functions, FDTD vs FDFD.

The inverse design uses [Ceviche](https://github.com/fancompute/ceviche), which isn't on conda-forge, so this project uses a pip virtual environment:

```bash
cd demultiplexer+Mach-Zehnder
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```

## 3. Accelerating photonic simulations (in progress)

Bachelor's thesis projects: accelerating frequency-domain photonic simulations with domain decomposition and neural surrogates.
