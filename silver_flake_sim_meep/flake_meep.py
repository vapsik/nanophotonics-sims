#!/usr/bin/env python3

import csv
import os
import time
from pathlib import Path

import h5py
import meep as mp
import numpy as np
from meep.materials import Ag


def create_flake_geometry(scale=1.0):
    vertices = [
        mp.Vector3(-54.930663, 63.91123, 0),
        mp.Vector3(-65.013239, 23.305253, 0),
        mp.Vector3(-27.141169, -13.96637, 0),
        mp.Vector3(13.68953, -1.679196, 0),
        mp.Vector3(27.586589, 50.946794, 0),
        mp.Vector3(-1.7934663, 79.687606, 0),
    ]

    x_avg = sum(v.x for v in vertices) / len(vertices)
    y_avg = sum(v.y for v in vertices) / len(vertices)
    vertices = [mp.Vector3(v.x - x_avg, v.y - y_avg, v.z) for v in vertices]

    return mp.Prism(
        [v * 0.1 / scale for v in vertices],
        height=0.1,
        axis=mp.Vector3(0, 0, 1),
        material=Ag,
    )


def run_simulation(
    scale,
    *,
    perwl=22,
    wtime=0,
    courant=0.5,
    src_df=0.2,
    cutoff=5.0,
    padding=0.3,
    smoothing=True,
    until=None,
    energy=True,
    save=True,
    log=None,
):
    wavelength = 0.55  # µm
    fcen = 1 / wavelength
    df = src_df * fcen
    resolution = int(perwl / 0.55)

    flake = create_flake_geometry(scale)
    vertices = flake.vertices

    pml_thickness = 0.75
    total_padding = pml_thickness + padding
    prefix = f"substrate-scale={scale}-perwl={perwl}-padding={padding}-pml={pml_thickness}-wtime={wtime}-courant={courant}-df={src_df}-smoothing={smoothing}"

    x_min = min(v.x for v in vertices) - total_padding
    x_max = max(v.x for v in vertices) + total_padding
    y_min = min(v.y for v in vertices) - total_padding
    y_max = max(v.y for v in vertices) + total_padding

    cell_size = mp.Vector3(x_max - x_min, y_max - y_min, 1 + 2 * pml_thickness)

    sources = [
        mp.Source(
            # Pulse length ~ 2*cutoff/fwidth: larger src_df or smaller cutoff
            # means a shorter source and fewer time steps.
            mp.GaussianSource(fcen, fwidth=df, cutoff=cutoff, is_integrated=True),
            component=mp.Ex,
            center=mp.Vector3(0, 0, 0.5),
            size=mp.Vector3(cell_size.x, cell_size.y, 0),
        )
    ]

    substrate = mp.Block(
        center=mp.Vector3(0, 0, -cell_size.z / 4),
        size=mp.Vector3(cell_size.x, cell_size.y, cell_size.z / 2),
        material=mp.Medium(epsilon=4.09**2),
    )

    sim = mp.Simulation(
        cell_size=cell_size,
        boundary_layers=[
            mp.PML(thickness=pml_thickness),
        ],
        geometry=[flake, substrate],
        sources=sources,
        resolution=resolution,
        Courant=courant,  # dt = Courant / resolution -> higher Courant = fewer steps
        eps_averaging=smoothing,
        filename_prefix=f"tmp-{prefix}",
    )

    # --- set-up (geometry + subpixel smoothing), timed separately -----------
    mp.all_wait()
    t0 = time.perf_counter()
    sim.init_sim()
    mp.all_wait()
    t_init = time.perf_counter() - t0

    def add_dft(sim, z, dz=0.0):
        dft = sim.add_dft_fields(
            [mp.Ex, mp.Ey, mp.Ez],
            fcen,
            df,
            1,
            center=mp.Vector3(0, 0, z),
            size=mp.Vector3(
                cell_size.x - 2 * pml_thickness, cell_size.y - 2 * pml_thickness, dz
            ),
        )
        x, y, z, _ = sim.get_array_metadata(dft_cell=dft)
        return ((x, y, z), dft)

    dft = {
        (0.11, 0): add_dft(sim, 0.11),
        (-0.1, 0): add_dft(sim, -0.1),
        (0.05, 0.1): add_dft(sim, 0.05, dz=0.1),
    }
    energy_volume = mp.Volume(
        center=mp.Vector3(0, 0, 0.05),
        size=mp.Vector3(
            cell_size.x - 2 * pml_thickness, cell_size.y - 2 * pml_thickness, 0.1
        ),
    )
    energy_volume_xyz = sim.get_array_metadata(energy_volume)

    step_funcs = []
    if energy:
        step_funcs.append(
            mp.at_every(0.55, mp.in_volume(energy_volume, mp.output_tot_pwr))
        )

    # --- time stepping, timed ----------------------------------------------
    step0 = sim.timestep()
    mp.all_wait()
    t0 = time.perf_counter()
    if until is not None:
        # Fixed amount of simulated time -> identical number of steps per run.
        sim.run(*step_funcs, until=until)
    else:
        sim.run(*step_funcs, until_after_sources=wtime)
    mp.all_wait()
    t_run = time.perf_counter() - t0
    nsteps = sim.timestep() - step0

    nvox = (
        int(round(cell_size.x * resolution))
        * int(round(cell_size.y * resolution))
        * int(round(cell_size.z * resolution))
    )
    throughput = nvox * nsteps / t_run / 1e6  # Mvoxel-updates per second

    try:
        sim.print_times()  # Meep's own breakdown: time-stepping vs. MPI comm etc.
    except AttributeError:
        pass

    if mp.my_rank() == 0:
        nproc = mp.count_processors()
        print(
            f"BENCH nproc={nproc} voxels={nvox} steps={nsteps} "
            f"t_init={t_init:.2f}s t_run={t_run:.2f}s "
            f"s/step={t_run / nsteps:.4f} throughput={throughput:.2f} Mvox-updates/s"
        )
        if log:
            new = not Path(log).exists()
            with open(log, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(
                        ["jobid", "nproc", "voxels", "steps", "t_init_s",
                         "t_run_s", "s_per_step", "Mvox_updates_per_s"]
                    )
                w.writerow(
                    [os.environ.get("SLURM_JOB_ID", ""), nproc, nvox, nsteps,
                     f"{t_init:.3f}", f"{t_run:.3f}", f"{t_run / nsteps:.5f}",
                     f"{throughput:.3f}"]
                )

    if not save:
        return

    fields = {}
    for z, (xyz, dft_z) in dft.items():
        Ex = sim.get_dft_array(dft_z, mp.Ex, 0)
        Ey = sim.get_dft_array(dft_z, mp.Ey, 0)
        Ez = sim.get_dft_array(dft_z, mp.Ez, 0)
        fields[z] = (xyz, Ex, Ey, Ez)

    if mp.my_rank() == 0:
        with h5py.File(
            f"{prefix}.h5",
            "w",
        ) as f:
            f.attrs["scale"] = scale
            f.attrs["perwl"] = perwl
            f.attrs["resolution"] = resolution
            f.attrs["padding"] = padding
            f.attrs["pml"] = pml_thickness
            f.attrs["wtime"] = wtime
            f.attrs["courant"] = courant
            f.attrs["src_df"] = src_df
            f.attrs["cutoff"] = cutoff
            f.attrs["smoothing"] = smoothing
            if until is not None:
                f.attrs["until"] = until

            for (z, dz), (xyz, Ex, Ey, Ez) in fields.items():
                g = f.create_group(f"z={z}" if dz == 0 else f"z={z}-dz={dz}")
                print(f"Creating group {g}")
                g.attrs["z"] = z
                g.attrs["dz"] = dz

                E = np.abs(np.sqrt(Ex**2 + Ey**2 + Ez**2))

                g.create_dataset("E", data=E)
                g.create_dataset("Ex", data=Ex)
                g.create_dataset("Ey", data=Ey)
                g.create_dataset("Ez", data=Ez)
                g.create_dataset("x", data=xyz[0])
                g.create_dataset("y", data=xyz[1])
                g.create_dataset("z", data=xyz[2])

            animated = sorted(Path().glob(f"tmp-{prefix}-energy-*.h5"))
            if animated:
                g = f.create_group("energy")
                g.create_dataset("x", data=energy_volume_xyz[0])
                g.create_dataset("y", data=energy_volume_xyz[1])
                g.create_dataset("z", data=energy_volume_xyz[2])
                with h5py.File(animated[0], "r") as f1:
                    ds = g.create_dataset(
                        "data",
                        shape=(len(animated),) + f1["energy"].shape,
                        dtype=f1["energy"].dtype,
                    )
                    ds[0] = f1["energy"]
                    animated[0].unlink()
                for i, path in enumerate(animated[1:], start=1):
                    with h5py.File(path, "r") as f1:
                        ds[i] = f1["energy"]
                        path.unlink()
                g.attrs["dt"] = 0.55


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--scale", type=int, default=5)
    parser.add_argument("-r", "--resolution", type=int, default=44)
    parser.add_argument("-w", "--wtime", type=int, default=0)
    parser.add_argument("-d", "--src_df", type=float, default=0.2)
    parser.add_argument("-p", "--padding", type=float, default=0.3)
    parser.add_argument("-n", "--no-smoothing", action="store_false", dest="smoothing")
    parser.add_argument("-c", "--courant", type=float, default=0.5,
                        help="Courant factor (was hard-coded 0.1). 3D limit is 1/sqrt(3)=0.577")
    parser.add_argument("--cutoff", type=float, default=5.0,
                        help="GaussianSource cutoff (pulse length ~ 2*cutoff/fwidth)")
    parser.add_argument("-u", "--until", type=float, default=None,
                        help="Run a fixed simulated time instead of until_after_sources")
    parser.add_argument("--no-energy", action="store_false", dest="energy",
                        help="Skip the per-0.55 energy HDF5 dumps (I/O) - use for benchmarks")
    parser.add_argument("--no-save", action="store_false", dest="save",
                        help="Skip DFT extraction and the final HDF5 file")
    parser.add_argument("--log", default=None, help="Append benchmark row to this CSV")

    args = parser.parse_args()

    run_simulation(
        args.scale,
        perwl=args.resolution,
        wtime=args.wtime,
        courant=args.courant,
        src_df=args.src_df,
        cutoff=args.cutoff,
        padding=args.padding,
        smoothing=args.smoothing,
        until=args.until,
        energy=args.energy,
        save=args.save,
        log=args.log,
    )