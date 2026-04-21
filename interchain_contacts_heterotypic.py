#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import os
import shlex
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import distance_array


ALL_ATOM_TOKENS = {"all", "*"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compute INTER-chain contacts from a GROMACS (.xtc or .trr) trajectory, "
        )
    )

    p.add_argument("-s", "--structure", required=True, help="Topology file (.tpr, .gro, ...)")
    p.add_argument("-f", "--trajectory", required=True, help="Trajectory file (.xtc, .trr, ...)")
    p.add_argument(
        "--out-prefix",
        required=True,
        help="Prefix for all output files, e.g. interchain_contacts"
    )

    p.add_argument(
        "--group1",
        required=True,
        help=(
            "MDAnalysis atom selection string for group 1, excluding the atom-name filter. "
            'Example: "protein and resid 1:50"'
        ),
    )
    p.add_argument(
        "--group2",
        required=True,
        help=(
            "MDAnalysis atom selection string for group 2, excluding the atom-name filter. "
            'Example: "protein and resid 51:100"'
        ),
    )
    p.add_argument(
        "--group1-atom-names",
        nargs="+",
        required=True,
        help=(
            "Atom names to include in group 1. Use one or more names like "
            "--group1-atom-names BB CA SC1 SCq4, or use --group1-atom-names all "
            "to include every atom name within --group1."
        ),
    )
    p.add_argument(
        "--group2-atom-names",
        nargs="+",
        required=True,
        help=(
            "Atom names to include in group 2. Use one or more names like "
            "--group2-atom-names BB SC1 SC2, or use --group2-atom-names all "
            "to include every atom name within --group2."
        ),
    )
    p.add_argument(
        "--norm",
        choices=["group1", "group2", "none", "all"],
        default="all",
        help=(
            "Normalization mode for the global output. "
            "For identical group1/group2 selections, group1, group2, and all all divide by the "
            "number of chains in that shared selection. For different selections, group1 divides "
            "by the number of chains represented in group1, group2 divides by the number of chains "
            "represented in group2, none applies no division, and all divides by the total number "
            "of unique chains across both groups."
        ),
    )

    p.add_argument(
        "--chain-by",
        choices=["molnum", "fragment", "auto", "chainID", "segid"],
        default="molnum",
        help="How to identify chains. For GROMACS proteins, molnum is usually best."
    )

    p.add_argument(
        "--r0-nm",
        type=float,
        required=True,
        help="R_0 in nm"
    )
    p.add_argument(
        "--nn",
        type=int,
        default=6,
        help="n exponent (default: 6)"
    )
    p.add_argument(
        "--mm",
        type=int,
        default=12,
        help="m exponent (default: 12)"
    )

    p.add_argument(
        "--tmin-ps",
        type=float,
        default=None,
        help="Minimum time in ps to include"
    )
    p.add_argument(
        "--tmax-ps",
        type=float,
        default=None,
        help="Maximum time in ps to include"
    )
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Analyze every Nth selected frame"
    )

    p.add_argument(
        "--write-chainwise-csv",
        action="store_true",
        help="Also write chain-wise interchain contacts"
    )
    p.add_argument(
        "--plot-chainwise-hists",
        action="store_true",
        help="Also plot one histogram panel per chain"
    )

    p.add_argument(
        "--bins",
        type=int,
        default=50,
        help="Number of bins for histograms (default: 50)"
    )

    p.add_argument(
        "--backend",
        choices=["serial", "OpenMP", "distopia"],
        default="serial",
        help="MDAnalysis distance backend (default: serial)"
    )

    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress information"
    )

    return p.parse_args()



def build_name_selection(atom_names: List[str]) -> Optional[str]:
    if not atom_names:
        raise ValueError("At least one atom name must be provided.")
    cleaned = [name.strip() for name in atom_names if name.strip()]
    if not cleaned:
        raise ValueError("At least one non-empty atom name must be provided.")
    lowered = {name.lower() for name in cleaned}
    if lowered & ALL_ATOM_TOKENS:
        if len(cleaned) > 1:
            raise ValueError("Use either 'all' (or '*') alone, or provide explicit atom names.")
        return None
    return " or ".join(f"name {name}" for name in cleaned)



def build_atom_selection(group_selection: str, atom_names: List[str]) -> str:
    name_selection = build_name_selection(atom_names)
    if name_selection is None:
        return f"({group_selection})"
    return f"({group_selection}) and ({name_selection})"



def normalization_factor(
    norm_mode: str,
    same_selection: bool,
    n_chain_group1: int,
    n_chain_group2: int,
    n_chain_all: int,
) -> float:
    if norm_mode == "none":
        return 1.0

    if same_selection:
        shared = float(n_chain_group1)
        if shared <= 0:
            raise ValueError("Normalization by shared chains requested, but no group1 chains were found.")
        return shared

    if norm_mode == "group1":
        if n_chain_group1 <= 0:
            raise ValueError("--norm group1 requested, but group1 contains no chains.")
        return float(n_chain_group1)

    if norm_mode == "group2":
        if n_chain_group2 <= 0:
            raise ValueError("--norm group2 requested, but group2 contains no chains.")
        return float(n_chain_group2)

    if norm_mode == "all":
        if n_chain_all <= 0:
            raise ValueError("--norm all requested, but no chains were found.")
        return float(n_chain_all)

    raise ValueError(f"Unknown normalization mode: {norm_mode}")



def normalization_label(norm_mode: str, same_selection: bool) -> str:
    if norm_mode == "none":
        return "total_interchain_contacts"
    if same_selection:
        return "interchain_contacts_per_chain"
    if norm_mode == "group1":
        return "interchain_contacts_per_group1_chain"
    if norm_mode == "group2":
        return "interchain_contacts_per_group2_chain"
    if norm_mode == "all":
        return "interchain_contacts_per_chain_all_groups"
    raise ValueError(f"Unknown normalization mode: {norm_mode}")



def value_axis_label(norm_mode: str, same_selection: bool) -> str:
    if norm_mode == "none":
        return "Total interchain contacts"
    if same_selection:
        return "Interchain contacts per chain"
    if norm_mode == "group1":
        return "Interchain contacts per group1 chain"
    if norm_mode == "group2":
        return "Interchain contacts per group2 chain"
    if norm_mode == "all":
        return "Interchain contacts per chain (all groups)"
    raise ValueError(f"Unknown normalization mode: {norm_mode}")



def plumed_rational_switch(distances: np.ndarray, r0: float, nn: int = 6, mm: int = 12) -> np.ndarray:
    x = distances / r0
    numerator = 1.0 - np.power(x, nn)
    denominator = 1.0 - np.power(x, mm)

    out = np.empty_like(distances, dtype=np.float64)
    singular = np.isclose(denominator, 0.0, atol=1e-14, rtol=1e-12)
    nonsingular = ~singular

    out[nonsingular] = numerator[nonsingular] / denominator[nonsingular]
    out[singular] = float(nn) / float(mm)

    return out



def get_chain_labels(ag, mode: str) -> np.ndarray:
    if len(ag) == 0:
        raise ValueError("Selection returned zero atoms.")

    def nonempty_unique(arr) -> int:
        vals = [str(x).strip() for x in arr]
        vals = [x for x in vals if x not in ("", "None")]
        return len(set(vals))

    if mode == "auto":
        if hasattr(ag.atoms, "chainIDs"):
            arr = np.asarray(ag.atoms.chainIDs, dtype=object)
            if nonempty_unique(arr) > 1:
                return np.asarray([str(x) for x in arr], dtype=object)

        if hasattr(ag.atoms, "segids"):
            arr = np.asarray(ag.atoms.segids, dtype=object)
            if nonempty_unique(arr) > 1:
                return np.asarray([str(x) for x in arr], dtype=object)

        if hasattr(ag.atoms, "molnums"):
            arr = np.asarray(ag.atoms.molnums, dtype=object)
            if len(set(arr.tolist())) > 1:
                return np.asarray([str(x) for x in arr], dtype=object)

        mode = "fragment"

    if mode == "chainID":
        if not hasattr(ag.atoms, "chainIDs"):
            raise ValueError("Topology does not contain chainIDs.")
        return np.asarray([str(x) for x in ag.atoms.chainIDs], dtype=object)

    if mode == "segid":
        if not hasattr(ag.atoms, "segids"):
            raise ValueError("Topology does not contain segids.")
        return np.asarray([str(x) for x in ag.atoms.segids], dtype=object)

    if mode == "molnum":
        if not hasattr(ag.atoms, "molnums"):
            raise ValueError("Topology does not contain molnums.")
        return np.asarray([str(x) for x in ag.atoms.molnums], dtype=object)

    if mode == "fragment":
        labels = []
        frag_map: Dict[int, int] = {}
        next_id = 1
        for atom in ag.atoms:
            frag = atom.fragment
            key = int(frag.atoms.indices[0])
            if key not in frag_map:
                frag_map[key] = next_id
                next_id += 1
            labels.append(f"frag{frag_map[key]}")
        return np.asarray(labels, dtype=object)

    raise ValueError(f"Unknown chain definition mode: {mode}")



def build_chain_index_map(labels: np.ndarray) -> Tuple[List[str], List[np.ndarray]]:
    ordered = []
    seen = set()
    for lab in labels:
        if lab not in seen:
            seen.add(lab)
            ordered.append(lab)

    index_arrays = [np.where(labels == lab)[0] for lab in ordered]
    return ordered, index_arrays



def build_chain_index_dict(labels: np.ndarray) -> Dict[str, np.ndarray]:
    ordered, index_arrays = build_chain_index_map(labels)
    return {lab: idx for lab, idx in zip(ordered, index_arrays)}



def ordered_union(first: List[str], second: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for lab in first + second:
        if lab not in seen:
            seen.add(lab)
            out.append(lab)
    return out



def ensure_parent_dir(path_prefix: str) -> None:
    parent = os.path.dirname(os.path.abspath(path_prefix))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)



def plot_global_timeseries(times_ps: np.ndarray, values: np.ndarray, out_png: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(times_ps, values)
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)



def plot_global_hist(values: np.ndarray, bins: int, out_png: str, xlabel: str, title: str) -> None:
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(values, bins=bins)
    ax.axvline(mean_val, linestyle="--", color="orange", linewidth=2)

    textstr = f"Mean = {mean_val:.3f}\nStd = {std_val:.3f}"
    ax.text(
        0.98, 0.98,
        textstr,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7)
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)



def plot_chainwise_hists(chainwise_values: np.ndarray, chain_names: List[str], bins: int, out_png: str) -> None:
    n_chains = chainwise_values.shape[1]

    ncols = 4 if n_chains >= 4 else n_chains
    nrows = math.ceil(n_chains / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for i in range(n_chains):
        ax = axes[i]
        vals = chainwise_values[:, i]

        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))

        ax.hist(vals, bins=bins)
        ax.axvline(mean_val, linestyle="--", color="orange", linewidth=2)

        textstr = f"Mean = {mean_val:.3f}\nStd = {std_val:.3f}"
        ax.text(
            0.98, 0.98,
            textstr,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7)
        )

        ax.set_title(str(chain_names[i]))
        ax.set_xlabel("Total interchain contacts")
        ax.set_ylabel("Count")

    for j in range(n_chains, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)



def main() -> int:
    args = parse_args()

    if args.r0_nm <= 0:
        raise ValueError("R_0 must be > 0.0")
    if args.mm <= args.nn:
        print("Warning: MM is usually chosen greater than NN.", file=sys.stderr)
    if args.stride <= 0:
        raise ValueError("--stride must be >= 1")

    ensure_parent_dir(args.out_prefix)

    selection1 = build_atom_selection(args.group1, args.group1_atom_names)
    selection2 = build_atom_selection(args.group2, args.group2_atom_names)
    r0 = args.r0_nm * 10.0

    u = mda.Universe(args.structure, args.trajectory)
    sel1 = u.select_atoms(selection1)
    sel2 = u.select_atoms(selection2)

    if len(sel1) == 0:
        raise ValueError(f'No atoms matched group 1 selection: "{selection1}"')
    if len(sel2) == 0:
        raise ValueError(f'No atoms matched group 2 selection: "{selection2}"')

    chain_labels1 = get_chain_labels(sel1, args.chain_by)
    chain_labels2 = get_chain_labels(sel2, args.chain_by)

    chain_names1, _ = build_chain_index_map(chain_labels1)
    chain_names2, _ = build_chain_index_map(chain_labels2)
    chain_names = ordered_union(chain_names1, chain_names2)
    n_chains_all = len(chain_names)
    n_chains_group1 = len(chain_names1)
    n_chains_group2 = len(chain_names2)

    if n_chains_all < 2:
        raise ValueError("Need at least 2 chains to compute interchain contacts.")

    chain_indices1 = build_chain_index_dict(chain_labels1)
    chain_indices2 = build_chain_index_dict(chain_labels2)
    chain_name_to_output_index = {name: i for i, name in enumerate(chain_names)}
    same_selection = np.array_equal(sel1.indices, sel2.indices)

    norm_factor = normalization_factor(
        norm_mode=args.norm,
        same_selection=same_selection,
        n_chain_group1=n_chains_group1,
        n_chain_group2=n_chains_group2,
        n_chain_all=n_chains_all,
    )
    value_label = value_axis_label(args.norm, same_selection)
    value_column = normalization_label(args.norm, same_selection)

    if args.verbose:
        print(f"Group 1 selection: {selection1}", file=sys.stderr)
        print(f"Group 2 selection: {selection2}", file=sys.stderr)
        print(
            f"Group 1 atom names: {' '.join(shlex.quote(x) for x in args.group1_atom_names)}",
            file=sys.stderr,
        )
        print(
            f"Group 2 atom names: {' '.join(shlex.quote(x) for x in args.group2_atom_names)}",
            file=sys.stderr,
        )
        print(f"Selected atoms in group 1: {len(sel1)}", file=sys.stderr)
        print(f"Selected atoms in group 2: {len(sel2)}", file=sys.stderr)
        print(f"Detected chains across both groups: {n_chains_all}", file=sys.stderr)
        print(f"Chains in group 1: {n_chains_group1}", file=sys.stderr)
        print(f"Chains in group 2: {n_chains_group2}", file=sys.stderr)
        print(f"Chain labels: {', '.join(chain_names)}", file=sys.stderr)
        print(f"Normalization mode: {args.norm}", file=sys.stderr)
        print(f"Normalization factor: {norm_factor:.6f}", file=sys.stderr)
        if same_selection:
            print("Group 1 and group 2 resolve to the same atom set.", file=sys.stderr)

    global_dat = args.out_prefix + "_global.dat"
    global_ts_png = args.out_prefix + "_global_timeseries.png"
    global_hist_png = args.out_prefix + "_global_hist.png"
    chainwise_csv = args.out_prefix + "_chainwise.csv"
    chainwise_hist_png = args.out_prefix + "_chainwise_hists.png"

    times_ps = []
    global_values = []
    chainwise_rows = []

    selected_counter = 0

    with open(global_dat, "w") as fout:
        fout.write(f"# time_ps {value_column}\n")

        for ts in u.trajectory:
            time_ps = float(ts.time)

            if args.tmin_ps is not None and time_ps < args.tmin_ps:
                continue
            if args.tmax_ps is not None and time_ps > args.tmax_ps:
                break

            if selected_counter % args.stride != 0:
                selected_counter += 1
                continue
            selected_counter += 1

            total_unique_pair_contacts = 0.0
            per_chain_sum = np.zeros(n_chains_all, dtype=np.float64)

            for chain_i in chain_names:
                idx1 = chain_indices1.get(chain_i)
                if idx1 is None or len(idx1) == 0:
                    continue
                pos_i = sel1.positions[idx1]
                out_i = chain_name_to_output_index[chain_i]

                for chain_j in chain_names:
                    if chain_i == chain_j:
                        continue

                    if same_selection and chain_j <= chain_i:
                        continue

                    idx2 = chain_indices2.get(chain_j)
                    if idx2 is None or len(idx2) == 0:
                        continue

                    pos_j = sel2.positions[idx2]
                    out_j = chain_name_to_output_index[chain_j]

                    dmat = distance_array(
                        pos_i,
                        pos_j,
                        box=ts.dimensions,
                        backend=args.backend,
                    )

                    cij = plumed_rational_switch(
                        dmat,
                        r0=r0,
                        nn=args.nn,
                        mm=args.mm,
                    ).sum()

                    total_unique_pair_contacts += cij

                    if args.write_chainwise_csv or args.plot_chainwise_hists:
                        per_chain_sum[out_i] += cij
                        per_chain_sum[out_j] += cij

            global_value = total_unique_pair_contacts / norm_factor

            fout.write(f"{time_ps:.6f} {global_value:.10f}\n")

            times_ps.append(time_ps)
            global_values.append(global_value)

            if args.write_chainwise_csv or args.plot_chainwise_hists:
                chainwise_rows.append(per_chain_sum.copy())

            if args.verbose and len(times_ps) % 10 == 0:
                print(
                    f"Processed frame {ts.frame:8d}  time = {time_ps:.3f} ps  value = {global_value:.6f}",
                    file=sys.stderr,
                )

    times_ps = np.asarray(times_ps, dtype=np.float64)
    global_values = np.asarray(global_values, dtype=np.float64)

    if len(times_ps) == 0:
        raise ValueError("No frames were analyzed. Check --tmin-ps, --tmax-ps, and --stride.")

    plot_global_timeseries(times_ps, global_values, global_ts_png, ylabel=value_label)
    plot_global_hist(
        global_values,
        args.bins,
        global_hist_png,
        xlabel=value_label,
        title=f"Distribution of {value_label.lower()}"
    )

    if args.write_chainwise_csv or args.plot_chainwise_hists:
        chainwise_values = np.asarray(chainwise_rows, dtype=np.float64)

        if args.write_chainwise_csv:
            with open(chainwise_csv, "w", newline="") as fc:
                writer = csv.writer(fc)
                writer.writerow(["time_ps"] + chain_names)
                for i in range(len(times_ps)):
                    writer.writerow(
                        [f"{times_ps[i]:.6f}"] + [f"{x:.10f}" for x in chainwise_values[i]]
                    )

        if args.plot_chainwise_hists:
            plot_chainwise_hists(chainwise_values, chain_names, args.bins, chainwise_hist_png)

    if args.verbose:
        print(f"Wrote: {global_dat}", file=sys.stderr)
        print(f"Wrote: {global_ts_png}", file=sys.stderr)
        print(f"Wrote: {global_hist_png}", file=sys.stderr)
        if args.write_chainwise_csv:
            print(f"Wrote: {chainwise_csv}", file=sys.stderr)
        if args.plot_chainwise_hists:
            print(f"Wrote: {chainwise_hist_png}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
