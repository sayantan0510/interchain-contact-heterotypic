# Interchain Contacts Analysis (Heterotypic and Homotypic interactions)

## Overview

This tool computes **interchain contacts** from GROMACS molecular dynamics
trajectories using **MDAnalysis**. It supports both:

-   **Homotypic systems** (same molecule interacting with itself)
-   **Heterotypic systems** (two different molecular groups)

The script uses a **switching function** to
compute smooth, distance-dependent contact values rather than binary
contacts.

------------------------------------------------------------------------

## Key Features

-   Fully customizable **atom selections** using MDAnalysis selection
    language
-   Supports **heterotypic and homotypic contact calculations**
-   Flexible **normalization schemes**
-   Chain-wise and global analysis
-   Compatible with **GROMACS outputs** (`.xtc`, `.trr`, `.tpr`,
    `.gro`)

------------------------------------------------------------------------

## Conceptual Background

### What is an interchain contact?

An interchain contact measures interaction between atoms belonging to
**different molecular chains**.

Instead of a hard cutoff, we use a smooth switching function:

$s(r) = \frac{1 - (r/r0)^6} {1 - (r/r0)^{12}}$

This allows: - Continuous contact values - Better physical
interpretation - Compatibility with coarse-grained models

------------------------------------------------------------------------

## Normalization Modes

The script allows flexible normalization via:

--norm {none, group1, group2, all}

### Modes:

  Mode     Description
  -------- ------------------------------------------
  none     Absolute contacts (no normalization)
  group1   Normalize by number of chains in group 1
  group2   Normalize by number of chains in group 2
  all      Normalize by total number of chains

------------------------------------------------------------------------

## Atom Selection Guide

Selections use MDAnalysis syntax. **Always quote them**.

### Examples

Basic: resid M:N, protein, index M:N, resname ALA SER, etc.

------------------------------------------------------------------------

## Atom Name Control

--group1-atom-names BB SC1 SC2\
--group1-atom-names all\
- if `group1` and `group2` are the same, this code will calculate **homotypic interchain contacts**
-  if `group1` and `group2` are different, this code will calculate **heterotypic interchain contacts**

------------------------------------------------------------------------

## Usage

python interchain_contact_heterotypic.py\
-s topol.tpr\
-f traj.xtc\
--out-prefix output\
--group1 "protein"\
--group2 "protein"\
--group1-atom-names all\
--group2-atom-names all\
--norm none\
--r0-nm 0.6

------------------------------------------------------------------------

## Output Files

-   \*\_global.dat
-   \*\_global_timeseries.png
-   \*\_global_hist.png
-   \*\_chainwise.csv
-   \*\_chainwise_hists.png

------------------------------------------------------------------------

## Dependencies

pip install MDAnalysis numpy matplotlib
