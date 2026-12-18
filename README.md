# Gene therapy improves behavioral and neural phenotypes in a SHANK3 marmoset model for autism

Data and code to reproduce the figures from this paper.

## Usage

```bash
pip install -r code/requirements.txt
python code/render_all.py                  # render every panel
python code/render_all.py fig1 fig6        # or a subset
python code/render_all.py --list           # list panels without rendering
```

Each script writes a vector `.pdf` and `.eps` into `figures/` or
`supplemental_figures/`, and prints the statistics it computed. Scripts can
also be run individually:

```bash
cd code/fig1 && python fig1_d_locomotion.py
```

## Layout

```
code/
  fig1/ … fig6/        main figure panels
  edfig1/ … edfig14/   extended data panels
  gtstyle/             shared style and statistics library
  render_all.py        batch renderer
  requirements.txt     package versions
data/           per-panel input data
figures/               rendered main figure panels
supplemental_figures/  rendered extended data panels
```

Files with a leading underscore are helpers: `_f6common.py`, `_traj_common.py`,
`_common.py`, `_s4cd_common.py`, `_classifier_check.py`, and the
`edfig10/_build_subsets.py` endpoint-subset builder. The panels that need these
invoke them automatically.

## Data

Every panel names the folder it reads from explicitly, as a `DATA`
constant near the top of the script:

```python
DATA = os.path.join(HERE, "..", "..", "data", "fig1", "fig1_b_radar")
```

Nothing is resolved by basename and nothing is searched for at run time: the
path in the script is the path that is opened.

Figures whose data all belongs to a single panel keep their files
directly in the figure's folder, and those scripts name one level less:

```python
DATA = os.path.join(HERE, "..", "..", "data", "edfig1")
```

A panel that reads a file owned by another
panel points at that panel's folder, so a few scripts carry a second named
constant (`DATA_HLABEL`, `DATA_STATE`, ...) alongside `DATA`; the file each
constant serves is named at the call site.

## Study design

We collected data from all animals available while each assay was running.
Each assay therefore has its own subset of animals. Some animals contributed
home-cage observations but were too young for adult pair testing or fMRI
before the study ended. Others were too old for the behavioral assays and
contributed only sleep or fMRI data.

For the main combined score and model, we used one observation per animal
within each treatment group. An observation had to include measurements from
at least two of four domains (behavioral, social, cognitive and fMRI). This
limited the influence of animals with only a few measurements. The individual
domain models use the available data for that domain.

Four SHANK3 animals (102, 107, 110 and 113) contributed observations both
before treatment (SH) and after treatment (GT). With only four animals we
lacked power for a paired before-and-after test and did not perform one.
Two additional SHANK3 animals received miniSHANK3 after their main study
data had been collected, for biodistribution analysis. They contributed to
the SH group in the main study and the GT group for biodistribution. Of the
four euthanized animals in the GT group, two contributed biodistribution data
and two contributed single-nucleus RNA sequencing data.

## Statistics

Group comparisons are made using `gtstyle.stats`:

- `gt_compare3` - one-way ANOVA with Tukey-Kramer post-hoc. With
  `correction="levene"`, homogeneity of variance is tested first (Levene,
  median-centered); Welch's ANOVA with Games-Howell is used where equal variance
  is rejected at p < 0.05.
- `gt_compare3_np` - Kruskal-Wallis with Mann-Whitney post-hoc, for endpoints
  not assumed normal.
- `gt_hedges` - Hedges' g with the small-sample correction.

Figure 6 and Extended Data Fig. 9 use permutation p-values with
Benjamini–Hochberg correction across 16 endpoints per contrast. Their
animal-level inputs retain both members of WT pairs. The cage is the unit
of measurement for velocity similarity and call probability. Both WT
cagemates can therefore have the same value in their individual records.
The tests do not adjust for this within-cage dependence or for repeat
observations across treatment groups.

In Fig. 3f,l and ED Fig. 6f, each eligible WT pair contributes once under
the lower animal ID. A mixed pair contributes through its SH or GT member.
Sample sizes vary by endpoint.

Figure 6 and Extended Data Fig. 10 use five-fold cross-validation. Both
members of each WT pair are assigned to the same fold. Feature
means and standard deviations are estimated in the training fold and applied
to its held-out observations. In Fig. 6, the ridge logistic classifier trains
on WT and SH observations. The displayed WT and SH link scores use the full
fit. Each GT score averages predictions from five fits. GT observations are
excluded from supervised fitting, although an earlier SH observation from
the same animal can be in training. Cross-validation estimates discrimination
between WT and SH observations.

## Related repositories

The homecage behavior behind Figures 2 and 3 and Extended Data Figs. 4, 5, 6
and 10 is produced by three separate repositories. This repository
does not depend on them. The `hlabel_*.csv` and `hcoord_*.csv` files in 
`data` are the pipeline's per-frame output. They are listed 
for anyone reproducing the behavioral analysis from raw video.

[marm_behavior](https://github.com/williammenegas/marm_behavior) is the
behavioral pipeline itself. One command runs six stages over overhead stereo
video of four differently marked marmosets in the homecage: DeepLabCut pose
estimation, per-animal body-part tracks, per-frame behavioral features, and a
projection of those features into a learned behavioral cluster space. The 80
states the panels here plot, and the per-frame `hlabel` files they read, are
its output.

[marm_filt](https://github.com/williammenegas/marm_filt) denoises the
body-part tracks. A graph neural network with temporal convolutions, 
written in TensorFlow and trained on the tracks themselves, smooths each 
animal's skeleton over time and writes a filtered copy next to each original.

[marm_viz](https://github.com/williammenegas/marm_viz) is the general-purpose
viewer for the outputs. Pointed at a recording folder it draws ten plot types, 
among them spatial occupancy heatmaps, smoothed density maps, ethograms, 
state-usage and t-SNE summaries, head-direction polar histograms, 
behavioral-category transition matrices and cagemate state-usage correlations. 
Several panels in this repository are the published form of one of those 
views, fixed to a single figure and cohort.

## Author

William Menegas

Code and data related to the figures in the accompanying manuscript (Gene
therapy improves behavioral and neural phenotypes in a SHANK3 marmoset model
for autism).

## License

The code in this repository is released under the MIT License; see LICENSE.
