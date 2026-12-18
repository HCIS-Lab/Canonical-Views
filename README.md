# Canonical-Views

This repository accompanies a study of how an active vision model learns to choose views of an object. The model learns to recognize object categories from the images it selects. The figures report its choices, the shape information in the selected images and what other learners can learn from those views.

## Reproduce the figures

The figure source data in this repository reproduce four main figures and seven supplementary figures on a CPU. From the repository root, use Python 3.11 in a new environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/requirements-figures.txt
python paper/render_figures.py
```

The command writes a PNG and PDF for each of the 11 figures to `paper/figures/current/`. To regenerate one figure, run its script directly, for example `python paper/scripts/plot_figure_3.py`. For Figures 1 and 2 alone, run

```sh
python paper/scripts/plot_figure_1.py
python paper/scripts/plot_figure_2.py
```

The two scripts also export editable SVG files. The second script checks the mean, sample standard deviation, availability and run count for every series at each of 100 epochs against the workbook. When switching versions, use a fresh checkout or consult the output names below. Old files in the output directory are left alone.

### Reading Figures 1 and 2

**Bounding-box view** describes the camera relative to the box around the object. A side view is perpendicular to one of its six faces. To find the four near-side views around a side view, face the box and move the camera 22.5° up, down, left or right around the object. The six faces give 24 near-side positions in total. The other 84 positions form the third group.

**Major-axis exposure** takes the object's major axis into account as well. A camera within 25° of either direction along that axis gives a foreshortened-family view. Apply this test separately to each object.

| Bounding-box view | Within 25° | Outside 25° |
| --- | --- | --- |
| Side view | Foreshortened | Expanded |
| Near-side view | Foreshortened-like | Expanded-like |
| Other | Foreshortened | Oblique |

Figure 1a shows five images of the same object. The first two illustrate the expanded family and the next two the foreshortened family. Their colors match panel 2c. Figure 1b shows how the model chooses and combines images. The original image filenames and the archived data columns `planar_share_pct` and `near_planar_share_pct` retain their historical identifiers. The columns measure side and near-side choices, respectively. The original data fields and filenames containing `Remainder` or `remainder` correspond to **oblique views**. Figure labels use the manuscript terminology.

| Panel | What is counted | Independent runs |
| --- | --- | --- |
| 2a | Side and near-side choices by ResNet-18 | 10 |
| 2b | Side and near-side choices by TinyViT, E21 free condition | 5 |
| 2c | Expanded vs. foreshortened families at the 30 side and near-side positions, each divided by all choices | 10 |
| 2d | Five exposure types at all 114 positions | 10 |
| 2e | Single-image recognition at all 114 positions, grouped into expanded-family, foreshortened-family and oblique views | 5 |

Panel 2c counts only side and near-side views in each family and expresses each count as a percentage of **all** choices. The availability denominator is all 18,240 images of 160 objects. Of these, 3,562 are expanded-family images and 1,238 are foreshortened-family images from the same positions. The comparison within the 30 positions uses a different denominator. At epoch 100, the expanded family accounts for 3,562 of 4,800 available images and 363,517 of 489,794 choices at those positions. Both round to 74.2%. Panels 2d and 2e also include the 1,248 foreshortened images from other positions. The workbook keeps the separate five-run multiview control in the Run selections sheet for Supplementary Note 2.

In Fig. 3, the orange curves keep the number of choices from each group for each object and average over the images within that group. The purple curves keep how often each camera was chosen across all objects and apply those frequencies to every object. The purple curves use all 114 frequencies, including cameras that are rarely selected.

Figure 4 numbers the groups by the views the active model can choose from during training. These are (1) all 114 views, (2) the expanded family, (3) all views outside that family, (4) all oblique views and (5) a fixed subset of oblique views, matched in size to group 2 for each object. Only test panel 4c supplies every image. Supplementary Figures 6 and 7 also label training conditions by which views were available to the selector.

### Figure index

| Location | Comparison | Output name | Script | Figure source data |
| --- | --- | --- | --- | --- |
| Fig. 1 | Bounding-box view, major-axis exposure and the recognition model | `figure_1` | [plot_figure_1.py](paper/scripts/plot_figure_1.py) | [object examples and geometry](paper/source_data/object_examples) |
| Fig. 2 | Multiview and single-image choices over training | `figure_2` | [plot_figure_2.py](paper/scripts/plot_figure_2.py) | [ResNet-18](paper/source_data/TEN_RUN_TRAJECTORIES.csv), [TinyViT](paper/source_data/E20_E21_trajectories.csv), [image counts](paper/source_data/held_out_camera_counts.csv), [single-image runs and plotted values](paper/source_data/Source_Data_Figure_2.xlsx) |
| Fig. 3 | Shape cues in selected and available views | `figure_3` | [plot_figure_3.py](paper/scripts/plot_figure_3.py) | [Source_Data_Figure_3.xlsx](paper/source_data/Source_Data_Figure_3.xlsx) |
| Fig. 4 | Recognition after training with five sets of available views | `figure_4` | [plot_figure_4.py](paper/scripts/plot_figure_4.py) | [E27_E29_trajectories.csv](paper/source_data/E27_E29_trajectories.csv) |
| Supplementary Fig. 1 | Note 5. Training on early, late and alternative views | `supplementary_1` | [plot_training_views.py](paper/scripts/plot_training_views.py) | [Source_Data_Supplementary_Figure_1.xlsx](paper/source_data/Source_Data_Supplementary_Figure_1.xlsx) |
| Supplementary Fig. 2 | Note 5. Learning and recognition from saved selections | `supplementary_2` | [plot_selection_learning.py](paper/scripts/plot_selection_learning.py) | [e18_source_learning_curves.csv](paper/source_data/e18_source_learning_curves.csv), [e18_source_recognizer_scores.csv](paper/source_data/e18_source_recognizer_scores.csv) |
| Supplementary Fig. 3 | Note 6. Scores after replacing a selected view | `supplementary_3` | [plot_replacement_scores.py](paper/scripts/plot_replacement_scores.py) | [replacement_runs.csv](paper/source_data/replacement_runs.csv) |
| Supplementary Fig. 4 | Note 6. Category probability and accuracy after replacement | `supplementary_4` | [plot_replacement_probabilities.py](paper/scripts/plot_replacement_probabilities.py) | [replacement_probability_summary.csv](paper/source_data/replacement_probability_summary.csv), [replacement_probability_by_model.csv](paper/source_data/replacement_probability_by_model.csv) |
| Supplementary Fig. 5 | Note 7. Earlier and final choices on held-out objects | `supplementary_5` | [plot_view_choices.py](paper/scripts/plot_view_choices.py) | [record_37_estimates.csv](paper/source_data/record_37_estimates.csv), [record_38_estimates.csv](paper/source_data/record_38_estimates.csv) |
| Supplementary Fig. 6 | Note 8. Accuracy on MOCHI | `supplementary_6` | [plot_mochi.py](paper/scripts/plot_mochi.py) | [E28_by_run.csv](paper/source_data/E28_by_run.csv) |
| Supplementary Fig. 7 | Note 9. Recognition after exchanging image sets | `supplementary_7` | [plot_exchanged_sets.py](paper/scripts/plot_exchanged_sets.py) | [E30_run_cell_means.csv](paper/source_data/E30_run_cell_means.csv) |

Supplementary Fig. 1 combines two comparisons of accuracy after 100 epochs. Panel (a) compares early and late selections. Panel (b) compares the closer and wider alternatives with late selections. The workbook also preserves the separate 20-epoch loss comparison.

### Optional plots for Supplementary Data 1

Notes 6 and 7 summarize two analyses whose full trajectories are available in records 44 and 45. Run `python paper/render_figures.py --include-diagnostics` to also write the two plots to `paper/figures/diagnostics/`. Each script below can be run separately. The archive prefixes the corresponding CSV names with `record_44_` or `record_45_`.

| Location | Comparison | Output name | Script | Figure source data |
| --- | --- | --- | --- | --- |
| Record 44 | Note 6. Changes in shape cues and recognition scores | `record_44_replacement_correlations` | [plot_replacement_correlations.py](paper/scripts/plot_replacement_correlations.py) | [replacement_correlations.csv](paper/source_data/replacement_correlations.csv) |
| Record 45 | Note 7. Recognition after adding a view | `record_45_added_views` | [plot_added_views.py](paper/scripts/plot_added_views.py) | [e22_run_contrasts.csv](paper/source_data/e22_run_contrasts.csv), [added_view_outcomes.csv](paper/source_data/added_view_outcomes.csv) |

### Optional layout for earlier drafts

The default environment reproduces the current figures. To reproduce the earlier Matplotlib 3.11.2 spacing of Fig. 4 and Supplementary Fig. 6, keep the first environment active and supply a second interpreter for these two figures.

```sh
python3.12 -m venv .venv-layout
.venv-layout/bin/python -m pip install -r paper/requirements-layout.txt
python paper/render_figures.py --layout-python .venv-layout/bin/python
```

The older `MVSelect-main/plot_paper_*` programs and their review notes use historical numbering. Use the scripts in the tables above to reproduce this version.

## Training and analysis

[MVSelect-main](MVSelect-main/) contains the active recognition model, training entry point and evaluation tools. Start with its [setup instructions](MVSelect-main/README.md) for training dependencies. The restricted-view conditions use [the strict-view launcher](MVSelect-main/run_paper_strict_views.py) and [the exclusion launcher](MVSelect-main/run_paper_strict_complement.py). [The held-out and selection analyses](paper/analysis/) include the final-view comparison, earlier-choice comparisons, joint shape cues, selection timing and within-type elongation.

Training requires rendered ShapeNet objects and the study split. Checkpoint analyses also require the appropriate saved models and selection histories. These large inputs are separate from the figure source data. Set `CANONICAL_VIEWS_DATA` to the local data directory where supported (the default is `data/` in the checkout). Archive-based analyses use `CANONICAL_VIEWS_ARCHIVE` or accept input paths on the command line. See each program’s arguments for the files it reads. Obtain the original 3D objects under the [ShapeNet terms](https://shapenet.org/).

## Credit and citation

The study code carries the [HCIS Lab MIT license](LICENSE). The active view-selection implementation builds on Hou, Gould and Zheng, [Learning to Select Views for Efficient Multi-View Understanding](https://openaccess.thecvf.com/content/CVPR2024/html/Hou_Learning_to_Select_Views_for_Efficient_Multi-View_Understanding_CVPR_2024_paper.html).

The [human_multiview-main directory](human_multiview-main/) includes code from Tyler Bonnen, Jitendra Malik and Angjoo Kanazawa’s [Human-level 3D shape perception emerges from multi-view learning](https://arxiv.org/abs/2602.17650), together with study-specific evaluation scripts. Its [original MIT copyright notice](human_multiview-main/LICENSE) is retained. The [upstream repository](https://github.com/tzler/human_multiview) documents the original evaluation and the MOCHI benchmark. Third-party datasets retain their original terms.

The software citation for this review version is in [CITATION.cff](CITATION.cff). Version `2026.12-rc7` identifies the submission candidate. Use the commit permalink to identify the exact snapshot while the draft is under review.
