# Canonical-Views

This repository accompanies a study of how an active vision model learns to choose views of an object. The model learns to recognize object categories from the images it selects. The figures report its choices, the shape information in the selected images and what other learners can learn from those views.

## Reproduce the figures

The figure source data in this repository reproduce four main figures, four Extended Data figures and three supplementary figures on a CPU. From the repository root, use Python 3.11 in a new environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/requirements-figures.txt
python paper/render_figures.py
```

The command writes a PNG and PDF for each of the 11 figures to `paper/figures/current/`. To regenerate one figure, run its script directly, for example `python paper/scripts/plot_figure_3.py`. Older builds may have left files in the parent directory. The table below follows the current manuscript and shorter supplement.

| Location | Comparison | Output name | Script | Figure source data |
| --- | --- | --- | --- | --- |
| Fig. 1 | Viewing directions and view families | `figure_1` | [plot_figure_1.py](paper/scripts/plot_figure_1.py) | [TEN_RUN_TRAJECTORIES.csv](paper/source_data/TEN_RUN_TRAJECTORIES.csv), [E20_E21_trajectories.csv](paper/source_data/E20_E21_trajectories.csv), [object_examples](paper/source_data/object_examples), [camera-group counts](paper/source_data/held_out_camera_counts.csv) |
| Fig. 2 | Single-image and multiview selections | `figure_2` | [plot_figure_2.py](paper/scripts/plot_figure_2.py) | [Source_Data_Figure_2.xlsx](paper/source_data/Source_Data_Figure_2.xlsx) |
| Fig. 3 | Shape cues in selected and available views | `figure_3` | [plot_figure_3.py](paper/scripts/plot_figure_3.py) | [Source_Data_Figure_3.xlsx](paper/source_data/Source_Data_Figure_3.xlsx) |
| Fig. 4 | Recognition with five training view pools | `figure_4` | [plot_figure_4.py](paper/scripts/plot_figure_4.py) | [E27_E29_trajectories.csv](paper/source_data/E27_E29_trajectories.csv) |
| Extended Data Fig. 1 | Scores after replacing a selected view | `extended_data_1` | [plot_replacement_scores.py](paper/scripts/plot_replacement_scores.py) | [replacement_runs.csv](paper/source_data/replacement_runs.csv) |
| Extended Data Fig. 2 | Category probability and accuracy after replacement | `extended_data_2` | [plot_replacement_probabilities.py](paper/scripts/plot_replacement_probabilities.py) | [replacement_probability_summary.csv](paper/source_data/replacement_probability_summary.csv), [replacement_probability_by_model.csv](paper/source_data/replacement_probability_by_model.csv) |
| Extended Data Fig. 3 | Learning and recognition from saved selections | `extended_data_3` | [plot_selection_learning.py](paper/scripts/plot_selection_learning.py) | [e18_source_learning_curves.csv](paper/source_data/e18_source_learning_curves.csv), [e18_source_recognizer_scores.csv](paper/source_data/e18_source_recognizer_scores.csv) |
| Extended Data Fig. 4 | Earlier and final choices on held-out objects | `extended_data_4` | [plot_view_choices.py](paper/scripts/plot_view_choices.py) | [record_37_estimates.csv](paper/source_data/record_37_estimates.csv), [record_38_estimates.csv](paper/source_data/record_38_estimates.csv) |
| Supplementary Fig. 1 | Note 5. Training on early, late and alternative views | `supplementary_1` | [plot_training_views.py](paper/scripts/plot_training_views.py) | [Source_Data_Supplementary_Figure_1.xlsx](paper/source_data/Source_Data_Supplementary_Figure_1.xlsx) |
| Supplementary Fig. 2 | Note 8. Accuracy on MOCHI | `supplementary_2` | [plot_mochi.py](paper/scripts/plot_mochi.py) | [E28_by_run.csv](paper/source_data/E28_by_run.csv) |
| Supplementary Fig. 3 | Note 9. Recognition after exchanging image sets | `supplementary_3` | [plot_exchanged_sets.py](paper/scripts/plot_exchanged_sets.py) | [E30_run_cell_means.csv](paper/source_data/E30_run_cell_means.csv) |

Supplementary Fig. 1 combines two comparisons of accuracy after 100 epochs. Panel (a) compares early and late selections. Panel (b) compares the closer and wider alternatives with late selections. The workbook also preserves the separate 20-epoch loss comparison.

### Optional plots for Supplementary Data 1

Notes 6 and 7 summarize two analyses whose full trajectories are available in records 44 and 45. Run `python paper/render_figures.py --include-diagnostics` to also write the two plots to `paper/figures/diagnostics/`. Each script below can be run separately. The archive prefixes the corresponding CSV names with `record_44_` or `record_45_`.

| Location | Comparison | Output name | Script | Figure source data |
| --- | --- | --- | --- | --- |
| Record 44 | Note 6. Changes in shape cues and recognition scores | `record_44_replacement_correlations` | [plot_replacement_correlations.py](paper/scripts/plot_replacement_correlations.py) | [replacement_correlations.csv](paper/source_data/replacement_correlations.csv) |
| Record 45 | Note 7. Recognition after adding a view | `record_45_added_views` | [plot_added_views.py](paper/scripts/plot_added_views.py) | [e22_run_contrasts.csv](paper/source_data/e22_run_contrasts.csv), [added_view_outcomes.csv](paper/source_data/added_view_outcomes.csv) |

### Matching the original figure layout

The default environment reproduces all plotted values. The original layouts for Fig. 4 and Supplementary Fig. 2 used Matplotlib 3.11.2. To match their spacing as well, keep the first environment active and supply a second Python interpreter for just these two figures.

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

The software citation for this review version is in [CITATION.cff](CITATION.cff). Version `2026.12-rc6` identifies the submission candidate. Use the commit permalink to identify the exact snapshot while the draft is under review.
