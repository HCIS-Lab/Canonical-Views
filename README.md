# Canonical-Views

This repository accompanies a study of how an active vision model learns to choose views of an object. The model learns to recognize object categories from the images it selects. The figures report its choices, the shape information in the selected images and what other learners can learn from those views.

## Reproduce the figures

The included figure source data are sufficient to draw the five main figures, four Extended Data figures and five supplementary figures on a CPU. From the repository root, use Python 3.11 in a new environment:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/requirements-figures.txt
python paper/render_figures.py
```

To draw a single figure, run its script with the same interpreter. For example, `python paper/scripts/plot_figure_3.py` writes the shape-cue figure to `paper/figures/`. All scripts place their output in that directory. Two scripts each draw a pair of figures that share an analysis.

| Figure | Comparison | Script | Figure source data |
| --- | --- | --- | --- |
| Fig. 1 | Viewing directions and view families | [plot_figure_1.py](paper/scripts/plot_figure_1.py) | [TEN_RUN_TRAJECTORIES.csv](paper/source_data/TEN_RUN_TRAJECTORIES.csv), [E20_E21_trajectories.csv](paper/source_data/E20_E21_trajectories.csv), [object_examples](paper/source_data/object_examples) |
| Fig. 2 | Single-image and multiview selections | [plot_figure_2.py](paper/scripts/plot_figure_2.py) | [Source_Data_Figure_2.xlsx](paper/source_data/Source_Data_Figure_2.xlsx) |
| Fig. 3 | Shape cues in selected views | [plot_figure_3.py](paper/scripts/plot_figure_3.py) | [Source_Data_Figure_3.xlsx](paper/source_data/Source_Data_Figure_3.xlsx) |
| Fig. 4 | Recognition with restricted training views | [plot_figure_4.py](paper/scripts/plot_figure_4.py) | [E27_E29_trajectories.csv](paper/source_data/E27_E29_trajectories.csv) |
| Fig. 5 | Learning from early and late selections | [plot_figure_5.py](paper/scripts/plot_figure_5.py) | [Source_Data_Figure_5.xlsx](paper/source_data/Source_Data_Figure_5.xlsx) |
| Extended Data Fig. 1 | Replacing selected views | [plot_replacement_scores.py](paper/scripts/plot_replacement_scores.py) | [replacement_runs.csv](paper/source_data/replacement_runs.csv) |
| Extended Data Fig. 2 | Category probability after replacement | [plot_replacement_probabilities.py](paper/scripts/plot_replacement_probabilities.py) | [replacement_probability_summary.csv](paper/source_data/replacement_probability_summary.csv), [replacement_probability_by_model.csv](paper/source_data/replacement_probability_by_model.csv) |
| Extended Data Fig. 3 | Learning and recognition from saved selections | [plot_selection_learning.py](paper/scripts/plot_selection_learning.py) | [e18_source_learning_curves.csv](paper/source_data/e18_source_learning_curves.csv), [e18_source_recognizer_scores.csv](paper/source_data/e18_source_recognizer_scores.csv) |
| Extended Data Fig. 4 | Earlier and final choices on held-out objects | [plot_view_choices.py](paper/scripts/plot_view_choices.py) | [record_37_estimates.csv](paper/source_data/record_37_estimates.csv), [record_38_estimates.csv](paper/source_data/record_38_estimates.csv) |
| Supplementary Fig. 1 | Shape cues and the effect of replacement | [plot_replacement_scores.py](paper/scripts/plot_replacement_scores.py) | [replacement_correlations.csv](paper/source_data/replacement_correlations.csv) |
| Supplementary Fig. 2 | Exchanging selected image sets | [plot_exchanged_sets.py](paper/scripts/plot_exchanged_sets.py) | [E30_run_cell_means.csv](paper/source_data/E30_run_cell_means.csv) |
| Supplementary Fig. 3 | Recognition after adding a view | [plot_added_views.py](paper/scripts/plot_added_views.py) | [e22_run_contrasts.csv](paper/source_data/e22_run_contrasts.csv), [added_view_contrast.json](paper/source_data/added_view_contrast.json) |
| Supplementary Fig. 4 | MOCHI shape judgments | [plot_mochi.py](paper/scripts/plot_mochi.py) | [E28_by_run.csv](paper/source_data/E28_by_run.csv) |
| Supplementary Fig. 5 | View-type-matched replacements | [plot_figure_5.py](paper/scripts/plot_figure_5.py) | [Source_Data_Figure_5.xlsx](paper/source_data/Source_Data_Figure_5.xlsx) |

## Training and analysis

[MVSelect-main](MVSelect-main/) contains the active recognition model, training entry point and evaluation tools. Start with its [setup instructions](MVSelect-main/README.md) for training dependencies. The restricted-view conditions use [the strict-view launcher](MVSelect-main/run_paper_strict_views.py) and [the exclusion launcher](MVSelect-main/run_paper_strict_complement.py). [The held-out and selection analyses](paper/analysis/) include the final-view comparison, earlier-choice comparisons, joint shape cues, selection timing and within-type elongation.

Training requires rendered ShapeNet objects and the study split. Checkpoint analyses also require the appropriate saved models and selection histories. These large inputs are separate from the figure source data. Set `CANONICAL_VIEWS_DATA` to the local data directory where supported (the default is `data/` in the checkout). Archive-based analyses use `CANONICAL_VIEWS_ARCHIVE` or accept input paths on the command line. See each program’s arguments for the files it reads. Obtain the original 3D objects under the [ShapeNet terms](https://shapenet.org/).

## Credit and citation

The study code carries the [HCIS Lab MIT license](LICENSE). The active view-selection implementation builds on Hou, Gould and Zheng, [Learning to Select Views for Efficient Multi-View Understanding](https://openaccess.thecvf.com/content/CVPR2024/html/Hou_Learning_to_Select_Views_for_Efficient_Multi-View_Understanding_CVPR_2024_paper.html).

The [human_multiview-main directory](human_multiview-main/) includes code from Tyler Bonnen, Jitendra Malik and Angjoo Kanazawa’s [Human-level 3D shape perception emerges from multi-view learning](https://arxiv.org/abs/2602.17650), together with study-specific evaluation scripts. Its [original MIT copyright notice](human_multiview-main/LICENSE) is retained. The [upstream repository](https://github.com/tzler/human_multiview) documents the original evaluation and the MOCHI benchmark. Third-party datasets retain their original terms.

The software citation for this review version is in [CITATION.cff](CITATION.cff). Version `2026.12-rc1` identifies the submission candidate. Use the commit permalink to identify the exact snapshot while the draft is under review.
