# ParticleBench: Context-Controlled Minimal Pairs, Multi-Model Leaderboard, and Pragmatic Sycophancy for Sentence-Final Particles in Cantonese, Japanese, Korean, and English

- **Author:** Peter Pang ([ORCID 0009-0006-5503-0604](https://orcid.org/0009-0006-5503-0604))
- **Version:** v2.1 (2026-12-12) · **License:** CC BY 4.0
- **Zenodo Preprint & Bundle DOI:** [10.5281/zenodo.25097309](https://doi.org/10.5281/zenodo.25097309)
- **Hugging Face Dataset:** [https://huggingface.co/datasets/chessy795/particlebench](https://huggingface.co/datasets/chessy795/particlebench)
- **GitHub Repository:** [https://github.com/chessy795/particlebench](https://github.com/chessy795/particlebench)
- **Preprint PDF:** `Pang_particlebench_preprint_v2.1.pdf`

## Summary
800-item / 400-pair counterfactual minimal-pair dataset, 160-item blind native-speaker review packet, 6-model complete-pair leaderboard, 200-item misleading suggestion sycophancy audit, three-tier shortcut diagnostics, reproducible scripts, XeLaTeX source, and preprint PDF across Hong Kong Cantonese, Japanese, Korean, and English (37 ending forms, 82 contrasts). Zero-shot pair accuracy spans 98.25% (Meta Muse Ember 1.1) down to 60.50% (GPT-5.4 Nano) against a 72.50% supervised Tier 2 text classifier, sycophancy flips span 0.00% to 28.83%, and surface probes stay near chance (0.4848 to 0.5325 AUROC).

## Repository & Archive Contents
- `Pang_particlebench_preprint_v2.1.pdf`: Compiled preprint PDF
- `particlebench_v2.1.md` & `paper_v2_house.tex`: Manuscript Markdown and portable XeLaTeX source
- `figs_house/`: Publication figures
### Data (`data/`)
- `data/particlebench_v1_800.jsonl`
- `data/HUMAN_PILOT_PACKET.csv`
- `data/table_leaderboard_v2.1.csv`
- `data/table_sycophancy_v2.1.csv`
- `data/leaderboard_and_sycophancy_v2.1.json`
- `data/model_registry_verified.json`
- `data/sycophancy_sample_100pairs.json`
- `data/benchmark_results.json`
- `data/shortcut_results.json`
- `data/v2_diagnostic_extras.json`
- `data/references_verified_v2.json`

### Analysis & Audit Code (`code/`)
- `code/validate_and_harness.py`
- `code/shortcut_audit_particlebench.py`
- `code/compute_leaderboard_stats.py`
- `code/v2_diagnostic_stats.py`
- `code/build_house_figs.py`
- `code/build_v2_paper.py`
- `code/audit_v2.py`

## Citation
```bibtex
@misc{pang2026particlebench,
  author = {Pang, Peter},
  title = {ParticleBench: Context-Controlled Minimal Pairs, Multi-Model Leaderboard, and Pragmatic Sycophancy for Sentence-Final Particles in Cantonese, Japanese, Korean, and English},
  year = {2026},
  doi = {10.5281/zenodo.25097309},
  url = {https://doi.org/10.5281/zenodo.25097309}
}
```
