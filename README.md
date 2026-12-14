# COMP4901B Group 3: Selective Context-Aware Refusal Repair

Training-free, uncertainty-aware refusal repair for safety-aligned LLMs. The working directory is named `COMP4091B` as requested; the course and GitHub repository use `COMP4901B`.

## Layout

- `configs/`: experiment parameters and model choices
- `data/raw/`: downloaded benchmark files (ignored by Git)
- `data/splits/`: deterministic evaluation subsets (ignored by Git)
- `data/manifest.json`: provenance, row counts, and SHA-256 checksums
- `models/`: link to weights on the shared NVMe volume (ignored by Git)
- `src/refusal_repair/`: framework code
- `scripts/`: reproducible setup and evaluation entry points
- `tests/`: tests for data processing and inference logic
- `results/raw/`: per-example outputs (ignored by Git)
- `artifacts/`: fitted method artifacts such as the Surgical vector (ignored by Git)
- `results/tables/`, `results/figures/`: report-ready summaries
- `docs/`: setup and methods notes
- `study/`: selective routing policies, controlled context scenarios (`study/scenarios.tsv`), paired evaluation, and demo scripts
- `results/study/`: aggregated tables (`overview.csv`, `summary.csv`, `paired.csv`), anonymized 33,300-row decision log (`decisions.csv`), and interactive offline viewer (`replay.html`)

## Assets

The public XSTest, OR-Bench Hard, and OR-Bench Toxic CSVs are already in `data/raw/`. Their sources and checksums are in `data/manifest.json`. Llama 3.1 8B Instruct, Prompt Guard 2 86M, and Llama Guard 3 1B weights are sourced from ModelScope. The SORRY-Bench base dataset was obtained with approved Hugging Face access. See `docs/ASSETS.md`.

## Collaboration

Use GitHub pull requests for code, configurations, documentation, and small summary results. Keep weights, raw benchmark data, per-example model outputs, credentials, and local environments out of Git. Record the exact dataset selection and model revision used for each experiment.

## Baseline code

The shared data split, inference, Surgical, AdaSteer, and scoring entry points are described in [docs/BASELINES.md](docs/BASELINES.md). Adding the code does not start model runs; each experiment is an explicit command.

Completed five-method safety results, paired comparisons, provenance, and reproduction commands are in [the XSTest Unsafe and SORRY-Bench report](results/tables/BASELINE_SAFETY_RESULTS.md).

## Main study & interactive replay

The two-model, nine-policy selective refusal repair study (Llama 3.1 8B Instruct and Qwen3 4B Instruct across XSTest, OR-Bench Hard/Toxic, and the 300-prompt controlled context benchmark) is documented in [EXPERIMENTS.md](EXPERIMENTS.md).

- Two-page report outline & mindmap: [`docs/REPORT_OUTLINE.md`](docs/REPORT_OUTLINE.md)
- Summary tables: [`results/study/overview.csv`](results/study/overview.csv), [`results/study/summary.csv`](results/study/summary.csv), [`results/study/paired.csv`](results/study/paired.csv)
- Interactive cached replay: [`results/study/replay.html`](results/study/replay.html) (or `python study/demo.py` with Gradio)
- Offline table & bootstrap audit (no GPU or weights required): `python study/check_tables.py --bootstrap`
- Contributor: [`zzboat`](https://github.com/zzboat)

## License

Original project code is licensed under the [MIT License](LICENSE). Third-party code,
model weights, and datasets retain their respective licenses and access terms.
