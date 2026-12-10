# EdiGlobe — Consumer Segmentation

A machine-learning minor project exploring consumer segmentation using K-Means clustering and a Streamlit dashboard.

## Repository structure

```text
.
├── archive/                 # Original packaged source archive
├── data/                    # Input datasets
├── docs/
│   ├── presentation/
│   ├── report/
│   └── technical/
├── results/
│   └── figures/
└── src/
    └── dashboard.py         # Streamlit application
```

## Run the dashboard

Create a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install streamlit pandas matplotlib seaborn scikit-learn
streamlit run src/dashboard.py
```

Upload a CSV containing the columns expected by the dashboard: `Age`, `Monthly Income`, `App Usage Time (hrs)`, and `Health Awareness (%)`.

## Contents

- `src/dashboard.py`: Streamlit interface and K-Means workflow.
- `data/`: project dataset.
- `results/figures/`: generated clustering visualisation.
- `docs/`: report, presentation, and technical notes.
- `archive/`: original ZIP archive retained for provenance.

## Notes

The dashboard currently configures three clusters. Validate feature names and dataset schema before using a different CSV. The repository preserves the supplied project materials; the ZIP is retained as an archive rather than unpacked over the working files.

## License

See [LICENSE](LICENSE).