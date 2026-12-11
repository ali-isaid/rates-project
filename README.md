# Do interest rates predict the stock market? United States vs. Jordan

A random forest tries to predict whether the stock market goes **up next month**, using interest-rate
changes and a few general market variables. The US (Fed, S&P 500) is compared with Jordan (Central Bank of
Jordan, Amman Stock Exchange), whose dinar is pegged to the US dollar.

## Folders

```
rates-project/
├── .venv/                       the Python environment (pandas, Jupyter, Streamlit...), never uploaded
├── .gitignore                   tells git what not to upload (.venv and files made automatically)
├── README.md                    this file
├── requirements.txt             Python packages the project needs
├── data/
│   ├── raw/                     downloaded files, never edited
│   │   ├── us/                  sp500.csv, fed_target_until_2008.csv, fed_target_from_2008.csv,
│   │   │                        cpi.csv, vix.csv, oil.csv
│   │   └── jordan/              cbj_rates_monthly.xlsx, jordan_cpi_monthly.xlsx, ase_index_monthly.xlsx,
│   │                            november_2023.pdf (printed CBJ bulletin, for the sanity check)
│   └── clean/                   made by the notebooks
│       ├── us_monthly.csv       one row per month, 1990-2026 (439 months)
│       ├── jordan_monthly.csv   one row per month, 2007-2026 (236 months)
│       ├── us_latest.csv        the newest US month, for the app's forecast
│       ├── jordan_latest.csv    the newest complete Jordan month, for the app's forecast
│       └── model_results.csv    accuracy table from notebook 4
├── notebooks/                   run them in order
│   ├── 1_download_data.ipynb    how the data was found and downloaded
│   ├── 2_clean_data.ipynb       raw files -> clean monthly tables
│   ├── 3_explore_data.ipynb     charts, hikes vs. cuts, correlations
│   └── 4_model.ipynb            random forest vs. "always guess up"
├── figures/                     charts saved by notebooks 3 and 4
└── app/
    └── app.py                   the Streamlit app: This month, Data, Model, Rate decisions, Compare
```

The rule: **raw data is never changed**. Everything in `data/clean/` and `figures/` can be rebuilt by
running the notebooks again.

## Where each step is

| Question | Where |
|---|---|
| How was the data found and downloaded? | `notebooks/1_download_data.ipynb` (FRED and Yahoo by code; Jordan by hand from the CBJ Statistical Database) |
| How was it cleaned? | `notebooks/2_clean_data.ipynb` (daily -> monthly, missing months, checks against the printed CBJ bulletin) |
| How is it presented? | `notebooks/3_explore_data.ipynb` and the app's **Data** tab |
| How is the model fed? | `notebooks/4_model.ipynb` (features, 80/20 split in time order, random forest) |
| How was the app built? | `app/app.py` |

## How to run

Everything, including the Python environment (`.venv`), is in this one folder. Open Terminal, then:

```
cd ~/Documents/rates-project
.venv/bin/jupyter lab               # open and run the notebooks
.venv/bin/streamlit run app/app.py  # start the app, then open http://localhost:8501
```

The `.venv` was built on this Mac. On another computer, make a new one instead:
`python3 -m venv .venv` then `.venv/bin/pip install -r requirements.txt`.

## Main result

| | Forest with rates | Forest without rates | Always guess "up" |
|---|---|---|---|
| United States | 62.5% | 55.7% | 62.5% |
| Jordan | 45.8% | 43.8% | 64.6% |

Accuracy on the last 20% of months (US: Jun 2019 – Sep 2026, Jordan: Jun 2023 – Sep 2026).
The forest never beats "always guess up", so monthly interest-rate changes don't help predict whether the
market rises next month, in either country.

## Online version

The app can run online for free on Streamlit Community Cloud, straight from a GitHub copy of this folder
(`.venv` is never uploaded: `.gitignore` leaves it out). Streamlit installs the packages in
`requirements.txt` itself, and starts `app/app.py`.
