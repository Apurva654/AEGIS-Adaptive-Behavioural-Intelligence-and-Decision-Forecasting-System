# CERT r4.2 data setup

## Source and verified Hub paths

Source: gated Hugging Face dataset `nguynn/cert-insider-threat-datasets`
([repository](https://huggingface.co/datasets/nguynn/cert-insider-threat-datasets)).
The authenticated account `adititodekar` was able to selectively download these
exact source paths:

| Source path | Local path | Size | Rows |
| --- | --- | ---: | ---: |
| `cmu_kilthub/r4.2/logon.csv` | `data/raw/cert_r4.2/logon.csv` | 58,514,706 bytes | 854,859 |
| `cmu_kilthub/r4.2/device.csv` | `data/raw/cert_r4.2/device.csv` | 28,982,749 bytes | 405,380 |
| `cmu_kilthub/r4.2/file.csv` | `data/raw/cert_r4.2/file.csv` | 193,055,265 bytes | 445,581 |
| `cmu_kilthub/answers/answers.tar.bz2` (selective extraction) | `data/raw/cert_answers/answers/` | 2,595,791 bytes extracted | 70 index rows; 70 detail files |

The event CSVs use the expected schemas and `MM/DD/YYYY HH:MM:SS` timestamps.
Chunked verification found no invalid dates. Ranges were 2010-01-02 through
2011-05-17 for logon, 2010-01-02 through 2011-05-16 for device, and 2010-01-02
through 2011-05-16 for file events. Combined stored raw event and answer data
uses 283,148,511 bytes. HTTP, email, psychometric, and other releases were not
downloaded.

## Answer release mapping

The Hub has one answer archive at `cmu_kilthub/answers/answers.tar.bz2`; its
filename alone does not identify a release. The archive's `answers/insiders.csv`
is the release mapping index. Filtering its `dataset` column to `4.2` yields 70
rows (30 scenario 1, 30 scenario 2, and 10 scenario 3). Every `details` value
resolves to a file under `answers/r4.2-{scenario}/`. Exactly those 70 detail
files and the filtered index were extracted to
`data/raw/cert_answers/answers/insiders.csv` and the corresponding
`r4.2-1/`, `r4.2-2/`, and `r4.2-3/` directories. The filtered index retains the
original columns `dataset,scenario,details,user,start,end`; all 70 rows have
`dataset=4.2`. The detail files contain variable-length mixed event rows and are
not regular rectangular CSV tables.

## Reproducing the selective download

Access requires both authorization on the Hub dataset page and local
authentication. Never store the token in this repository. After access is
granted, authenticate with:

```powershell
hf auth login
```

From the repository root, use `huggingface_hub.snapshot_download` with only the
four allowed paths below. Stage first, verify destinations do not exist, then
copy the event CSVs to the adapter's expected direct paths. Do not overwrite
existing local data.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="nguynn/cert-insider-threat-datasets",
    repo_type="dataset",
    local_dir="data/raw/.cert-r4.2-hf-stage",
    allow_patterns=[
        "cmu_kilthub/r4.2/logon.csv",
        "cmu_kilthub/r4.2/device.csv",
        "cmu_kilthub/r4.2/file.csv",
        "cmu_kilthub/answers/answers.tar.bz2",
    ],
)
```

For answers, inspect the archive's `answers/insiders.csv`, select only rows where
`dataset == "4.2"`, and extract only the `details` files referenced by those
rows from the matching `answers/r4.2-{scenario}/` directory. Write the filtered
index as `data/raw/cert_answers/answers/insiders.csv`. Do not extract other
release directories. Remove the temporary staging directory after verification.

## Event types and limitations

Only logon, device, and file events are present. The results do not cover HTTP,
email, or psychometric behavior. CERT file rows are normalized by the adapter as
`copy_removable`. HTTP visits, if obtained separately, must not be described as
confirmed uploads or downloads.

Raw files are under `data/raw/`, separate from `data/processed/`. The repository
ignores raw data; do not commit these dataset files to GitHub.
