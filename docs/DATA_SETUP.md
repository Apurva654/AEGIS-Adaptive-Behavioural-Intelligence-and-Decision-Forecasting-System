# CERT r4.2 data setup

## Source

The selected source is the gated Hugging Face dataset `nguynn/cert-insider-threat-datasets`, repository type `dataset`. Access was authenticated with `huggingface_hub`; no token is stored in this repository.

Repository: <https://huggingface.co/datasets/nguynn/cert-insider-threat-datasets>

The CMU source record is <https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247>.

## Selective download

The download used `huggingface_hub.snapshot_download()` with an allow-list. The verified remote paths were:

| Remote path | Local path | Status | Reported size |
| --- | --- | --- | ---: |
| `cmu_kilthub/r4.2/logon.csv` | `data/raw/cert_r4.2/cmu_kilthub/r4.2/logon.csv` | unavailable: transfer stalled | 58,514,706 bytes |
| `cmu_kilthub/r4.2/device.csv` | `data/raw/cert_r4.2/cmu_kilthub/r4.2/device.csv` | downloaded and verified | 28,982,749 bytes |
| `cmu_kilthub/r4.2/file.csv` | `data/raw/cert_r4.2/cmu_kilthub/r4.2/file.csv` | unavailable: transfer stalled | 193,055,265 bytes |
| `cmu_kilthub/answers/answers.tar.bz2` | `data/raw/cert_r4.2/cmu_kilthub/answers/answers.tar.bz2` | downloaded and extracted | 1,254,678 bytes |

The two large CSV downloads were attempted with both `snapshot_download()` and the direct `huggingface_hub` file API. Both stalled before delivering bytes in this environment. No other CERT release or unrelated dataset was substituted.

## Answer annotations

The archive was extracted to `data/raw/cert_answers/`. Only the extracted `r4.2-1`, `r4.2-2`, and `r4.2-3` directories were retained, along with shared answer metadata. The r4.2 answer index is `data/raw/cert_answers/answers/insiders.csv`, filtered by `dataset=4.2`.

Chunked verification found 70 r4.2 insider rows/users across scenarios `1`, `2`, and `3`. The per-insider answer event files contain 7,253 records total: 315 for `r4.2-1`, 6,735 for `r4.2-2`, and 203 for `r4.2-3`.

## Verification results

`device.csv` was read with a chunked standard-library CSV reader:

- columns: `id,date,user,pc,activity`
- records: 405,380
- distinct users: 265
- distinct hosts: 971
- invalid `MM/DD/YYYY HH:MM:SS` dates: 0
- local disk used by the downloaded/extracted files: 32,847,587 bytes

`logon.csv` and `file.csv` could not be verified because their transfers did not complete. Their expected schemas remain:

- `logon.csv`: `id,date,user,pc,activity`
- `file.csv`: `id,date,user,pc,filename,content`

## Reproducing the download

Install the Hub client and authenticate on the same machine:

```powershell
py -m pip install --user -U huggingface_hub
py -c "from huggingface_hub import login; login()"
```

Then use a selective download; do not download the full repository:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "nguynn/cert-insider-threat-datasets",
    repo_type="dataset",
    local_dir="data/raw/cert_r4.2",
    allow_patterns=[
        "cmu_kilthub/r4.2/logon.csv",
        "cmu_kilthub/r4.2/device.csv",
        "cmu_kilthub/r4.2/file.csv",
        "cmu_kilthub/answers/answers.tar.bz2",
    ],
)
```

## Limitations

- The working tree currently has only `device.csv`; the complete event pipeline cannot run until `logon.csv` and `file.csv` are downloaded.
- HTTP and email were intentionally not downloaded in this task.
- HTTP visits must not be interpreted as confirmed uploads or downloads.
- CERT file rows represent copies to removable media.
- Labels remain under `data/raw/cert_answers/` and are not model features.

