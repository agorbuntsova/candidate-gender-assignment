# %% [markdown]
# # Get candidates from git

# %%
import os
import re
import csv
import io
from typing import List, Dict, Any

import requests
import pandas as pd
from tqdm.auto import tqdm  # <- add

OWNER = "mggg"
REPO = "scot-elex"
BRANCH = "main"

API_BASE = "https://api.github.com"
CONTENTS_URL = f"{API_BASE}/repos/{OWNER}/{REPO}/contents"

from dotenv import load_dotenv
load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")


def _gh_headers():
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "scot-elex-candidate-parser/1.0",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def list_repo_dir(path: str):
    url = f"{CONTENTS_URL}/{path}"
    params = {"ref": BRANCH}
    r = requests.get(url, headers=_gh_headers(), params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def download_file(download_url: str) -> str:
    r = requests.get(download_url, headers=_gh_headers(), timeout=60)
    r.raise_for_status()
    return r.text


_CAND_RE = re.compile(r'^\s*Candidate\s+\d+\s*$', re.IGNORECASE)


def extract_candidates_from_csv_text(text: str):
    records = []
    reader = csv.reader(io.StringIO(text), skipinitialspace=True)

    for row in reader:
        if not row:
            continue
        first = row[0].strip().strip('"')
        if _CAND_RE.match(first):
            name = row[1].strip().strip('"') if len(row) > 1 else None
            party = row[2].strip().strip('"') if len(row) > 2 else None
            if name:
                records.append((name, party))
    return records


def build_panel(n_min: int = 3, n_max: int = 14) -> pd.DataFrame:
    records = []

    folders = [f"{n}_cands" for n in range(n_min, n_max + 1)]
    for folder in tqdm(folders, desc="Folders"):
        items = list_repo_dir(folder)

        csv_items = [
            it for it in items
            if it.get("type") == "file" and it["name"].lower().endswith(".csv")
        ]

        for it in tqdm(csv_items, desc=f"CSVs in {folder}", leave=False):
            file_name = f"{folder}/{it['name']}"
            text = download_file(it["download_url"])

            candidates = extract_candidates_from_csv_text(text)

            for name, party in candidates:
                records.append({
                    "file": file_name,
                    "candidate_name": name,
                    "party_label": party
                })

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values(["file", "candidate_name"], kind="stable").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df_panel = build_panel(3, 14)
    print(df_panel.head(20))
    print(f"\nRows: {len(df_panel):,}")
    print(f"Unique files: {df_panel['file'].nunique():,}")
    df_panel.to_csv("scot_elex_candidates_panel.csv", index=False)

# %% [markdown]
# # Create a list of unique candidate names

# %%
import pandas as pd

df_panel = pd.read_csv('scot_elex_candidates_panel.csv')

df_panel.loc[:,'candidate_name_corrected'] = df_panel['candidate_name'].copy()
df_panel.loc[df_panel['candidate_name_corrected'] == 'St Ew Ar T Ad Am S', 'candidate_name_corrected'] = 'Stewart Adams'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Gl En D Av Id R Ey No Lds', 'candidate_name_corrected'] = 'Glen David Reynolds'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Ia In R On Al D Mc La Chlan Cameron', 'candidate_name_corrected'] = 'Iain Ronald McLachlan Cameron'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Ja Me S An Dr Ew L Ow', 'candidate_name_corrected'] = 'James Andrew Low'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Mi Ke R Oy', 'candidate_name_corrected'] = 'Mike Roy'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Ne Il W Oo Dw Ar D', 'candidate_name_corrected'] = 'Neil Woodward'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Sa Nd Y Le Sl Ie', 'candidate_name_corrected'] = 'Sandy Leslie'
df_panel.loc[df_panel['candidate_name_corrected'] == 'Le', 'candidate_name_corrected'] = 'Leòdhas Massie'
df_panel.loc[df_panel['candidate_name_corrected'] == 'E', 'candidate_name_corrected'] = 'Eòghann MacColl'
df_panel.loc[df_panel['candidate_name_corrected'] == 'J', 'candidate_name_corrected'] = 'Jérémie Fernandes'


# %%
df_panel["first_name"] = (
    df_panel["candidate_name_corrected"]
    .str.split(" ", n=1)
    .str[0]
)

# %%
df_panel

# %%
df_panel[df_panel.file == '6_cands/moray_2022_ward6.csv']

# %%
df_panel[df_panel["first_name"].str.len() < 3].drop_duplicates(subset = ['first_name'])

# %%
names_unique = sorted(df_panel['first_name'].unique())

# %%
len(names_unique)

# %% [markdown]
# # Predict gender using genderize.io

# %%
import time
from typing import List, Dict, Any, Optional

import requests
import pandas as pd
from tqdm.auto import tqdm


def genderize_lookup_debug(
    names: List[str],
    api_key: Optional[str] = "3c1d7909b1338a4fa34af33c63a5219b",
    batch_size: int = 10,
    sleep_s: float = 1.0,
    timeout: int = 30,
    max_retries: int = 3,
    use_batch: bool = True,  # set False to force single-name requests
) -> pd.DataFrame:
    base_url = "https://api.genderize.io"
    session = requests.Session()
    session.headers.update({"User-Agent": "name-gender-lookup/1.0"})

    # Clean & dedupe preserving order
    seen = set()
    clean_names = []
    for n in names:
        if n is None:
            continue
        s = str(n).strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            clean_names.append(s)

    rows: List[Dict[str, Any]] = []

    if not use_batch:
        for nm in tqdm(clean_names, desc="genderize (single)"):
            params = {"name": nm}
            if api_key:
                params["apikey"] = api_key

            last_err = None
            for attempt in range(max_retries):
                try:
                    r = session.get(base_url, params=params, timeout=timeout)
                    status = r.status_code
                    if status in (429, 502, 503, 504):
                        time.sleep(min(60, 2 ** attempt))
                        continue
                    # capture body even on errors
                    if status != 200:
                        rows.append({
                            "name": nm, "gender": None, "probability": None, "count": None,
                            "status_code": status, "error": r.text[:300]
                        })
                        break

                    data = r.json()
                    data["status_code"] = status
                    rows.append(data)
                    break
                except Exception as e:
                    last_err = repr(e)
                    time.sleep(min(60, 2 ** attempt))
            else:
                rows.append({
                    "name": nm, "gender": None, "probability": None, "count": None,
                    "status_code": None, "error": last_err or "request_failed"
                })

            time.sleep(sleep_s)

        return pd.DataFrame(rows)

    # batched mode
    total_batches = (len(clean_names) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(clean_names), batch_size), total=total_batches, desc="genderize (batch)"):
        batch = clean_names[i:i + batch_size]
        params = [("name[]", nm) for nm in batch]
        if api_key:
            params.append(("apikey", api_key))

        last_err = None
        for attempt in range(max_retries):
            try:
                r = session.get(base_url, params=params, timeout=timeout)
                status = r.status_code
                if status in (429, 502, 503, 504):
                    time.sleep(min(60, 2 ** attempt))
                    continue

                if status != 200:
                    # record one row per name with the same failure reason
                    for nm in batch:
                        rows.append({
                            "name": nm, "gender": None, "probability": None, "count": None,
                            "status_code": status, "error": r.text[:300]
                        })
                    break

                data = r.json()
                if isinstance(data, dict):
                    data = [data]
                for obj in data:
                    obj["status_code"] = status
                    rows.append(obj)
                break

            except Exception as e:
                last_err = repr(e)
                time.sleep(min(60, 2 ** attempt))
        else:
            for nm in batch:
                rows.append({
                    "name": nm, "gender": None, "probability": None, "count": None,
                    "status_code": None, "error": last_err or "request_failed"
                })

        time.sleep(sleep_s)

    return pd.DataFrame(rows)

# %%
df_genderize = genderize_lookup_debug(names_unique, use_batch=False, sleep_s=0.2)
df_genderize.to_csv('/Users/agorbuntsova/Downloads/Modeling_Democracy_Project/unique_names_gender_predicted.csv', index = False)

# %%
import pandas as pd

df_genderize = pd.read_csv('/Users/agorbuntsova/Downloads/Modeling_Democracy_Project/unique_names_gender_predicted.csv')

# %%
df_genderize[df_genderize['probability'] < 0.7]

# %%
# manual editing 

weak_cases = df_genderize.loc[df_genderize.probability <= 0.5, 'name'].tolist()

df_genderize.loc[df_genderize['name'] == 'A.I.', ['gender', 'probability']] = ['male', 1] #https://www.highland.gov.uk/councillors/13/willie-mackay
df_genderize.loc[df_genderize['name'] == 'Bailey-Lee', ['gender', 'probability']] = ['male', 1] #https://www.fife.gov.uk/kb/docs/articles/about-your-council2/politicians-and-committees/your-local-councillors/councillor/cowdenbeath/cllr.-bailey-lee-robb
df_genderize.loc[df_genderize['name'] == 'Cairinne', ['gender', 'probability']] = ['female', 1]
df_genderize.loc[df_genderize['name'] == 'Cryle', ['gender', 'probability']] = ['male', 1] # https://find-and-update.company-information.service.gov.uk/officers/As9Sm4TX-ywC3V-4KIqNqR3hetk/appointments
df_genderize.loc[df_genderize['name'] == 'Di', ['gender', 'probability']] = ['female', 1] #https://en.wikipedia.org/wiki/2022_Glasgow_City_Council_election
df_genderize.loc[df_genderize['name'] == 'Draeyk', ['gender', 'probability']] = ['male', 1] #https://greens.scot/team/dr-yk-van-der-h-rn
df_genderize.loc[df_genderize['name'] == 'Eildh', ['gender', 'probability']] = ['female', 1]
df_genderize.loc[df_genderize['name'] == 'Fhinan', ['gender', 'probability']] = ['male', 1]
df_genderize.loc[df_genderize['name'] == 'Mairianna', ['gender', 'probability']] = ['female', 1]
df_genderize.loc[df_genderize['name'] == 'Morgwn', ['gender', 'probability']] = ['male', 1] #https://www.heraldscotland.com/news/25850783.alba-party-deselects-holyrood-candidate-amid-leadership-turmoil/
df_genderize.loc[df_genderize['name'] == 'Morven-May', ['gender', 'probability']] = ['female', 1] #https://www.highland.gov.uk/councillors/12/morven-may-maccallum
df_genderize.loc[df_genderize['name'] == 'Tunweer', ['gender', 'probability']] = ['male', 1]

df_genderize = df_genderize[['name', 'gender', 'probability']]
df_genderize.columns = ['first_name', 'gender_predicted', 'gender_prob']

df_panel[df_panel['first_name'].isin(weak_cases)]

# %%
df_merged = pd.merge(df_panel, df_genderize, on = 'first_name', how = 'left')

# %%
df_merged.to_csv('/Users/agorbuntsova/Downloads/Modeling_Democracy_Project/candidates_panel_gender_predicted.csv', index = False)

# %%
df_merged = pd.read_csv('/Users/agorbuntsova/Downloads/Modeling_Democracy_Project/candidates_panel_gender_predicted.csv')

# %%
df_merged[df_merged['gender_prob'] < 0.7]


