# Clean and enrich PhD supervisor data

## Prerequisites

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It automatically downloads Python 3.12 if needed and manages the project environment and dependencies.

## Setup

1. **Clone or download the repository** to your local machine.

2. **Place [raw data](data/raw/README.md) in `data/raw`** to run the notebook.

3. **Navigate to the project directory** in the terminal or command prompt.

4. **Install Python and the dependencies:**
   
   ```bash
   uv sync --locked
   ```

   This creates `.venv` using `pyproject.toml` and `uv.lock`. No environment activation is needed.

5. **Run Jupyter Notebook:**

   After setting up the environment and installing dependencies, start the Jupyter notebook:
   
   ```bash
   uv run jupyter notebook
   ```
   
6. **(Optional) Identify yourself to the APIs**

    Create `contact_email.txt` in the project root and put your email address on one line. Metadata preparation sends it to the [DataCite identified tier](https://support.datacite.org/docs/rate-limit) and the [Crossref polite pool](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/). Both tiers are free.

    ```contact_email.txt
    mail@example.com
    ```

7. **Run the cleaning notebook**

   Open and run `clean_data.ipynb` in Jupyter.

8. **Prepare metadata from DataCite and Crossref**

   ```bash
   uv run Prepare_Metadata_from_API.py
   ```

   The script writes `data/cleaned/prep_thesis_metadata_datacite_crossref.csv` alongside the default input. Full runs, subsets, and gold-standard runs all use that file. The CSV groups inputs (`in:`), provider output (`out:`), and metadata (`meta:`) in that order. The inputs include the source title, year, and any DOI hint used in the query. The metadata includes the API query fields (`meta:query_fields`), the fields used to verify the match (`meta:match_fields`), and the provider sequence and fallback reason (`meta:provider_path`).

   Crossref supplies records for theses with no verified DataCite match. The script retries temporary failures with the same provider. Each run recomputes matches and reuses available API responses from `datacite_cache.sqlite` and `crossref_cache.sqlite`.

9. **Run the Open Alex matching**

   Run the matching script from the project directory.

   ```bash
   uv run Open_Alex_Match.py
   ```

   Matching reports which prepared metadata file it uses. If the file is missing, the script asks you whether to continue without it.

## Reducing OpenAlex API costs

The matching workflow reduces API usage through the following choices:

- PhD matching uses source DOI hints, optional prepared thesis metadata, one OpenAlex author search, and local title and dated coauthorship evidence. OpenAlex singleton lookups connect thesis DOIs to authorships. Verified thesis DOIs can identify duplicate source records.
- When regular matching cannot confirm a PhD or an API-searched contributor, OpenAlex autocomplete can supply additional candidates for the evidence checks.
- Shared-publication and thesis-coauthor checks use the authorships already returned with the selected PhD's works, avoiding separate publication queries for each contributor.
- Paid works requests use one page of up to 100 works for each of up to ten PhD candidates across name search and autocomplete. A PhD confirmed through repository metadata uses the linked thesis and any works already retrieved for that author. Paid contributor searches require a confirmed PhD with supporting evidence from name search or autocomplete. They run through `min_rank_contrib` (currently slots 1–2). Other slots use available coauthors.
- An existing pilot-supervisor lookup is loaded from disk.
- Sampling, contributor selection, and gold-standard mode in [dataset_config.yaml](dataset_config.yaml) allow smaller runs before processing the full dataset.

Limiting retrieval reduces requests but can miss matching evidence outside the fetched works and authorships.

For source-listed contributors, retain all regular search profiles that pass `name_sanity_check()` through their primary or alternative name and satisfy either the existing affiliation requirements or qualifying publication support, deduplicated by author ID. When those checks leave the contributor unconfirmed, autocomplete can confirm a uniquely strongest candidate based on shared publications, affiliation, and name evidence. A qualifying retrieved PhD work lists the contributor, has a valid work ID, and falls between graduation − 4 and graduation + 1 inclusive. The identified thesis and works with its normalized title qualify, including dissertations. Other dissertations are excluded. Distinct work IDs count once. Publication support requires neither a DOI nor affiliations and makes no additional requests.

### OpenAlex API pricing

As of 29 October 2026, [OpenAlex pricing](https://help.openalex.org/access/example-costs/) charges the following rates in USD per API request (one results page):

| Request type | Cost per request | Use in the extraction |
| --- | ---: | --- |
| Author-name search (`/authors?search=...`) | $0.001 | One search per nonempty PhD name. One search per eligible contributor, returning up to 100 profiles. |
| Filtered works list (`/works?filter=author.id:...`) | $0.0001 | One request per PhD candidate checked, up to ten candidates and 100 works per candidate. |

Single-entity lookups by ID, DOI or ORCID are free. DataCite and Crossref requests run during metadata preparation. Thesis-title similarity is computed locally with [SPECTER](https://github.com/allenai/specter). Affiliation and coauthorship checks reuse available data.

The gold-standard sample contains 500 rows, of which 497 have a PhD name. The other three have no thesis year and are retained without lookup. Assuming two contributors per named PhD[^1], a fresh run with no cache hits has this conservative paid request budget:

[^1]: By default, only contributor slots 1–2 permit name searches and matching contributor candidates by retrieved Open Alex IDs. Later slots use are matched by coauthorship names based on the already retrieved main author's publications. This method saves API cost while still providing data for later contributors. The name comparison uses a rule-based approach combined with literal matching (c.f. `name_sanity_check()`)

| Extraction step | Requests | API usage cost |
| --- | ---: | ---: |
| PhD name searches | 497 | $0.497 |
| Contributor name searches | 994 | $0.994 |
| Works lists for up to 10 candidates per PhD | Up to 4,970 | Up to $0.497 |
| **Total (up to)** | **6,461** | **$1.988** |

As of 29 October 2026, OpenAlex includes $1 of free daily usage with an API key. The script stops when the daily allowance and prepaid balance are exhausted.
