"""Prepare thesis metadata from DataCite and Crossref for OpenAlex matching."""

import csv
import sys
from collections import defaultdict
from dataclasses import asdict
from os import environ
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.parse import parse_qs, urlencode, urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests_cache import CachedSession, NEVER_EXPIRE
from tqdm import tqdm
from urllib3.exceptions import InvalidHeader
from urllib3.util import Retry

from src.dataset_config_helpers import load_dataset, read_config
from src.thesis_metadata import (
    PREPARED_COLUMNS,
    THESIS_SOURCE_COLUMNS,
    ThesisSource,
    _crossref_record,
    _datacite_record,
    match_thesis_metadata,
    normalize_publication_title,
    prepared_thesis_metadata_path,
    repository_key,
    source_doi_hint,
)
from src.unabbreviate_institutions import unabbreviate_institutions


DATACITE_URL = "https://api.datacite.org/dois"
CROSSREF_URL = "https://api.crossref.org/works"
CONTACT_FILE = Path("contact_email.txt")
RETRY_ATTEMPTS = 5


class MetadataRequestError(RuntimeError):
    """The provider lookup could not be completed."""


class PacedAdapter(HTTPAdapter):
    """Space network requests, including retries, for a single provider."""

    def __init__(self, interval):
        super().__init__()
        self.interval = interval
        self.next_request = 0

    def send(self, request, **kwargs):
        delay = self.next_request - monotonic()
        if delay > 0:
            sleep(delay)
        self.next_request = monotonic() + self.interval
        return super().send(request, **kwargs)


def datacite_page(payload):
    records = payload["data"]
    links = payload["links"]
    if not isinstance(records, list) or not isinstance(links, dict):
        raise ValueError("Invalid DataCite page")
    return records, links.get("next")


def crossref_page(payload):
    message = payload["message"]
    records = message["items"]
    if not isinstance(records, list):
        raise ValueError("Invalid Crossref page")
    return records, message.get("next-cursor")


def metadata_session(provider, email):
    is_datacite = provider == "DataCite"
    parse_page = datacite_page if is_datacite else crossref_page

    def valid_page(response):
        try:
            parse_page(response.json())
        except (KeyError, TypeError, ValueError):
            return False
        return True

    cache_name = f"{provider.lower()}_cache"
    cache_exists = Path(f"{cache_name}.sqlite").is_file()
    session = CachedSession(
        cache_name,
        backend="sqlite",
        expire_after=NEVER_EXPIRE,
        ignored_parameters=["mailto", "User-Agent"],
        filter_fn=valid_page,
    )
    interval = (0.35 if email else 0.7) if is_datacite else (0.4 if email else 1.1)
    session.mount("https://", PacedAdapter(interval))
    session.headers["User-Agent"] = (
        f"PhDSupervisorMetadata/1.0 (mailto:{email})" if email else "PhDSupervisorMetadata/1.0"
    )
    if email and not is_datacite:
        session.params["mailto"] = email
    cache_path = Path(session.cache.db_path)
    action = "reusing existing" if cache_exists else "created new"
    print(f"{provider} cache: {action} local database at {cache_path}.")
    print(
        f"  Cached responses: {session.cache.count():,} | "
        f"Database size: {cache_path.stat().st_size / (1024 ** 2):.2f} MiB | Expiry: never",
        flush=True,
    )
    return session


def request_page(session, provider, url, params, parse_page):
    """Retry temporary failures on the same request and fail if attempts run out."""
    for attempt in range(RETRY_ATTEMPTS):
        retry_after = None
        try:
            response = session.get(url, params=params, timeout=(10, 90))
            if response.status_code == 200:
                return parse_page(response.json())
            error = f"HTTP {response.status_code}"
            datacite_timeout = (
                provider == "DataCite" and response.status_code == 400
                and "read timeout reached" in response.text.lower()
            )
            if datacite_timeout:
                # Large DataCite pages can time out while the server reads records.
                params["page[size]"] = 25
            elif response.status_code not in {408, 429} and response.status_code < 500:
                raise MetadataRequestError(f"{provider} lookup failed with {error}")
            retry_after = response.headers.get("Retry-After")
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            error = type(exc).__name__
        if attempt + 1 == RETRY_ATTEMPTS:
            raise MetadataRequestError(f"{provider} lookup is still pending after {RETRY_ATTEMPTS} attempts ({error})")
        delay = 2 ** attempt
        if retry_after:
            try:
                delay = max(delay, Retry().parse_retry_after(retry_after))
            except InvalidHeader:
                pass
        tqdm.write(f"{provider} {error}. Retrying the same request in {delay:g}s.", file=sys.stdout)
        sys.stdout.flush()
        sleep(delay)


def datacite_batches(sources):
    by_year = defaultdict(list)
    for source in sources:
        by_year[source.year].append(source)
    for year, rows in sorted(by_year.items()):
        batch, terms = [], []
        for source in rows:
            phrase = " ".join(source.title.replace('"', " ").replace("\\", " ").split())
            clause = f'titles.title:"{phrase}"'
            doi = source_doi_hint(source.identifier)
            source_terms = [clause, f'doi:"{doi}"'] if doi else [clause]
            if batch and (len(batch) == 20 or len(urlencode({"query": " OR ".join(terms + source_terms)})) > 4000):
                yield year, batch, terms
                batch, terms = [], []
            batch.append(source)
            terms.extend(source_terms)
        if batch:
            yield year, batch, terms


def datacite_records(session, year, terms):
    params = {
        "query": f"publicationYear:[{year - 1} TO {year + 1}] AND ({' OR '.join(dict.fromkeys(terms))})",
        "page[size]": 100,
        "page[cursor]": "1",
        "disable-facets": "true",
    }
    seen_cursors = {"1"}
    while True:
        records, next_link = request_page(session, "DataCite", DATACITE_URL, params, datacite_page)
        for record in records:
            if isinstance(record, dict) and isinstance(record.get("attributes"), dict):
                yield record["attributes"]
        if not next_link:
            return
        cursor = parse_qs(urlsplit(next_link).query).get("page[cursor]", [None])[0]
        if not cursor or cursor in seen_cursors:
            raise MetadataRequestError("DataCite returned an invalid pagination cursor")
        seen_cursors.add(cursor)
        params["page[cursor]"] = cursor


def crossref_records(session, year, date_field):
    page_size = 500
    params = {
        "filter": f"type:dissertation,from-{date_field}-date:{year}-01-01,until-{date_field}-date:{year}-12-31",
        "rows": page_size,
        "cursor": "*",
    }
    seen_cursors = {"*"}
    while True:
        records, cursor = request_page(session, "Crossref", CROSSREF_URL, params, crossref_page)
        yield from records
        if len(records) < page_size:
            return
        if not cursor or cursor in seen_cursors:
            raise MetadataRequestError("Crossref returned an invalid pagination cursor")
        seen_cursors.add(cursor)
        params["cursor"] = cursor


def match_metadata(records, sources, provider, parse_record, *, fallback_from=None):
    by_title = defaultdict(list)
    for source in sources:
        by_title[normalize_publication_title(source.title)].append(source)

    provider_path = f"{fallback_from} -> {provider} (no verified match)" if fallback_from else provider
    matches = {}
    for record in records:
        fields = parse_record(record) if isinstance(record, dict) else None
        if not fields:
            continue
        titles = {normalize_publication_title(title) for title in fields[3]}
        for title in sorted(titles):
            for source in by_title.get(title, ()):
                match = match_thesis_metadata(source, fields)
                if match:
                    metadata, match_fields = match
                    doi_hint = source_doi_hint(source.identifier)
                    query_fields = "title+year"
                    if doi_hint:
                        query_fields += "+doi"
                    if fallback_from:
                        query_fields += " -> year"
                    matches[(source.key, metadata.doi)] = {
                        "integer_id": source.integer_id,
                        "title": source.title,
                        "year": source.year,
                        "doi_hint": doi_hint,
                        "source_key": source.key,
                        "provider": provider,
                        **asdict(metadata),
                        "query_fields": query_fields,
                        "match_fields": "+".join(match_fields),
                        "provider_path": provider_path,
                    }
    return list(matches.values())


def batch_progress(provider, total):
    return tqdm(
        total=total,
        file=sys.stdout,
        dynamic_ncols=True,
        miniters=1,
        desc=provider,
        unit="batch",
        disable=total == 0,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} batches{postfix} [{elapsed}<{remaining}, {rate_fmt}]",
    )


def prepare_metadata(sources, datacite, crossref):
    matches = {}
    batches = list(datacite_batches(sources))
    interactive = sys.stdout.isatty()
    with batch_progress("DataCite", len(batches)) as progress:
        for index, (year, batch, terms) in enumerate(batches, start=1):
            details = f"year={year}"
            progress.set_postfix_str(f"{details}, verified records={len(matches):,}", refresh=interactive or index == 1)
            batch_matches = match_metadata(
                datacite_records(datacite, year, terms), batch, "DataCite", _datacite_record,
            )
            matches.update(((row["source_key"], row["doi"]), row) for row in batch_matches)
            progress.set_postfix_str(f"{details}, verified records={len(matches):,}", refresh=False)
            progress.update()

    matched = {key for key, _ in matches}
    by_year = defaultdict(list)
    for source in sources:
        if source.key not in matched:
            for year in range(max(1, source.year - 1), min(9999, source.year + 1) + 1):
                by_year[year].append(source)
    # Crossref records can carry different approval, publication, and issue dates.
    date_fields = ("approved", "pub", "issued")
    with batch_progress("Crossref", len(by_year) * len(date_fields)) as progress:
        for year, batch in sorted(by_year.items()):
            for field in date_fields:
                details = f"year={year}, date={field}"
                progress.set_postfix_str(
                    f"{details}, verified records={len(matches):,}", refresh=interactive or progress.n == 0,
                )
                batch_matches = match_metadata(
                    crossref_records(crossref, year, field), batch, "Crossref", _crossref_record, fallback_from="DataCite",
                )
                matches.update(((row["source_key"], row["doi"]), row) for row in batch_matches)
                progress.set_postfix_str(f"{details}, verified records={len(matches):,}", refresh=False)
                progress.update()
    return matches.values()


def write_prepared_metadata(output, matches):
    fields = [column.split(":", 1)[1] for column in PREPARED_COLUMNS]
    with NamedTemporaryFile(
        dir=output.parent, delete=False, encoding="utf-8", newline="", mode="w", suffix=".partial.csv"
    ) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file)
            writer.writerow(PREPARED_COLUMNS)
            writer.writerows([match[field] for field in fields] for match in matches)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    config = read_config(environ.get("OPENALEX_DATASET_CONFIG", "dataset_config.yaml"))
    source_path = config["dataset_path"]
    output = prepared_thesis_metadata_path(source_path)
    data = load_dataset({
        **config, "use_sample_for_gold_standard": False, "domain": None, "nrows": None, "chunk": None,
    })
    data = unabbreviate_institutions(data, "institution").loc[:, list(THESIS_SOURCE_COLUMNS)].drop_duplicates()
    sources = []
    for row in data.to_dict("records"):
        source = ThesisSource.from_row(row)
        if (
            source.year is not None and normalize_publication_title(source.title)
            and (repository_key(source.identifier) or source_doi_hint(source.identifier))
        ):
            sources.append(source)

    email = CONTACT_FILE.read_text(encoding="utf-8-sig").strip() if CONTACT_FILE.is_file() else ""
    print(
        "\n+--------------------------------------+\n"
        "| Starting thesis metadata preparation |\n"
        "+--------------------------------------+"
    )
    print(f"Using the full dataset at {source_path} with {len(sources):,} eligible theses.")
    print(f"Writing verified metadata to {output}.")
    print("Using DataCite identified access and the Crossref polite pool." if email else "Using public rate limits.")
    try:
        with (
            metadata_session("DataCite", email) as datacite,
            metadata_session("Crossref", email) as crossref,
        ):
            matches = prepare_metadata(sources, datacite, crossref)
            write_prepared_metadata(output, matches)
    except MetadataRequestError as exc:
        raise SystemExit(f"Preparation stopped before writing output. {exc}") from None
    print(f"Wrote {len(matches):,} verified metadata records to {output}")


if __name__ == "__main__":
    main()
