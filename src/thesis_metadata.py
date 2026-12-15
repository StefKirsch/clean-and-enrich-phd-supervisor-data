"""Validate thesis metadata and read the prepared records used in matching."""

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.clean_names_helpers import name_sanity_check


@dataclass(frozen=True)
class ThesisMetadata:
    doi: str
    creator: str
    orcid: str | None
    is_dissertation: bool = True


THESIS_SOURCE_COLUMNS = ("integer_id", "thesis_identifier", "phd_name", "title", "year", "institution")
_PREPARED_RECORD_COLUMNS = (
    "out:doi", "out:creator", "out:orcid", "out:is_dissertation",
    "meta:source_key", "meta:provider",
)
REQUIRED_PREPARED_COLUMNS = ("in:integer_id", *_PREPARED_RECORD_COLUMNS)
PREPARED_COLUMNS = (
    "in:integer_id", "in:title", "in:year", "in:doi_hint",
    *_PREPARED_RECORD_COLUMNS,
    "meta:query_fields", "meta:match_fields", "meta:provider_path",
)


def thesis_year(value):
    try:
        year = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(year) if year.is_integer() and 1 <= year <= 9999 else None


@dataclass(frozen=True)
class ThesisSource:
    integer_id: str
    identifier: str
    name: str
    title: str
    year: int | None
    institution: str

    @classmethod
    def from_row(cls, row):
        def source_text(column):
            value = row[column]
            return value.strip() if isinstance(value, str) else ""

        return cls(
            str(row["integer_id"]),
            source_text("thesis_identifier"),
            source_text("phd_name"),
            source_text("title"),
            thesis_year(row["year"]),
            source_text("institution"),
        )

    @property
    def key(self):
        fields = (self.integer_id, self.identifier, self.name, self.title, self.year, self.institution)
        return sha256(json.dumps(fields).encode("utf-8")).hexdigest()


def prepared_thesis_metadata_path(source_csv):
    return Path(source_csv).with_name("prep_thesis_metadata_datacite_crossref.csv")


def read_prepared_thesis_metadata(path):
    """Load verified records indexed by the source fields used to match them."""
    metadata = {}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or ())
        columns = {column.split(":", 1)[1]: column for column in REQUIRED_PREPARED_COLUMNS}
        if not set(columns.values()) <= fieldnames:
            if not columns.keys() <= fieldnames:
                raise ValueError(f"Missing columns in prepared thesis metadata file {path}")
            columns = {field: field for field in columns}
        for line, row in enumerate(reader, start=2):
            source_key = row[columns["source_key"]]
            doi = doi_key(row[columns["doi"]])
            creator = (row[columns["creator"]] or "").strip()
            raw_orcid = row[columns["orcid"]]
            orcid = orcid_key(raw_orcid)
            thesis_type = row[columns["is_dissertation"]]
            if (
                not doi or not creator or not re.fullmatch(r"[a-f0-9]{64}", source_key or "")
                or thesis_type not in {"True", "False"} or (raw_orcid and not orcid)
            ):
                raise ValueError(f"Invalid prepared thesis metadata in {path} at line {line}")
            record = ThesisMetadata(doi, creator, orcid, thesis_type == "True")
            metadata.setdefault(source_key, []).append(record)
    return metadata


def load_extraction_thesis_metadata(path):
    """Read the selected file or ask before starting an extraction without it."""
    if path.is_file():
        metadata = read_prepared_thesis_metadata(path)
        print(f"Using prepared thesis metadata from {path}")
        return metadata

    print(f"No prepared thesis metadata file found at {path}")
    try:
        answer = input("Continue without prepared thesis metadata? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in {"y", "yes"}:
        raise SystemExit("Extraction cancelled. Run Prepare_Metadata_from_API.py to create the file.")
    return {}


def normalize_publication_title(title: str) -> str:
    """Fold HTML entities, case, accents, punctuation and whitespace for equality."""
    if not isinstance(title, str):
        return ""
    folded = unicodedata.normalize("NFKD", unescape(title).casefold())
    return " ".join("".join(
        character if character.isalnum() else " "
        for character in folded if not unicodedata.combining(character)
    ).split())


def doi_key(value):
    if not isinstance(value, str):
        return None
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", value.strip(), flags=re.I)
    match = re.fullmatch(r"10\.\d{4,}/[^\s?#]+", unquote(value), re.I)
    return match[0].lower() if match else None


def orcid_key(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])", value.strip())
    return match[1] if match else None


def repository_key(value):
    if not isinstance(value, str):
        return None
    try:
        parts = urlsplit(value.strip())
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    location = unquote(parts.path).rstrip("/")
    if parts.hostname == "hdl.handle.net":
        return "hdl:" + location.lstrip("/")
    if "/handle/" in location:
        return "hdl:" + location.split("/handle/", 1)[1]
    return parts.hostname + location


def source_doi_hint(identifier):
    direct = doi_key(identifier)
    if direct:
        return direct
    key = repository_key(identifier)
    if key:
        delft = re.fullmatch(
            r"resolver\.tudelft\.nl/uuid:([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})",
            key, re.I,
        )
        if delft:
            return f"10.4233/uuid:{delft[1].lower()}"
    return None


def _object(value):
    return value if isinstance(value, dict) else {}


def _objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _organization_names(publisher, affiliations):
    """Read organization names from both plain strings and structured metadata."""
    affiliations = affiliations if isinstance(affiliations, list) else [affiliations]
    names = []
    for item in [publisher, *affiliations]:
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name.strip():
            names.append(name)
    return names


def _datacite_record(record):
    types = _object(record.get("types"))
    resource_type = " ".join(str(types.get(key, "")) for key in ("resourceType", "resourceTypeGeneral"))
    thesis_type = bool(re.search(r"\b(?:dissertation|doctoral|ph\.?d\.?)\b", resource_type, re.I))
    urls = [
        record.get("url"), *(item.get("alternateIdentifier") for item in _objects(record.get("alternateIdentifiers")))
    ]
    creators = [
        item for item in _objects(record.get("creators"))
        if item.get("name") and item.get("nameType") != "Organizational"
    ]
    if len(creators) != 1:
        return None
    creator = creators[0]
    orcids = {
        orcid_key(item.get("nameIdentifier"))
        for item in _objects(creator.get("nameIdentifiers"))
        if str(item.get("nameIdentifierScheme", "")).upper() == "ORCID"
    } - {None}
    if len(orcids) > 1:
        return None
    return (
        doi_key(record.get("doi")), creator.get("name"), next(iter(orcids), None),
        [item.get("title") for item in _objects(record.get("titles"))],
        record.get("publicationYear"), thesis_type, urls,
        _organization_names(record.get("publisher"), creator.get("affiliation")),
    )


def _crossref_record(record):
    authors = [
        author for author in _objects(record.get("author"))
        if author.get("given") or author.get("family") or author.get("name")
    ]
    if len(authors) != 1:
        return None
    author = authors[0]
    creator = " ".join(str(author.get(part) or "") for part in ("given", "family")).strip()
    titles = record.get("title")
    titles = titles if isinstance(titles, list) else []
    subtitles = record.get("subtitle")
    if titles and isinstance(subtitles, list) and subtitles:
        titles = [*titles, f"{titles[0]} {subtitles[0]}"]
    date = _object(record.get("approved") or record.get("published") or record.get("issued"))
    parts = date.get("date-parts")
    first_date = parts[0] if isinstance(parts, list) and parts else None
    published_year = first_date[0] if isinstance(first_date, list) and first_date else None
    primary_resource = _object(_object(record.get("resource")).get("primary"))
    return (
        doi_key(record.get("DOI")), creator, orcid_key(author.get("ORCID")),
        titles, published_year,
        record.get("type") == "dissertation",
        [record.get("URL"), primary_resource.get("URL")],
        _organization_names(record.get("publisher"), record.get("institution")),
    )


def validate_thesis_metadata(source, fields):
    """Tie a provider record to a source thesis using title, year, and identity evidence."""
    match = match_thesis_metadata(source, fields)
    return match[0] if match else None


def match_thesis_metadata(source, fields):
    """Return verified metadata and the source fields that supported the match."""
    doi, creator, orcid, titles, published, is_thesis, urls, institutions = fields
    year = thesis_year(published)
    if (
        not doi or not isinstance(creator, str) or not creator.strip()
        or year is None or source.year is None or abs(year - source.year) > 1
        or normalize_publication_title(source.title) not in map(normalize_publication_title, titles)
        or (source.name and not name_sanity_check(source.name, creator))
    ):
        return None
    identifier = repository_key(source.identifier)
    institution = normalize_publication_title(source.institution)
    if doi == source_doi_hint(source.identifier):
        identity_field = "doi"
    elif identifier and identifier in map(repository_key, urls):
        identity_field = "repository_url"
    elif (
        is_thesis and source.name and institution
        and institution in map(normalize_publication_title, institutions)
    ):
        identity_field = "institution"
    else:
        return None

    match_fields = ["title", "year"]
    if source.name:
        match_fields.append("author_name")
    match_fields.append(identity_field)
    return ThesisMetadata(doi, creator.strip(), orcid, is_thesis), match_fields
