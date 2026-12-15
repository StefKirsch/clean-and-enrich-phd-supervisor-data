import logging
import re
from contextvars import ContextVar
from datetime import datetime
from logging.handlers import RotatingFileHandler
from os import getpid, path, makedirs
from time import monotonic

from nameparser import HumanName
from pyalex import Authors, Works, config
import pandas as pd
import numpy as np
import requests
from requests.exceptions import RequestException
from sentence_transformers import util

from src.api_cache_helpers import OpenAlexDailyLimitError
from src.io_helpers import fetch_supervisors_from_pilot_dataset, remove_illegal_title_characters
from src.clean_names_helpers import (
    first_token_of_given, format_name_to_firstname_lastname, given_name_initials,
    is_compact_given_initials, name_sanity_check,
)
from src.thesis_metadata import (
    ThesisMetadata, doi_key, normalize_publication_title, orcid_key, source_doi_hint, thesis_year,
)
from src.dataset_config_helpers import validate_contributor_search_limit


_RUN_ID = f"{datetime.now():%Y%m%d-%H%M%S}-pid{getpid()}"
_CURRENT_RECORD = ContextVar(
    "openalex_record",
    default={
        "completed_rows": "-",
        "row_number": "-",
        "total_rows": "-",
        "record_id": "-",
    },
)


class _ExtractionContextFilter(logging.Filter):
    """Add shared correlation fields to every technical and progress entry."""

    def filter(self, record):
        record_context = _CURRENT_RECORD.get()
        record.run_id = _RUN_ID
        record.completed_rows = record_context["completed_rows"]
        record.row_number = record_context["row_number"]
        record.total_rows = record_context["total_rows"]
        record.record_id = record_context["record_id"]
        return True


class _NonTechnicalContentFilter(logging.Filter):
    """Keep domain-level search and matching content out of technical noise."""

    _TECHNICAL_MESSAGE_PREFIXES = (
        "ROW START:",
        "ROW END:",
        "ROW NETWORK ERROR:",
    )

    def filter(self, record):
        return not record.getMessage().startswith(
            self._TECHNICAL_MESSAGE_PREFIXES
        )


class AuthorRelations:
    # Class attribute shared by all instances
    # Can be overwritten at the class level to change the default for all (upcoming) instances in scope
    # Keys: supervisor name 
    # Values: supervisor OpenAlex ID
    supervisors_in_pilot_dataset = dict()
    _technical_log_handler = None
    _nontechnical_log_handler = None
    _run_started_logged = False
    
    def __init__(
        self,
        integer_id,
        phd_name,
        title,
        year,
        institution,
        contributors,
        model,
        years_tolerance=0,
        thesis_identifier=None,
        min_rank_contrib=None,
        thesis_metadata=(),
    ):
        self.integer_id = integer_id
        self.thesis_identifier = thesis_identifier
        self.thesis_metadata = thesis_metadata
        self.phd_name = phd_name if isinstance(phd_name, str) else ""
        self.n_name_search_matches = None # Number of matches for the PhD candidate's name between NARCIS and OpenAlex
        self.title = title # title of the thesis as it appears in Narcis
        self.title_open_alex = None # candidate work titles in the target years, ordered by similarity
        self.title_similarities = None # similarities between Narcis title and fuzzily matched OpenAlex titles
        self.max_title_similarity = None # highest similarity between Narcis title and fuzzily matched OpenAlex titles
        self.n_close_matches = None # number of fuzzily matched OpenAlex titles
        self.exact_match = None # True if we have an exact match between Narcis title and OpenAlex title
        self.near_exact_match = None # # True if we have an very good match between Narcis title and OpenAlex title
        self.affiliation_match = None # True if we have a match between Narcis institution and OpenAlex institution
        self.phd_match_score = None # match score for the PhD candidate
        self.thesis_id = None # OpenAlex ID of the thesis
        self.year = thesis_year(year)
        self.institution = institution
        self.phd_publications = [] # OpenAlex data for the works of the author with the OpenAlex ID we identified for the PhD candidate
        # Retain source ranks; plain name lists remain supported for direct callers.
        self.contributors = []
        for index, contributor in enumerate(contributors, start=1):
            rank, name = (index, contributor) if isinstance(contributor, str) else contributor
            if isinstance(name, str) and name.strip():
                self.contributors.append((rank, name))
        self.min_rank_contrib = validate_contributor_search_limit(min_rank_contrib)
        self.years_tolerance = years_tolerance
        self.phd_candidate = None
        self.phd_match_by = None
        self.phd_decision_reason = None
        self.phd_thesis_author_id = None
        self.verified_thesis_doi = None
        self.allow_contributor_search = True
        self.potential_supervisors = []
        self.deduplication_score = 0
        self.processing_error = None
        self.progress_step = 0
        self.current_progress_event = None
        self.active_contributor_name = None
        self.active_contributor_rank = None
        
        # NLP model
        self.model = model
        # Cutoff for considering a title match to be close enough to count as a 'close match'
        self.similarity_cutoff = 0.7
        
        # Define how long before and after the graduation date works can be written to be considered 
        # for the fuzzy title matching to match PhDs
        # The first entry is the years we consider before the graduation date, 
        # the second one is the years after
        # Note: With float("inf") as the first value, we consider all publications that were written 
        # before the graduation
        self.years_offset_phd_matching = [float("inf"), 1]
        
        # Define target years as a property of the object
        self.affiliation_target_years = self.calculate_affiliation_target_years()
        
        # Minimum number of shared publications required for a contributor match 
        self.n_shared_pubs_min = 1
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.progress_logger = logging.getLogger("extraction.progress")
        self.setup_logging()

    def calculate_affiliation_target_years(self):
        """
        Calculates the target years based on the years_tolerance.
        If years_tolerance is negative, includes years before self.year.
        If years_tolerance is positive, includes years after self.year.
        """
        if self.year is None:
            return set()
        if self.years_tolerance == 0:
            return [self.year]
        elif self.years_tolerance > 0:
            return set(range(self.year, self.year + self.years_tolerance + 1))
        else:  # years_tolerance < 0
            return set(range(self.year + self.years_tolerance, self.year + 1))
        
    def setup_logging(self):
        technical_formatter = logging.Formatter(
            "%(asctime)s - run=%(run_id)s - "
            "progress=%(completed_rows)s/%(total_rows)s - "
            "active_row=%(row_number)s/%(total_rows)s - id=%(record_id)s - "
            "%(name)s - %(levelname)s - %(message)s"
        )
        # This is the original author-relations log format. The handler below
        # receives only the semantic search and matching trace, while request,
        # retry, timing, and correlation diagnostics stay in extraction.log.
        nontechnical_formatter = logging.Formatter(
            "%(asctime)s - %(message)s"
        )
        context_filter = _ExtractionContextFilter()

        if self.__class__._technical_log_handler is None:
            technical_handler = RotatingFileHandler(
                "extraction.log",
                maxBytes=20 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            technical_handler.setFormatter(technical_formatter)
            technical_handler.addFilter(context_filter)
            technical_handler._author_relations_handler = True
            self.__class__._technical_log_handler = technical_handler

            nontechnical_handler = RotatingFileHandler(
                "author_relations.log",
                maxBytes=20 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            nontechnical_handler.setLevel(logging.DEBUG)
            nontechnical_handler.setFormatter(nontechnical_formatter)
            nontechnical_handler.addFilter(_NonTechnicalContentFilter())
            nontechnical_handler._author_relations_content_handler = True
            self.__class__._nontechnical_log_handler = nontechnical_handler

            # Start each run in clean active files while preserving previous
            # runs in the normal numbered rotation backups. This also moves
            # the legacy technical author_relations.log out of the active
            # human-readable file on the first run after the rename.
            for handler in (technical_handler, nontechnical_handler):
                if path.exists(handler.baseFilename) and path.getsize(handler.baseFilename):
                    handler.doRollover()
        else:
            technical_handler = self.__class__._technical_log_handler
            nontechnical_handler = self.__class__._nontechnical_log_handler

        technical_handler.setLevel(logging.DEBUG)
        nontechnical_handler.setLevel(logging.DEBUG)

        def apply_logger_file_policy(
            name,
            *,
            file_handler=None,
            level=None,
            enabled=True,
            propagate=False,
        ):
            logger = logging.getLogger(name)

            logger.propagate = propagate
            logger.disabled = not enabled

            if not enabled:
                return logger

            if level is not None:
                logger.setLevel(level)

            if file_handler is not None and file_handler not in logger.handlers:
                logger.addHandler(file_handler)

            return logger

        # Custom logger with matching diagnostics
        self.logger = apply_logger_file_policy(
            __name__,
            level=logging.DEBUG,
            file_handler=technical_handler,
        )
        if nontechnical_handler not in self.logger.handlers:
            self.logger.addHandler(nontechnical_handler)

        # PyAlex messages (if any)
        apply_logger_file_policy(
            "pyalex",
            level=logging.DEBUG,
            file_handler=technical_handler,
        )

        # urllib3 retry diagnostics
        apply_logger_file_policy(
            "urllib3.util.retry",
            level=logging.DEBUG,
            file_handler=technical_handler,
        )

        # Timed start/end/failure messages for each OpenAlex request.
        apply_logger_file_policy(
            "openalex.http",
            level=logging.INFO,
            file_handler=technical_handler,
        )

        # Synthetic progress/correlation messages are technical diagnostics.
        self.progress_logger = apply_logger_file_policy(
            "extraction.progress",
            level=logging.INFO,
            file_handler=technical_handler,
        )

        # Suppress normal successful HTTP request chatter.
        apply_logger_file_policy(
            "urllib3.connectionpool",
            enabled=False,
        )

        if not self.__class__._run_started_logged:
            self.progress_logger.info(
                "step=-- | RUN START | Detailed diagnostics: extraction.log; "
                "match entries using run, active row, id, and step."
            )
            self.__class__._run_started_logged = True

    def log_progress(self, event, message):
        """Write one correlated, human-readable step to both log files."""
        self.progress_step += 1
        self.current_progress_event = event
        self.progress_logger.info(
            "step=%02d | %s | %s",
            self.progress_step,
            event,
            message,
        )

    def search_phd_candidate(self):
        """Resolve author profiles using name search, thesis evidence and autocomplete."""
        if self.year is None:
            self.phd_decision_reason = "Missing or invalid thesis year"
            self.allow_contributor_search = False
            self.log_progress("PHD SEARCH SKIPPED", self.phd_decision_reason)
            return None

        self.logger.info("Searching for PhD candidate: %s", self.phd_name)
        candidates = (
            Authors().search(self.phd_name).get(page=1, per_page=10)[:10]
            if self.phd_name.strip() else []
        )
        self.n_name_search_matches = len(candidates)

        # A regular search must pass the primary-name check before fetching works.
        evaluated = {}
        for candidate in candidates:
            name = candidate.get("display_name")
            identity = _openalex_author_id(candidate.get("id"))
            if not identity or not name or not name_sanity_check(self.phd_name, name):
                continue
            if identity not in evaluated:
                evaluated[identity] = self._evaluate_phd(
                    candidate, get_authored_works(candidate["id"], name)
                )
        baseline = max(evaluated.values(), key=_phd_score_order, default=None)
        self.allow_contributor_search = bool(baseline and baseline["score"] > 0)

        hinted_doi = source_doi_hint(self.thesis_identifier)
        direct = [record for record in self.thesis_metadata if record.doi == hinted_doi]
        if not direct and hinted_doi and self.phd_name.strip():
            direct = [ThesisMetadata(hinted_doi, self.phd_name.strip(), None)]
        anchor, conflicted = self._resolve_thesis_author(direct)
        if not (anchor or conflicted or (baseline and baseline["lexical"] and baseline["affiliation"])):
            candidates_by_title = (record for record in self.thesis_metadata if record.doi != hinted_doi)
            anchor, conflicted = self._resolve_thesis_author(candidates_by_title)
        if anchor:
            profile, work, metadata_record, thesis_author_id = anchor
            identity = _openalex_author_id(profile["id"])
            existing = evaluated.get(identity)
            works = existing["works"] if existing is not None else _authored_works_frame(
                [], profile["id"], profile["display_name"],
            )
            if work is not None:
                work_id = _openalex_work_id(work["id"])
                if not works["work_id"].map(_openalex_work_id).eq(work_id).any():
                    thesis_work = _authored_works_frame([work], profile["id"], profile["display_name"])
                    thesis_work["retrieval_order"] = len(works)
                    works = pd.concat([works, thesis_work], ignore_index=True)
                self.thesis_id = work["id"]
                self.phd_thesis_author_id = thesis_author_id
            self.verified_thesis_doi = metadata_record.doi
            selected = self._evaluate_phd(profile, works)
            method = "repository_doi" if work is not None else "repository_orcid"
            self._record_phd_decision(selected, method, "Thesis metadata and author evidence agree")
            return self.phd_candidate

        selected, method, reason = self._choose_phd_candidate(evaluated, conflicted)
        remaining = 10 - len(evaluated)
        if not method and not conflicted and self.phd_name.strip() and remaining:
            suggested = self._autocomplete_author_profiles(self.phd_name, evaluated)
            extra = {}
            for candidate, initials in suggested[:remaining]:
                identity = _openalex_author_id(candidate["id"])
                extra[identity] = self._evaluate_phd(
                    candidate, get_authored_works(candidate["id"], candidate["display_name"])
                )
                extra[identity]["matching_initials"] = initials
            proposed, new_method, new_reason = self._choose_phd_candidate(
                {**evaluated, **extra}, False, autocomplete=True
            )
            if new_method and _openalex_author_id(proposed["profile"]["id"]) in extra:
                selected, method, reason = proposed, new_method, new_reason
                evaluated.update(extra)
                self.allow_contributor_search = True
                self.logger.info("Autocomplete recovered the PhD profile for %r.", self.phd_name)

        if selected is None:
            self.phd_decision_reason = reason
            return None
        self._record_thesis_work(evaluated.values())
        self._record_phd_decision(selected, method, reason)
        return self.phd_candidate

    def _choose_phd_candidate(self, evaluated, conflicted, *, autocomplete=False):
        baseline = max(evaluated.values(), key=_phd_score_order, default=None)
        if conflicted:
            return baseline, None, "Conflicting thesis authorship"
        if baseline is None:
            return None, None, "No supported author candidate"

        ordered = sorted(evaluated.values(), key=lambda value: value["coauthored_works"], reverse=True)
        leader = ordered[0]
        runner_up_count = ordered[1]["coauthored_works"] if len(ordered) > 1 else 0
        coauthor_match = (
            leader["coauthored_works"] >= 2 and leader["coauthored_works"] - runner_up_count >= 2
        )
        if coauthor_match:
            return leader, "coauthorship", "Distinct dated coauthor works"

        weak = not baseline["near_exact"] and not baseline["affiliation"]
        if baseline["score"] <= 0 or (autocomplete and weak):
            return baseline, None, "No independent confirmation"
        if autocomplete:
            tied = any(
                value is not baseline and _phd_score_order(value) == _phd_score_order(baseline)
                for value in evaluated.values()
            )
            if tied:
                return baseline, None, "Ambiguous title or name evidence"
        else:
            name_conflict = _conflicting_given_names(self.phd_name, baseline["profile"]["display_name"])
            tied = any(
                value is not baseline and value["score"] >= baseline["score"]
                for value in evaluated.values()
            )
            if (weak and tied) or (name_conflict and not baseline["lexical"]):
                return baseline, None, "Ambiguous title or name evidence"
        return baseline, "ranking", "Title or affiliation evidence"

    def _evaluate_phd(self, candidate, works):
        ranked = compute_and_sort_works_by_title_similarities(
            works.copy(), reference_title=self.title, model=self.model,
        )
        target = get_works_in_target_years(ranked, self.year, self.years_offset_phd_matching)
        titles = target["title"].tolist()
        similarities = target["similarity"].tolist()
        max_similarity = max((value for value in similarities if pd.notna(value)), default=0.0)
        close_matches = sum(value >= self.similarity_cutoff for value in similarities)
        affiliation = self.check_affiliation(candidate)
        exact = max_similarity >= 0.99
        near_exact = max_similarity >= 0.9
        title_key = normalize_publication_title(self.title)
        return {
            "profile": candidate, "works": ranked, "titles": titles, "similarities": similarities,
            "max_similarity": max_similarity, "close_matches": close_matches,
            "exact": exact, "near_exact": near_exact, "affiliation": affiliation,
            "lexical": bool(title_key and any(normalize_publication_title(title) == title_key for title in titles)),
            "score": close_matches + 50 * exact + 20 * near_exact + 20 * affiliation,
            "coauthored_works": _count_phd_coauthored_works(
                works, self.phd_name, candidate["id"], self.contributors, self.year, self.title,
            ),
        }

    def _resolve_thesis_author(self, records):
        """Use free singleton lookups to connect a repository creator with a thesis byline."""
        matches = {}
        conflict = False
        for record in records:
            try:
                try:
                    work = Works()[f"https://doi.org/{record.doi}"]
                except RequestException as error:
                    if error.response is None or error.response.status_code != 404:
                        raise
                    work = None
                if work is None:
                    if record.is_dissertation and record.orcid:
                        profile = Authors()[f"https://orcid.org/{record.orcid}"]
                        name = profile.get("display_name")
                        if (
                            _openalex_author_id(profile.get("id"))
                            and orcid_key(profile.get("orcid")) == record.orcid
                            and name and name_sanity_check(record.creator, name)
                            and not _conflicting_given_names(record.creator, name)
                        ):
                            matches[record.doi] = (profile, None, record, None)
                    continue
                if not _matches_thesis_work(work, self.title, self.year) or doi_key(work.get("doi")) != record.doi:
                    continue
                byline = _thesis_bylines(work, record.creator)
                if len(byline) != 1:
                    conflict |= len(byline) > 1
                    continue
                authorship = byline[0]
                author_id = _openalex_author_id(authorship["author"].get("id"))
                # A conflicting printed ORCID is stronger evidence than the profile stub.
                reported_orcid = orcid_key(authorship.get("raw_orcid"))
                if record.orcid and reported_orcid and reported_orcid != record.orcid:
                    conflict = True
                    continue
                profile = Authors()[author_id]
                canonical_id = _openalex_author_id(profile.get("id"))
                if not canonical_id:
                    continue
                if record.orcid:
                    by_orcid = Authors()[f"https://orcid.org/{record.orcid}"]
                    if _openalex_author_id(by_orcid.get("id")) != canonical_id:
                        conflict = True
                        continue
                elif _conflicting_given_names(record.creator, _authorship_name(authorship)):
                    conflict = True
                    continue
            except (RequestException, ValueError) as error:
                self.logger.warning("Optional OpenAlex thesis lookup did not complete: %s", type(error).__name__)
                continue
            matches[record.doi] = (profile, work, record, authorship["author"]["id"])

        if conflict or len(matches) > 1:
            return None, True
        return next(iter(matches.values()), None), False

    def _record_phd_decision(self, selected, method, reason):
        self.phd_candidate = selected["profile"]
        self.phd_publications = selected["works"]
        self.title_open_alex = selected["titles"]
        self.title_similarities = selected["similarities"]
        self.max_title_similarity = selected["max_similarity"]
        self.n_close_matches = selected["close_matches"]
        self.exact_match = selected["exact"]
        self.near_exact_match = selected["near_exact"]
        self.affiliation_match = selected["affiliation"]
        self.phd_match_score = selected["score"]
        self.phd_match_by = method
        self.phd_decision_reason = reason
        self.logger.info("PhD candidate %s: %s (%s)", self.phd_candidate["id"], reason, method or "unconfirmed")

    def _record_thesis_work(self, candidates):
        # Preserve the index's byline even when another profile wins identity matching.
        matches = {}
        for candidate in candidates:
            for work in candidate["works"].to_dict("records"):
                if not _matches_thesis_work(work, self.title, self.year):
                    continue
                bylines = _thesis_bylines(work, self.phd_name)
                if len(bylines) == 1:
                    work_id = work["work_id"]
                    matches[_openalex_work_id(work_id)] = (work_id, bylines[0]["author"]["id"])
        if len(matches) == 1:
            self.thesis_id, self.phd_thesis_author_id = next(iter(matches.values()))

    def check_affiliation(self, candidate):
        """
        Compare the affiliation of an candidate to `self.institution` in the target years.
        Return True if it matches and False otherwise.
        """
        affiliations = candidate.get('affiliations', [])
        match_found = False

        self.logger.debug(f"Target Institution: '{self.institution}', Target Years: {self.affiliation_target_years}")

        for affiliation in affiliations:
            institution_name = affiliation['institution']['display_name']
            years = affiliation.get('years', [])
            is_match = (self.institution == institution_name) and any(year in self.affiliation_target_years for year in years)
            self.logger.debug(
                f"Checking affiliation: Candidate Institution '{institution_name}', Years: {years} - "
                f"Match Found: {'Yes' if is_match else 'No'}"
            )
            if is_match:
                match_found = True
                break  # Stop checking after a match is found

        if not match_found:
            self.logger.debug("No affiliation match found for this candidate.")

        return match_found

    def get_candidate_affiliations(self, candidate, in_target_years=True, must_be_dutch = False):
        """
        Returns a set of institution names that the candidate was affiliated with.

        Parameters:
            candidate (dict): The candidate author object containing affiliation data.
            in_target_years (bool): If True, only include affiliations within the target years.
                                    If False, include all affiliations regardless of year.
            must_be_dutch (bool): If True, check if author every worked a t a Dutch institution
                                    and if not, return empty set.

        Returns:
            set: A set of institution names affiliated with the candidate.
        """
        affiliations = candidate.get('affiliations', [])
        institutions = set()
        
        dutch_institution = False
        
        for affiliation in affiliations:
            institution_name = affiliation['institution']['display_name']
            
            # Verify if the institution name is in the Dutch name translation dictionary
            if affiliation['institution']['country_code'] == 'NL':
                dutch_institution = True
            
            affiliation_years = affiliation.get('years', [])
            
            if not in_target_years or set(self.affiliation_target_years).intersection(affiliation_years):
                institutions.add(institution_name)
        
        if not must_be_dutch or dutch_institution:
            self.logger.debug(
                f"Found {len(institutions)} affiliation(s) " 
                f"for candidate '{candidate['display_name']}': {institutions} "
                f"{'in target years around graduation.' if in_target_years else 'in any year.'}"
            )
            
            return institutions
        else:
            self.logger.debug(
                f"'{candidate['display_name']}' has not been affiliated with a Dutch institution. Returning empty set."
            )
            
            return set()
            
    def _init_supervisor_record(self, contributor_name, rank):
        return {
            'contributor_name_narcis': contributor_name,
            'name_matches_open_alex': [],
            'contributor_rank': rank,
            'supervisor': [],
            'supervisor_confirmed': False,
            'same_grad_inst': False,
            'n_shared_inst_grad': 0,
            'is_sup_in_pilot_dataset': False,
            'sup_match_by': '',
            'n_shared_pubs': 0,
            'shared_pubs': [],
            'shared_work_ids': [],
            'is_thesis_coauthor': False,
            'candidate_evidence': [],
            'contributor_lookup_method': 'not_searched',
        }

    def _match_local_coauthor(self, supervisor_data, publication_indexes):
        """Choose the listed name's best supported identity without any requests."""
        candidates = {}
        source_name = supervisor_data['contributor_name_narcis']
        phd_id = _openalex_author_id(self.phd_candidate.get('id'))
        phd_orcid = _orcid_id(self.phd_candidate.get('orcid'))
        for work, author in publication_indexes['qualifying_authorships']:
            name = author.get('display_name')
            if not isinstance(name, str) or not name.strip():
                continue
            author_id = _openalex_author_id(author.get('id'))
            orcid = _orcid_id(author.get('orcid'))
            if (author_id and author_id == phd_id) or (orcid and orcid == phd_orcid):
                continue
            identity = ('author', author_id) if author_id else ('orcid', orcid) if orcid else None
            if identity is None or not name_sanity_check(source_name, name):
                continue
            candidate = candidates.setdefault(identity, {
                'profile': {'id': author.get('id') if author_id else None,
                            'display_name': name, 'orcid': None},
                'works': {},
            })
            if orcid and not candidate['profile']['orcid']:
                candidate['profile']['orcid'] = author['orcid']
            work_key = _openalex_work_id(work['work_id'])
            candidate['works'].setdefault(work_key, work)

        supervisor_data['contributor_lookup_method'] = 'local_coauthor'
        supervisor_data['name_matches_open_alex'] = list(dict.fromkeys(
            candidate['profile']['display_name'] for candidate in candidates.values()
        ))
        if not candidates:
            return
        # Dict insertion order preserves the first matching authorship on ties.
        selected = max(candidates.values(), key=lambda candidate: len(candidate['works']))
        profile = selected['profile']
        works = list(selected['works'].values())
        work_ids = [work['work_id'] for work in works]
        thesis_supported = bool(selected['works'].keys() & publication_indexes['thesis_work_ids'])
        supervisor_data.update({
            'supervisor': [profile],
            'supervisor_confirmed': True,
            'sup_match_by': (
                'Coauthorship on the thesis or a work with its title.' if thesis_supported
                else 'Qualifying shared publication.'
            ),
            'n_shared_pubs': len(work_ids),
            'shared_work_ids': work_ids,
            'shared_pubs': sorted({work['doi'] for work in works
                                   if isinstance(work.get('doi'), str) and work['doi'].strip()}),
            'is_thesis_coauthor': _openalex_work_id(self.thesis_id) in selected['works'],
            'candidate_evidence': [{
                'id': profile['id'], 'name': profile['display_name'],
                'orcid': profile['orcid'],
                'support_reasons': ['publication', 'thesis'] if thesis_supported else ['publication'],
                'qualifying_work_ids': work_ids,
            }],
        })
        
    
    def collect_supervision_metadata(self):
        """
        Based on relationships between `self.phd_candidate` and contributors collect metadata that indicates supervision. 
        
        Search the first 100 OpenAlex contributor-name results for each source
        contributor supplied within the configured rank limit. Retain all profiles
        passing the name sanity check and either the shared-affiliation requirements
        (including the Dutch-affiliation check) or qualifying publication support.
        Publication support requires a distinct, valid work ID, a year from
        graduation - 4 through graduation + 1, and no affiliation. The identified
        thesis and works with its normalized title qualify, including dissertations.
        Other dissertations are excluded.
        Merge identities and shared-publication metadata across retained profiles.
        If none qualify, retain shared-publication evidence from name matches
        without confirming the contributor.
        'name_matches_open_alex' separately records the canonical names of all
        profiles passing the name check, including via an alternative name.
        Shared publications and thesis coauthorship use the authorships already
        returned with the PhD's works; no contributor works queries are needed.
        Later source ranks use only matching coauthor names on qualifying works,
        selecting the identity with most distinct works and first occurrence on ties.
        
        Every contributor yields a results dictionary, even if not confirmed. Unmatched contributors get placeholder values.
        The following metadata will be collected per contributor:
        'contributor_name_narcis': original name used from NARCIS -> str
        'contributor_rank': Rank of contributor based on the order they are mentioned in the dataset -> int
        'supervisor': List of matched OpenAlex candidate records -> list
        'supervisor_confirmed': True if confirmation criteria met -> bool
        'same_grad_inst': True if PhD and any candidate share institution at graduation -> bool
        'n_shared_inst_grad': Number of institutions PhD candidate and contributors share at graduation -> int
        'is_sup_in_pilot_dataset': True if any candidate is in pilot dataset -> bool
        'sup_match_by': Description of matching criterion -> str
        'n_shared_pubs': Number of distinct shared OpenAlex work IDs, including works without DOIs -> int
        'shared_pubs': List of shared nonempty publication DOIs -> list
        'shared_work_ids': List of distinct shared OpenAlex work IDs -> list
        'is_thesis_coauthor': True if any candidate coauthored the thesis -> bool
        'candidate_evidence': Retained profile identities, support reasons and qualifying work IDs -> list
        """
        
        self.potential_supervisors = []
        self.deduplication_score = 0

        # Case 1: PhD candidate not confirmed
        if not self.phd_candidate or not self.phd_match_by:
            self.logger.warning(
                "PhD candidate not confirmed. Cannot find potential supervisors; "
                "recording contributors only with NARCIS data."
            )
            self.log_progress(
                "SUPERVISOR CHECK SKIPPED",
                "The PhD candidate was not confirmed; contributor names were retained.",
            )

            for contributor_rank, contributor_name in self.contributors:
                self.potential_supervisors.append(
                    self._init_supervisor_record(contributor_name, contributor_rank)
                )

            return self.potential_supervisors

        # Get PhD candidate's affiliations at graduation
        phd_affiliations_at_graduation = self.get_candidate_affiliations(
            self.phd_candidate, in_target_years=True
        )
        
        if not phd_affiliations_at_graduation:
            self.logger.warning(
                "PhD candidate has no affiliations in target years. "
                "Checking qualifying shared publications for contributor support."
            )
            self.log_progress(
                "PUBLICATION EVIDENCE ONLY",
                "No affiliation was found around graduation; checking coauthorship "
                "for publication-supported contributors.",
            )

        # Search contributors for every confirmed PhD, including those without affiliations.
        self.logger.debug(
            f"Target Institutions: {phd_affiliations_at_graduation}, "
            f"Target Years: {self.affiliation_target_years}"
        )
        self.logger.info("Searching for potential supervisors among contributors.")

        self.potential_supervisors = []
        publication_indexes = build_publication_indexes(
            self.phd_publications, self.year, self.title, thesis_id=self.thesis_id,
        )
        for contributor_rank, contributor_name in self.contributors:
            self.active_contributor_name = contributor_name
            self.active_contributor_rank = contributor_rank
            self.logger.debug(f"Processing contributor #{contributor_rank}: {contributor_name}")
            self.log_progress(
                "CONTRIBUTOR START",
                f"source rank={contributor_rank} | name={contributor_name!r}",
            )

            supervisor_data = self._init_supervisor_record(contributor_name, contributor_rank)
            if not self.allow_contributor_search or (
                self.min_rank_contrib and contributor_rank > self.min_rank_contrib
            ):
                self._match_local_coauthor(supervisor_data, publication_indexes)
                self.potential_supervisors.append(supervisor_data)
                self.log_progress(
                    'LOCAL CONTRIBUTOR END',
                    f"source rank={contributor_rank} | name={contributor_name!r} | "
                    f"supervisor confirmed={supervisor_data['supervisor_confirmed']}",
                )
                continue

            # Search for contributors in OpenAlex
            supervisor_data['contributor_lookup_method'] = 'author_search'
            self.potential_supervisors.append(supervisor_data)
            openalex_candidates = Authors().search(contributor_name).get(page=1, per_page=100)
            self.logger.debug(
                f"Found {len(openalex_candidates)} OpenAlex candidates for '{contributor_name}'."
            )
            
            self._match_searched_contributor(
                supervisor_data, openalex_candidates, phd_affiliations_at_graduation, publication_indexes
            )
            if not supervisor_data["supervisor_confirmed"]:
                known_ids = {_openalex_author_id(candidate.get("id")) for candidate in openalex_candidates}
                known_ids.add(_openalex_author_id(self.phd_candidate.get("id")))
                suggestions = self._autocomplete_author_profiles(contributor_name, known_ids)
                if suggestions:
                    recovered = supervisor_data.copy()
                    self._match_searched_contributor(
                        recovered, [profile for profile, _ in suggestions],
                        phd_affiliations_at_graduation, publication_indexes,
                        autocomplete_initials={profile["id"]: initials for profile, initials in suggestions},
                    )
                    if recovered["supervisor_confirmed"]:
                        supervisor_data.update(recovered)
                        self.logger.info("Autocomplete recovered a contributor profile for %r.", contributor_name)

            # Logging match or not
            if supervisor_data["supervisor_confirmed"]:
                self.logger.info(
                    f"Contributor '{contributor_name}' matched by {supervisor_data['sup_match_by']}"
                )
            else:
                self.logger.debug(
                    f"Matching criteria not met for '{contributor_name}'."
                )
                
            self.log_progress(
                "CONTRIBUTOR END",
                f"source rank={contributor_rank} | "
                f"name={contributor_name!r} | "
                f"supervisor confirmed={'yes' if supervisor_data['supervisor_confirmed'] else 'no'}",
            )

        self.logger.info(
            f"Processed {len(self.contributors)} contributors; "
            f"{sum(s['contributor_lookup_method'] == 'author_search' for s in self.potential_supervisors)} API-searched; "
            f"{sum(s['contributor_lookup_method'] == 'local_coauthor' for s in self.potential_supervisors)} locally examined; "
            f"{sum(1 for s in self.potential_supervisors if s['supervisor_confirmed'])} confirmed supervisors."
        )
        return self.potential_supervisors

    def _match_searched_contributor(
        self, supervisor_data, openalex_candidates, phd_affiliations_at_graduation, publication_indexes,
        *, autocomplete_initials=None,
    ):
        contributor_name = supervisor_data["contributor_name_narcis"]
        works_by_coauthor = publication_indexes["works_by_coauthor"]
        qualifying_works_by_coauthor = publication_indexes["qualifying_works_by_coauthor"]
        thesis_work_ids = publication_indexes["thesis_work_ids"]

        name_matches_open_alex = [] # Name match with OpenAlex
        affiliation_candidates = {}
        publication_candidates = {}
        support_reasons = {}
        shared_pub_union = set()
        shared_work_union = set()
        name_matched_pub_union = set()
        name_matched_work_union = set()
        all_shared_affils = set()
        same_grad_inst_flag = False
        pilot_flag = False
        supported_profiles = []

        for candidate in openalex_candidates:
            if not any(name_sanity_check(contributor_name, name) for name in _author_names(candidate)):
                continue

            if candidate['display_name'] not in name_matches_open_alex:
                name_matches_open_alex.append(candidate['display_name'])

            candidate_id = candidate.get('id')
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                continue

            shared_works = works_by_coauthor.get(candidate_id, [])
            shared_work_ids = {work['work_id'] for work in shared_works}
            shared_pubs = {
                work['doi'] for work in shared_works
                if isinstance(work.get('doi'), str) and work['doi'].strip()
            }
            name_matched_work_union.update(shared_work_ids)
            name_matched_pub_union.update(shared_pubs)

            # Factual affiliation flags are separate from branch eligibility.
            cand_affils = self.get_candidate_affiliations(
                candidate, in_target_years=True
            )
            shared_affils = phd_affiliations_at_graduation.intersection(cand_affils)
            affiliation_supported = bool(
                phd_affiliations_at_graduation.intersection(
                    self.get_candidate_affiliations(
                        candidate, in_target_years=True, must_be_dutch=True
                    )
                )
            )
            qualifying_works = qualifying_works_by_coauthor.get(candidate_id, [])
            publication_supported = bool(qualifying_works)

            if not affiliation_supported and not publication_supported:
                self.logger.debug(
                    f"Name match '{candidate['display_name']}' lacks qualifying "
                    f"support; retaining {len(shared_work_ids)} "
                    "shared publications as unconfirmed evidence."
                )
                continue

            supported_profiles.append((
                candidate, shared_affils, affiliation_supported, qualifying_works,
                shared_work_ids, shared_pubs,
            ))

        if autocomplete_initials is not None and supported_profiles:
            def evidence(match):
                profile, _, affiliation, publications, _, _ = match
                return len(publications), affiliation, autocomplete_initials[profile["id"]]

            best_evidence = max(map(evidence, supported_profiles))
            strongest = [match for match in supported_profiles if evidence(match) == best_evidence]
            supported_profiles = strongest if len(strongest) == 1 else []

        for candidate, shared_affils, affiliation_supported, qualifying_works, shared_work_ids, shared_pubs in supported_profiles:
            candidate_id = candidate["id"]
            publication_supported = bool(qualifying_works)
            reasons = support_reasons.setdefault(candidate_id, [])
            if affiliation_supported:
                affiliation_candidates.setdefault(candidate_id, candidate)
                if "affiliation" not in reasons:
                    reasons.append("affiliation")
            if publication_supported:
                publication_candidates.setdefault(candidate_id, candidate)
                if "publication" not in reasons:
                    reasons.append("publication")
                if "thesis" not in reasons and any(
                    _openalex_work_id(work["work_id"]) in thesis_work_ids for work in qualifying_works
                ):
                    reasons.append("thesis")
            all_shared_affils.update(shared_affils)

            # Confirmed publication metadata uses only eligible profiles.
            shared_work_union.update(shared_work_ids)
            shared_pub_union.update(shared_pubs)

            if self.institution in shared_affils:
                same_grad_inst_flag = True

            if candidate_id in self.__class__.supervisors_in_pilot_dataset.values():
                pilot_flag = True

            self.logger.debug(
                f"Processing name match '{candidate['display_name']}' for NARCIS name '{contributor_name}': "
                f"{len(shared_work_ids)} shared publications, "
                f"{'same graduation institution' if same_grad_inst_flag else 'not same graduation institution'}, and "
                f"{'in pilot dataset' if pilot_flag else 'not in pilot dataset'}"
            )

        retained_candidates = dict(affiliation_candidates)
        for candidate_id, candidate in publication_candidates.items():
            retained_candidates.setdefault(candidate_id, candidate)
        matched_candidates = list(retained_candidates.values())
        criteria_met = bool(matched_candidates)

        # One point per API-searched slot satisfying the affiliation branch.
        self.deduplication_score += bool(affiliation_candidates)
        thesis_supported = any("thesis" in reasons for reasons in support_reasons.values())
        if affiliation_candidates and thesis_supported:
            sup_match_by = "Shared affiliation at graduation and coauthorship on the thesis or a work with its title."
        elif thesis_supported:
            sup_match_by = "Coauthorship on the thesis or a work with its title."
        elif affiliation_candidates and publication_candidates:
            sup_match_by = "Shared affiliation at graduation and qualifying shared publication."
        elif affiliation_candidates:
            sup_match_by = "Shared affiliation at graduation."
        elif publication_candidates:
            sup_match_by = "Qualifying shared publication."
        else:
            sup_match_by = ""

        if not criteria_met:
            shared_work_union = name_matched_work_union
            shared_pub_union = name_matched_pub_union

        thesis_key = _openalex_work_id(self.thesis_id)
        thesis_coauthor_flag = bool(
            thesis_key and any(_openalex_work_id(work_id) == thesis_key for work_id in shared_work_union)
        )
        candidate_evidence = [
            {
                "id": candidate_id,
                "name": candidate['display_name'],
                "orcid": candidate.get('orcid'),
                "support_reasons": support_reasons[candidate_id],
                "qualifying_work_ids": [
                    work['work_id']
                    for work in qualifying_works_by_coauthor.get(candidate_id, [])
                ],
            }
            for candidate_id, candidate in retained_candidates.items()
        ]

        # Fill aggregated values
        supervisor_data.update({
            "name_matches_open_alex":     name_matches_open_alex,
            "supervisor":                 matched_candidates,
            "n_shared_inst_grad":         len(all_shared_affils),
            "same_grad_inst":             same_grad_inst_flag,
            "is_sup_in_pilot_dataset":    pilot_flag,
            "n_shared_pubs":              len(shared_work_union),
            "shared_pubs":                sorted(shared_pub_union),
            "shared_work_ids":            sorted(shared_work_union),
            "is_thesis_coauthor":         thesis_coauthor_flag,
            "supervisor_confirmed":       criteria_met,
            "candidate_evidence":         candidate_evidence,
            "sup_match_by": (
                sup_match_by if criteria_met else ''
            ),
        })

    def _autocomplete_author_profiles(self, name, known_ids):
        # Whole-name search can miss initials with no indexed equivalent, extra given
        # names absent from the profile, and joined or split spellings.
        parsed = HumanName(name)
        first = parsed.first.strip(".")
        query = name
        if parsed.last and is_compact_given_initials(first, parsed.last):
            query = " ".join(part for part in (*first, parsed.middle, parsed.last) if part)
        elif parsed.last and parsed.middle and len(first) > 1 and "." not in first and not first.isupper():
            query = f"{first} {parsed.last}"
        try:
            response = requests.get(
                "https://api.openalex.org/edge/autocomplete/authors",
                params={"q": query}, timeout=(5, 10),
            )
            response.raise_for_status()
            payload = response.json()
        except (RequestException, ValueError) as error:
            self.logger.warning("OpenAlex author autocomplete did not complete: %s", type(error).__name__)
            return []

        suggestions = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(suggestions, list):
            return []

        seen = set(known_ids)
        initials = given_name_initials(name)
        candidates = []
        for suggestion in suggestions[:10]:
            identity = _openalex_author_id(suggestion.get("id")) if isinstance(suggestion, dict) else None
            if not identity or identity in seen:
                continue
            seen.add(identity)
            try:
                candidate = Authors()[identity]
            except OpenAlexDailyLimitError:
                raise
            except (RequestException, ValueError) as error:
                self.logger.warning("OpenAlex author profile %s could not be loaded: %s", identity, type(error).__name__)
                continue
            canonical_id = _openalex_author_id(candidate.get("id")) if isinstance(candidate, dict) else None
            if not canonical_id or (canonical_id != identity and canonical_id in seen):
                continue
            seen.add(canonical_id)
            display_name = candidate.get("display_name")
            if not isinstance(display_name, str) or not display_name.strip():
                continue
            score = max((_matching_initials(name, initials, other) for other in _author_names(candidate)), default=0)
            if score:
                candidates.append((candidate, score))
        return sorted(candidates, key=lambda match: match[1], reverse=True)


    def get_results(self):
        """
        Return a DataFrame with the results of the extraction.

        Return one row per source contributor, retaining the NARCIS name and rank
        even when no supervisor is confirmed. Supervisor identity lists contain
        only eligible matched profiles and are empty for unmatched contributors.
        If there are no contributor records, return one row with the available
        source and PhD data and empty supervisor-related fields.
        """
        
        # The columns our DataFrame should have
        columns = [
            'integer_id',
            'thesis_identifier',
            'institution',
            'phd_name', 
            'phd_id', 
            'phd_orcid',
            'n_name_search_matches',
            'duplicate_phds',
            'year', 
            'title', 
            'title_open_alex', 
            'title_similarities',
            'max_title_similarity',
            'n_close_matches',
            'exact_match',
            'near_exact_match',
            'affiliation_match',
            'phd_match_score',
            'phd_match_by',
            'phd_decision_reason',
            'thesis_openalex_id',
            'phd_thesis_author_id',
            'verified_thesis_doi',
            'contributor_name_narcis',
            'name_matches_open_alex',
            'contributor_confirmed',
            'contributor_name', 
            'contributor_id',
            'contributor_orcid',
            'sup_match_by',
            'contributor_rank', 
            'same_grad_inst', 
            'n_shared_inst_grad', 
            'is_sup_in_pilot_dataset', 
            'n_shared_pubs', 
            'shared_pubs', 
            'shared_work_ids',
            'is_thesis_coauthor',
            'processing_error',
            'candidate_evidence',
            'deduplication_score',
            'contributor_lookup_method',
        ]

        integer_id = self.integer_id
        phd_id = self.phd_candidate['id'] if self.phd_candidate else None
        phd_orcid = self.phd_candidate['orcid'] if self.phd_candidate else None
        phd_name = self.phd_candidate['display_name'] if self.phd_candidate else self.phd_name
        title_open_alex = self.title_open_alex if self.title_open_alex else self.title # convert empty list to None
        title_similarities = self.title_similarities or None # convert empty list to None
        max_title_similarity = self.max_title_similarity if self.max_title_similarity else None
        
        # Create a list of dictionaries for each supervisor
        # Each supervisor is represented by one row in the final dataset
        results_list = []
        by_rank = {record['contributor_rank']: record for record in self.potential_supervisors}
        for rank, name in self.contributors:
            by_rank.setdefault(rank, self._init_supervisor_record(name, rank))
        for supervisor_data in by_rank.values():
            supervisor = supervisor_data['supervisor']
            # with the implicit merging of all potential contributors, the contributor names and ids become lists
            contributor_name_narcis = supervisor_data["contributor_name_narcis"]
            name_matches_open_alex = supervisor_data["name_matches_open_alex"]
            contributor_confirmed = supervisor_data["supervisor_confirmed"]
            contributor_name = [supervisor_nested['display_name'] for supervisor_nested in supervisor]
            contributor_id = [supervisor_nested['id'] for supervisor_nested in supervisor]
            contributor_orcid = [supervisor_nested.get('orcid') for supervisor_nested in supervisor]
            sup_match_by = supervisor_data['sup_match_by']
            contributor_rank = supervisor_data['contributor_rank']
            same_grad_inst = supervisor_data['same_grad_inst']
            n_shared_inst_grad = supervisor_data['n_shared_inst_grad']
            is_sup_in_pilot_dataset = supervisor_data['is_sup_in_pilot_dataset']
            shared_pubs = supervisor_data['shared_pubs']
            shared_work_ids = supervisor_data['shared_work_ids']
            is_thesis_coauthor = supervisor_data['is_thesis_coauthor']

            result_row = {
                'integer_id': integer_id,
                'thesis_identifier': self.thesis_identifier,
                'institution': self.institution,
                'phd_name': phd_name,
                'phd_id': phd_id,
                'phd_orcid': phd_orcid,
                'n_name_search_matches': self.n_name_search_matches,
                'duplicate_phds': None,
                'year': self.year,
                'title': self.title,
                'title_open_alex': title_open_alex,
                'title_similarities': title_similarities,
                'max_title_similarity': max_title_similarity,
                'n_close_matches': self.n_close_matches,
                'exact_match': self.exact_match,
                'near_exact_match': self.near_exact_match,
                'affiliation_match': self.affiliation_match,
                'phd_match_score': self.phd_match_score,
                'phd_match_by': self.phd_match_by,
                'phd_decision_reason': self.phd_decision_reason,
                'thesis_openalex_id': self.thesis_id,
                'phd_thesis_author_id': self.phd_thesis_author_id,
                'verified_thesis_doi': self.verified_thesis_doi,
                'contributor_name_narcis': contributor_name_narcis,
                'name_matches_open_alex': name_matches_open_alex,
                'contributor_confirmed': contributor_confirmed,
                'contributor_name': contributor_name,
                'contributor_id': contributor_id,
                'contributor_orcid': contributor_orcid,
                'sup_match_by': sup_match_by,
                'contributor_rank': contributor_rank,
                'same_grad_inst': same_grad_inst,
                'n_shared_inst_grad': n_shared_inst_grad,
                'is_sup_in_pilot_dataset': is_sup_in_pilot_dataset,
                'n_shared_pubs': len(shared_work_ids),
                'shared_pubs': shared_pubs,
                'shared_work_ids': shared_work_ids,
                'is_thesis_coauthor': is_thesis_coauthor,
                'processing_error': self.processing_error,
                'candidate_evidence': supervisor_data['candidate_evidence'],
                'deduplication_score': self.deduplication_score,
                'contributor_lookup_method': supervisor_data['contributor_lookup_method'],
            }
            results_list.append(result_row)
        
        if not results_list:
            if self.phd_candidate:
                self.logger.warning("PhD candidate confirmed, but no supervisors found.")
            else:
                self.logger.warning("No confirmed PhD candidate or supervisors found.")
            # Create a single row with the data we have and the others as None
            result_row = {col: None for col in columns}
            result_row['integer_id'] = integer_id
            result_row['thesis_identifier'] = self.thesis_identifier
            result_row['institution'] = self.institution
            result_row['phd_name'] = phd_name
            result_row['phd_id'] = phd_id
            result_row['phd_orcid'] = phd_orcid
            result_row['n_name_search_matches'] = self.n_name_search_matches
            result_row['year'] = self.year
            result_row['title'] = self.title
            result_row['title_open_alex'] = self.title_open_alex if self.title_open_alex else None # convert empty list to None
            result_row['title_similarities'] = self.title_similarities if self.title_similarities else None
            result_row['max_title_similarity'] = self.max_title_similarity if self.max_title_similarity else None
            result_row['n_close_matches'] = self.n_close_matches
            result_row['exact_match'] = self.exact_match
            result_row['near_exact_match'] = self.near_exact_match
            result_row['affiliation_match'] = self.affiliation_match
            result_row['phd_match_score'] = self.phd_match_score
            result_row['phd_match_by'] = self.phd_match_by
            result_row['phd_decision_reason'] = self.phd_decision_reason
            result_row['thesis_openalex_id'] = self.thesis_id
            result_row['phd_thesis_author_id'] = self.phd_thesis_author_id
            result_row['verified_thesis_doi'] = self.verified_thesis_doi
            result_row['processing_error'] = self.processing_error
            result_row['candidate_evidence'] = []
            result_row['deduplication_score'] = self.deduplication_score
            result_row['contributor_lookup_method'] = 'not_searched'
            # The supervisor-related columns remain None
            results_df = pd.DataFrame([result_row], columns=columns)
        else:
            results_df = pd.DataFrame(results_list, columns=columns)

        return results_df


def _phd_score_order(candidate):
    return candidate["score"], candidate["max_similarity"], candidate.get("matching_initials", 0)


def _author_names(candidate):
    alternatives = candidate.get("display_name_alternatives")
    names = [candidate.get("display_name")]
    if isinstance(alternatives, list):
        names.extend(alternatives)
    return [name for name in names if isinstance(name, str) and name.strip()]


def _matching_initials(name, initials, other):
    if not name_sanity_check(name, other) or _conflicting_given_names(name, other, compact_initials=True):
        return 0
    other_initials = given_name_initials(other)
    shared = min(len(initials), len(other_initials))
    return shared if initials[:shared] == other_initials[:shared] else 0


def _conflicting_given_names(first, second, *, compact_initials=False):
    def full_given_name(name):
        parsed = HumanName(name or "")
        given = first_token_of_given(parsed)
        if compact_initials and is_compact_given_initials(given, parsed.last):
            return ""
        key = normalize_publication_title(given)
        return key if key.isalpha() and len(key) >= 3 else ""
    left, right = full_given_name(first), full_given_name(second)
    return bool(left and right and left != right)


def _authorship_name(authorship):
    return authorship.get("raw_author_name") or (authorship.get("author") or {}).get("display_name") or ""


def _openalex_work_id(value):
    match = re.fullmatch(r"(?:https?://openalex\.org/)?(W[0-9]+)", value) if isinstance(value, str) else None
    return match[1] if match else None


def _matches_thesis_work(work, title, year):
    published = work.get("publication_year")
    title_key = normalize_publication_title(title)
    return bool(
        _openalex_work_id(work.get("work_id") or work.get("id"))
        and work.get("type") == "dissertation" and pd.notna(published) and abs(published - year) <= 1
        and title_key and normalize_publication_title(work.get("title")) == title_key
    )


def _thesis_bylines(work, name):
    matches = {}
    for authorship in work.get("authorships") or []:
        identity = _openalex_author_id((authorship.get("author") or {}).get("id"))
        raw_name = _authorship_name(authorship)
        if identity and raw_name and name_sanity_check(name, raw_name):
            matches.setdefault(identity, authorship)
    return list(matches.values())


def _count_phd_coauthored_works(works, name, author_id, contributors, year, title):
    early_names = [value for rank, value in contributors if rank in {1, 2}]
    identity = _openalex_author_id(author_id)
    if not early_names or not name or not identity:
        return 0
    title_key = normalize_publication_title(title)
    matches = set()
    for work in works.to_dict("records"):
        work_id = _openalex_work_id(work.get("work_id"))
        published = work.get("publication_year")
        authorships = work.get("authorships") or []
        if (
            not work_id or pd.isna(published) or not year - 4 <= published <= year + 1
            or work.get("type") == "dissertation" or normalize_publication_title(work.get("title")) == title_key
            or not 2 <= len(authorships) <= 20
        ):
            continue
        printed_names = [
            (_openalex_author_id((authorship.get("author") or {}).get("id")), _authorship_name(authorship))
            for authorship in authorships
        ]
        if not any(person == identity and printed and name_sanity_check(name, printed)
                   for person, printed in printed_names):
            continue
        if any(
            person != identity and printed and name_sanity_check(contributor, printed)
            for contributor in early_names for person, printed in printed_names
        ):
            matches.add(work_id)
    return len(matches)


def build_publication_indexes(works: pd.DataFrame, year: int, thesis_title: str, *, thesis_id=None) -> dict:
    """Index fetched works and author identities locally in API retrieval order.

    Shared-work lists retain all nonempty work IDs and their DOI metadata.
    Qualifying lists require OpenAlex work IDs and dates from graduation - 4
    through + 1. Dissertations qualify when identified as the thesis by ID or
    by the normalized title.
    Qualifying lists contain one record per distinct work ID and coauthor.
    Names and ORCIDs remain grouped by their authorship's author ID.
    Qualifying authorships also retain missing author IDs for local ORCID fallback.
    """
    works_by_coauthor = {}
    qualifying_works_by_coauthor = {}
    coauthors = {}
    qualifying_seen = {}
    qualifying_authorships = []
    thesis_work_ids = set()
    thesis_key = _openalex_work_id(thesis_id)
    normalized_thesis_title = normalize_publication_title(thesis_title)
    if not isinstance(works, pd.DataFrame):
        works = pd.DataFrame(works)
    if "retrieval_order" in works:
        works = works.sort_values("retrieval_order", kind="stable")

    for work in works.to_dict("records"):
        authorships = work.get("authorships")
        if not isinstance(authorships, list):
            continue
        work_id = work.get("work_id")
        has_work_id = isinstance(work_id, str) and bool(work_id.strip())
        work_key = _openalex_work_id(work_id)
        thesis_related = (work_key is not None and work_key == thesis_key) or bool(
            normalized_thesis_title
            and normalize_publication_title(work.get("title")) == normalized_thesis_title
        )
        publication_year = pd.to_numeric(work.get("publication_year"), errors="coerce")
        work_type = work.get("type")
        is_dissertation = isinstance(work_type, str) and work_type == "dissertation"
        qualifies = bool(
            work_key
            and pd.notna(publication_year)
            and year - 4 <= publication_year <= year + 1
            and (thesis_related or not is_dissertation)
        )
        if qualifies and thesis_related:
            thesis_work_ids.add(work_key)
        seen_authors = set()
        for authorship in authorships:
            author = authorship.get("author") if isinstance(authorship, dict) else None
            if not isinstance(author, dict):
                continue
            if qualifies:
                qualifying_authorships.append((work, author))
            author_id = author.get("id")
            if not isinstance(author_id, str) or not author_id.strip():
                continue
            identity = coauthors.setdefault(author_id, {"id": author_id, "names": [], "orcids": []})
            for field, key in (("display_name", "names"), ("orcid", "orcids")):
                value = author.get(field)
                if isinstance(value, str) and value.strip() and value not in identity[key]:
                    identity[key].append(value)

            if author_id in seen_authors:
                continue
            seen_authors.add(author_id)
            if has_work_id:
                works_by_coauthor.setdefault(author_id, []).append(work)
            if qualifies and work_key not in qualifying_seen.setdefault(author_id, set()):
                qualifying_works_by_coauthor.setdefault(author_id, []).append(work)
                qualifying_seen[author_id].add(work_key)

    return {
        "works_by_coauthor": works_by_coauthor,
        "qualifying_works_by_coauthor": qualifying_works_by_coauthor,
        "coauthors": coauthors,
        "qualifying_authorships": qualifying_authorships,
        "thesis_work_ids": thesis_work_ids,
    }


def _openalex_author_id(value):
    if isinstance(value, str):
        match = re.fullmatch(r"(?:https?://openalex\.org/)?(A[0-9]+)", value)
        if match and match.group(1) not in {"A9999999999", "A5317838346"}:
            return match.group(1)
    return None


def _orcid_id(value):
    if isinstance(value, str):
        match = re.fullmatch(r"(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])", value)
        if match:
            return match.group(1)
    return None


def contributor_columns(columns):
    """Discover contributor columns in numeric source-rank order."""
    return sorted(
        (column for column in columns if re.fullmatch(r'contributor_[0-9]+', str(column))),
        key=lambda column: int(column.split('_')[1]),
    )


_WORK_FIELDS = ["id", "title", "doi", "publication_year", "type", "authorships"]


def _authored_works_frame(results, author_id, author_name):
    works = pd.DataFrame(results, columns=_WORK_FIELDS).rename(columns={"id": "work_id"})
    works.insert(0, "author_id", author_id)
    works.insert(1, "author_name", author_name)
    works["retrieval_order"] = range(len(works))
    return works


def get_authored_works(author_id: str, author_name: str) -> pd.DataFrame:
    """Read at most 100 works, including the authorships returned on the first page."""
    query = Works().filter(author={"id": author_id}).select(_WORK_FIELDS)
    return _authored_works_frame(query.get(page=1, per_page=100), author_id, author_name)


def get_works_in_target_years(works: pd.DataFrame, year: int, years_offset: list[int]) -> pd.DataFrame:
    """
    Filter out the works in the target years from a DataFrame containing works.

    Parameters:
    - works (pd.DataFrame): Dataframe containing works.
    - year (int): The reference year.
    - years_offset (list): Allowed year offsets.

    Returns:
    - pd.DataFrame: works, but with all the publications outside the target years removed
    """
        
    if not works.empty:
        # Minimum and maximum years we want to consider publications from
        # These variables might appear unnused, but they are used in query below
        min_year = year - years_offset[0]
        max_year = year + years_offset[1]
        
        # Filter out publications outside of the range that we want to consider
        return works.query("@min_year <= publication_year <= @max_year")
        
    else:
        return works
    
    
def compute_and_sort_works_by_title_similarities(works: pd.DataFrame, reference_title: str, model) -> pd.DataFrame:
    """
    Computes the similarity between each title in the given Series and the reference title.

    Parameters:
    - works (pd.DataFrame): Dataframe containing works.
    - reference_title (str): The reference title to compare the work titles against.
    - model: The similarity model.

    Returns:
    - pd.DataFrame: works, but with a new column similarity and with the rows sorted descending by similarity
    """
    
    reference_title_norm = (
            # Remove illegal characters from the title and lowercase to make search() robust 
            # (most importantly remove pipe characters "|", which search() interprets as OR)
            # Lowercase the title mostly to allow a more reasonable similarity calculation later.
            # Similarity is very sensitive to capitalization, but since that is not very consistent between
            # OpenAlex and Narcis, we get rid of it now.
            
            # if we don't get a string back, replace with an empty string so .similarity() doesn't error out
            remove_illegal_title_characters(reference_title).lower() 
            if isinstance(reference_title, str) 
            else "" 
    )
    
    # Encode the reference title if valid.
    emb1 = (
        model.encode(reference_title_norm, convert_to_tensor=True, show_progress_bar=False)
        if reference_title_norm
        else None
    )
    
    # Process each title in 'works["title"]', skipping missing or empty strings.
    # Skip, if reference title was not valid or if the works df has no rows
    if emb1 is None and not works.empty:
        title_similarities = [np.nan] * len(works)
    else:
        title_similarities = []
        for title in works["title"]:
            if isinstance(title, str) and title.strip():
                # same processing as for reference title
                processed_title = remove_illegal_title_characters(title).lower()
                emb2 = model.encode(processed_title, convert_to_tensor=True, show_progress_bar=False)
                
                # compute cosine similarity
                similarity = util.cos_sim(emb1, emb2).item() if emb2 is not None else np.nan
            else:
                similarity = np.nan
            title_similarities.append(similarity)
        
    # assign to column of np.nan similarity
    works["similarity"] = title_similarities if title_similarities else [np.nan] * len(works)

    works = works.sort_values("similarity", ascending=False)
    
    return works


def remove_duplicate_phd_candidates(extraction_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate verified thesis DOIs and keep distinct source theses."""
    if "verified_thesis_doi" not in extraction_df:
        return extraction_df if "duplicate_phds" in extraction_df else extraction_df.assign(duplicate_phds=None)
    candidates = extraction_df.drop_duplicates(subset="integer_id").copy().reset_index(drop=True)
    candidates["duplicate_id"] = candidates["verified_thesis_doi"].map(doi_key)
    if "deduplication_score" in extraction_df:
        selection_scores = extraction_df.groupby("integer_id", sort=False)["deduplication_score"].first()
    else:
        selection_scores = extraction_df.groupby("integer_id", sort=False)["contributor_confirmed"].sum()
    candidates["selection_score"] = candidates["integer_id"].map(selection_scores)

    confirmed = candidates["phd_match_by"].fillna("").astype(str).str.strip().ne("")
    candidates_with_id = candidates[confirmed & candidates["duplicate_id"].notna()]
    duplicate_integer_ids = []
    duplicate_phds_by_integer_id = {}

    for _, duplicate_candidates in candidates_with_id.groupby("duplicate_id", sort=False):
        if len(duplicate_candidates) == 1:
            continue

        kept_index = duplicate_candidates["selection_score"].idxmax()
        kept_candidate = duplicate_candidates.loc[[kept_index]]
        removed_candidates = duplicate_candidates.drop(index=kept_index)
        ordered_candidates = pd.concat([kept_candidate, removed_candidates])
        kept_integer_id = kept_candidate["integer_id"].iloc[0]

        duplicate_integer_ids.extend(removed_candidates["integer_id"])
        duplicate_phds_by_integer_id[kept_integer_id] = (
            ordered_candidates[
                [
                    "integer_id",
                    "thesis_identifier",
                    "institution",
                    "phd_name",
                    "phd_id",
                ]
            ].to_dict("records")
        )

    result = extraction_df[
        ~extraction_df["integer_id"].isin(duplicate_integer_ids)
    ].copy()
    duplicate_phds = pd.Series(
        [
            duplicate_phds_by_integer_id.get(integer_id)
            for integer_id in result["integer_id"]
        ],
        index=result.index,
        dtype=object
    )

    if "duplicate_phds" in result.columns:
        result["duplicate_phds"] = duplicate_phds
    else:
        column_index = (
            result.columns.get_loc("n_name_search_matches") + 1
            if "n_name_search_matches" in result.columns
            else len(result.columns)
        )
        result.insert(column_index, "duplicate_phds", duplicate_phds)

    n_removed_candidates = len(duplicate_integer_ids)
    candidate_label = "candidate" if n_removed_candidates == 1 else "candidates"
    print(f"Removed {n_removed_candidates} duplicate thesis {candidate_label}.")

    return result


def find_phd_and_supervisors_in_row(
    row,
    model,
    row_number=None,
    total_rows=None,
    min_rank_contrib=None,
    thesis_metadata=(),
):
    """
    Finds author relations information from a DataFrame row.

    Processes the row to find the PhD candidate and potential supervisors,
    and returns a DataFrame per row with the required columns.

    Parameters:
        row (pd.Series): A row from the DataFrame containing publication data.
        model: The model used to validate author matches.
        row_number (int, optional): The one-based position of the active row.
        total_rows (int, optional): The total number of rows being processed.
        min_rank_contrib (int, optional): Last source rank eligible for name search;
            None or 0 searches all populated slots.
        thesis_metadata: Prepared metadata records for the source thesis.

    Returns:
        pd.DataFrame: A DataFrame with columns as specified.
    """
    # Extract necessary fields
    integer_id = row['integer_id']
    thesis_identifier = row['thesis_identifier']
    phd_name = row['phd_name']
    title = row['title']
    institution = row['institution']
    contributors = [
        (int(column.split('_')[1]), row[column])
        for column in contributor_columns(row.index)
        if isinstance(row[column], str) and row[column].strip()
    ]
    
    record_context_token = _CURRENT_RECORD.set(
        {
            "completed_rows": (
                row_number - 1
                if isinstance(row_number, int)
                else "-"
            ),
            "row_number": row_number if row_number is not None else "-",
            "total_rows": total_rows if total_rows is not None else "-",
            "record_id": integer_id,
        }
    )
    try:
        # Create an instance of AuthorRelations.
        author_relations = AuthorRelations(
            integer_id=integer_id,
            phd_name=phd_name,
            title=title,
            year=row.get('year'),
            institution=institution,
            contributors=contributors,
            model=model,
            years_tolerance=-4, # cf. issue #19
            thesis_identifier=thesis_identifier,
            min_rank_contrib=min_rank_contrib,
            thesis_metadata=thesis_metadata,
        )
        year = author_relations.year

        started_at = monotonic()
        author_relations.log_progress(
            "RECORD START",
            f"PhD={phd_name!r} | year={year} | "
            f"listed contributors={len(contributors)}",
        )
        author_relations.logger.info(
            "ROW START: integer_id=%s phd_name=%r year=%s contributors=%s",
            integer_id,
            phd_name,
            year,
            len(contributors),
        )

        try:
            author_relations.log_progress(
                "PHD SEARCH START",
                f"Searching for PhD candidate {phd_name!r}.",
            )
            author_relations.search_phd_candidate()
            matched_phd_name = (
                author_relations.phd_candidate["display_name"]
                if author_relations.phd_candidate
                else None
            )
            author_relations.log_progress(
                "PHD SEARCH END",
                (
                    f"Candidate confirmed=yes | matched name={matched_phd_name!r}"
                    if author_relations.phd_match_by
                    else "Candidate confirmed=no"
                ),
            )

            author_relations.log_progress(
                "SUPERVISOR CHECK START",
                f"Checking {len(contributors)} listed contributor(s).",
            )
            author_relations.collect_supervision_metadata()
            confirmed_supervisors = sum(
                1
                for supervisor in author_relations.potential_supervisors
                if supervisor["supervisor_confirmed"]
            )
            author_relations.log_progress(
                "SUPERVISOR CHECK END",
                f"Confirmed supervisors={confirmed_supervisors}.",
            )
        except OpenAlexDailyLimitError:
            # A daily quota cannot recover on the next row. Let the top-level
            # extraction stop before it writes a plausible-looking but
            # incomplete output dataset.
            raise
        except RequestException as exc:
            # Preserve the row and continue with the dataset after bounded
            # retries are exhausted. Technical details stay out of the
            # human-readable progress log.
            author_relations.processing_error = f"{type(exc).__name__}: {exc}"

            error_type = type(exc).__name__
            if author_relations.current_progress_event == "PHD SEARCH START":
                skipped_content_message = (
                    "The OpenAlex request did not complete after retries during the PhD "
                    f"candidate search. Skipped PhD matching and all "
                    f"{len(contributors)} listed contributor checks for this "
                    "record; a placeholder or partial record was retained."
                )
                skipped_data_message = (
                    f"OpenAlex API error after retries ({error_type}) during the "
                    f"PhD candidate search. PhD matching and all listed "
                    f"contributor checks ({len(contributors)}) for this record "
                    "were skipped; a placeholder or partial record was retained."
                )
            elif author_relations.active_contributor_rank is not None:
                contributor_rank = author_relations.active_contributor_rank
                later_contributors = sum(rank > contributor_rank for rank, _ in contributors)
                if later_contributors:
                    contributor_label = (
                        "contributor"
                        if later_contributors == 1
                        else "contributors"
                    )
                    skipped_contributors = (
                        f"Data for this contributor and the {later_contributors} "
                        f"later {contributor_label} was skipped"
                    )
                else:
                    skipped_contributors = "Data for this contributor was skipped"
                skipped_content_message = (
                    "The OpenAlex request did not complete after retries while checking "
                    f"contributor at source rank {contributor_rank} "
                    f"{author_relations.active_contributor_name!r}. "
                    f"{skipped_contributors}; already completed data for this "
                    "record was retained."
                )
                skipped_data_message = (
                    f"OpenAlex API error after retries ({error_type}) while "
                    f"checking contributor at source rank {contributor_rank} "
                    f"{author_relations.active_contributor_name!r}. "
                    f"{skipped_contributors}; already completed data for this "
                    "record was retained."
                )
            else:
                skipped_content_message = (
                    "The OpenAlex request did not complete after retries during supervisor "
                    "checking. Skipped unfinished supervisor data; already "
                    "completed data for this record was retained."
                )
                skipped_data_message = (
                    f"OpenAlex API error after retries ({error_type}) during "
                    "supervisor checking. Unfinished supervisor data was skipped; "
                    "already completed data for this record was retained."
                )

            author_relations.logger.warning(skipped_content_message)
            author_relations.log_progress(
                "NETWORK ERROR",
                skipped_data_message,
            )
            author_relations.logger.exception(
                "ROW NETWORK ERROR: integer_id=%s phd_name=%r",
                integer_id,
                phd_name,
            )

        # Get the DataFrame results.
        results_df = author_relations.get_results()
        elapsed = monotonic() - started_at
        status = (
            "completed with network error"
            if author_relations.processing_error
            else "completed"
        )
        author_relations.log_progress(
            "RECORD END",
            f"PhD={phd_name!r} | status={status} | elapsed={elapsed:.1f}s",
        )
        author_relations.logger.info(
            "ROW END: integer_id=%s phd_name=%r elapsed=%.1fs error=%s",
            integer_id,
            phd_name,
            elapsed,
            author_relations.processing_error is not None,
        )

        return results_df
    finally:
        _CURRENT_RECORD.reset(record_context_token)
    

def fetch_author_openalex_names_ids(author: str) -> dict[str, str]:
    """
    Looks up a single author in OpenAlex and retrieves all matches as a dictionary.

    Parameters:
        author (str): The name of the author to search in OpenAlex.

    Returns:
        dict: A dictionary where keys are display names and values are OpenAlex IDs.
    """
    try:
        search_results = Authors().search(author).get()

        # Process all matches into a dictionary
        return {
            result['display_name']: result['id']
            for result in search_results
        }
    except Exception as e:
        print(f"Error fetching data for author '{author}': {e}")
        return {}


def get_supervisors_openalex_ids(repo_url, csv_path):
    """
    Retrieves supervisor data with OpenAlex IDs, either by reading from a CSV file or querying OpenAlex.

    Parameters:
        repo_url (str): The URL of the GitHub directory containing supervisor data.
        csv_path (str): Path to the CSV file where supervisor data is stored.

    Returns:
        dict: A dictionary where keys are supervisor names and values are OpenAlex IDs.
    """
    # If the CSV file exists, load it
    if path.exists(csv_path):
        print(f"Loading supervisor data from {csv_path}...")
        supervisors_df = pd.read_csv(csv_path)
        return dict(zip(supervisors_df['supervisor_name'], supervisors_df['supervisor_id']))
    
    # If the CSV file does not exist, fetch data and save it
    print(f"No existing CSV found at {csv_path}. Querying OpenAlex...")
    
    # Fetch the unique supervisors from the dataset
    supervisors = fetch_supervisors_from_pilot_dataset(
        repo_url=repo_url,
        file_extension=".xlsx",
        verbosity=True
    )
    
    # Apply name standardization
    supervisors_std = [format_name_to_firstname_lastname(name) for name in supervisors]
    
    # Query OpenAlex for each supervisor and build the dictionary
    supervisors_ids = {
        display_name: openalex_id
        for supervisor in supervisors_std
        for display_name, openalex_id in fetch_author_openalex_names_ids(supervisor).items()
    }
    
    # Save the data to a CSV file
    print(f"Saving supervisor data to {csv_path}...")
    supervisors_df = pd.DataFrame([
        {"supervisor_name": name, "supervisor_id": openalex_id}
        for name, openalex_id in supervisors_ids.items()
    ])
    makedirs(path.dirname(csv_path), exist_ok=True)  # Ensure the directory exists
    supervisors_df.to_csv(csv_path, index=False)
    
    return supervisors_ids
