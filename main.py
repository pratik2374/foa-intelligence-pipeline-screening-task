import argparse
import csv
import json
import os
import re
import warnings
from datetime import datetime, timezone
from io import BytesIO
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dateutil import parser as dateparser
from pdfminer.high_level import extract_text


# ── HTTP & Utility Helpers ─────────────────────────────────────────────────────

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def http_get(url: str, timeout: int = 20, accept_json: bool = False):
    """Perform a GET request with a browser-like User-Agent.

    Args:
        url: Target URL.
        timeout: Request timeout in seconds.
        accept_json: If True, adds Accept: application/json header.

    Returns:
        requests.Response: Raises HTTPError on non-2xx status.
    """
    hdrs = {"User-Agent": _BROWSER_UA}
    if accept_json:
        hdrs["Accept"] = "application/json"
    resp = requests.get(url, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    return resp


def get_html_soup(html: str) -> BeautifulSoup:
    """Parse HTML into a BeautifulSoup tree."""
    # lxml is typically faster and more robust if installed; html.parser otherwise.
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def safe_int(v) -> Optional[int]:
    """Convert *v* to int, returning None on failure."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def safe_hostname(url: str) -> str:
    """Return the lowercased hostname component of a URL."""
    return (urlparse(url).hostname or "").lower()


# ── Agency Mapping ─────────────────────────────────────────────────────────────

DOMAIN_AGENCY_MAP: Dict[str, str] = {
    "grants.gov": "Grants.gov",
    "nsf.gov": "National Science Foundation",
}


def get_agency_name(url: str) -> str:
    """Map a URL hostname to a human-readable agency name.

    Uses DOMAIN_AGENCY_MAP for known agencies; falls back to
    the bare hostname for unrecognised sources.
    """
    hostname = urlparse(url).hostname
    if not hostname:
        return ""
    hostname = hostname.lower()
    for domain, agency in DOMAIN_AGENCY_MAP.items():
        if hostname == domain or hostname.endswith(f".{domain}"):
            return agency
    return hostname


# ── Date Parsing & Award Helpers ──────────────────────────────────────────────

DATE_RE = re.compile(
    r"\b("
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"  
    r"\d{1,2}[-\s](?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[-\s]\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|"
    r"\d{4}-\d{2}-\d{2}"  # ISO format
    r")\b",
    re.I,
)

def normalize_date(raw: Optional[str]) -> Optional[str]:
    """Normalise any date string to ISO 8601 format (YYYY-MM-DD).

    Uses ``python-dateutil`` for flexible parsing of natural-language
    dates such as "January 15, 2025" or "15-Jan-25". Falls back to
    a set of explicit ``strptime`` formats if dateutil is unavailable.

    Args:
        raw: Raw date string from any source, or None.

    Returns:
        Normalised date string, or None if parsing fails.
    """
    if not raw:
        return None
    value = str(raw).strip()
    if not value:
        return None
    if dateparser is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return dateparser.parse(value).strftime("%Y-%m-%d")
        except Exception:
            pass
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%m-%d-%Y", "%m-%d-%y",
                "%b %d, %Y", "%B %d, %Y", "%d-%b-%Y", "%d-%B-%Y"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None

def extract_date_pattern(text: str, labels: List[str]) -> Optional[str]:
    """Find a date in *text* near one of the given label keywords.

    Scans up to 220 characters after each label occurrence using DATE_RE.
    If no labelled date is found, falls back to the first (or second, for
    close-date labels) date anywhere in the text.

    Args:
        text: Full page text to search.
        labels: Ordered list of keyword hints (e.g. ["deadline", "due date"]).

    Returns:
        ISO date string, or None.
    """
    lowered = text.lower()
    for label in labels:
        idx = lowered.find(label.lower())
        if idx != -1:
            snippet = text[idx: idx + 220]
            m = DATE_RE.search(snippet)
            if m:
                return normalize_date(m.group(0))
    all_dates = [normalize_date(d) for d in DATE_RE.findall(text)]
    all_dates = [d for d in all_dates if d]
    if not all_dates:
        return None
    if any("close" in lb.lower() or "deadline" in lb.lower() for lb in labels) and len(all_dates) >= 2:
        return all_dates[1]
    return all_dates[0]


def extract_award_range_from_text(text: str) -> Optional[Dict[str, Optional[int]]]:
    """Extract a dollar award range from plain text.

    Matches patterns like ``$100,000``, ``$1.5 million``, or ``$500K``.
    Returns ``{min, max}`` of all unique amounts found.
    If only one amount is found, ``min`` is None and ``max`` holds it.
    Returns None if no amounts are found.
    """
    money_re = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)\s*(million|billion|m|k|thousand)?", re.I)
    amounts: List[int] = []
    for raw_value, suffix in money_re.findall(text or ""):
        num = float(raw_value.replace(",", ""))
        s = (suffix or "").lower()
        if s in ("billion",):
            num *= 1_000_000_000
        elif s in ("million", "m"):
            num *= 1_000_000
        elif s in ("k", "thousand"):
            num *= 1_000
        amounts.append(int(num))
    uniq = sorted(set(amounts))
    if not uniq:
        return None
    return {"min": uniq[0] if len(uniq) > 1 else None, "max": uniq[-1]}

def extract_nsf_id(text: str) -> str:
    """Extract a programme ID like "NSF 25-511" or "DCL 25-001" from text.

    Returns empty string if not found.
    """
    m = re.search(r"\b(NSF\s*\d{2}-\d{3})\b", text)
    if m:
        return m.group(1)
    m = re.search(r"\b(DCL\s*\d{2}-\d{3})\b", text)
    if m:
        return m.group(1)
    return ""

def extract_nsf_title(soup: "BeautifulSoup") -> str:
    """Extract the programme title from an NSF page.

    Checks <h1> first, then falls back to the og:title meta tag.
    """
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    meta = soup.select_one('meta[property="og:title"]')
    if meta:
        return meta["content"]
    return ""


def extract_nsf_award(text: str) -> "dict | None":
    """Extract award min/max from plain text using dollar-amount patterns.

    Tries (in order): "between $X and $Y", "$X to $Y",
    "up to $X", "maximum $X". Returns None if no amount found.
    """
    if not text:
        return None
    m = re.search(
        r"between\s*\$([\d,]+)[^\$]*and\s*\$([\d,]+)",
        text,
        re.I
    )
    if m:
        return {
            "min": int(m.group(1).replace(",", "")),
            "max": int(m.group(2).replace(",", ""))
        }
    m = re.search(
        r"\$([\d,]+)\s*(?:to|-)\s*\$([\d,]+)",
        text,
        re.I
    )
    if m:
        return {
            "min": int(m.group(1).replace(",", "")),
            "max": int(m.group(2).replace(",", ""))
        }
    m = re.search(
        r"up to\s*\$([\d,]+)",
        text,
        re.I
    )
    if m:
        return {
            "min": None,
            "max": int(m.group(1).replace(",", ""))
        }
    m = re.search(
        r"maximum \s*\$([\d,]+)",
        text,
        re.I
    )
    if m:
        return {
            "min": None,
            "max": int(m.group(1).replace(",", ""))
        }

    return None


def extract_nsf_section(soup: BeautifulSoup, keywords: List[str]) -> str:
    """Extract an HTML section by heading keyword from a BeautifulSoup tree."""
    for tag in soup.find_all(["h2", "h3", "strong"]):
        txt = tag.get_text(" ", strip=True).lower()
        if any(k.lower() in txt for k in keywords):
            parts: List[str] = []
            for sib in tag.parent.find_next_siblings():
                if sib.name in ["h2", "h3"]:
                    break
                t = sib.get_text(" ", strip=True)
                if t:
                    parts.append(t)
            if parts:
                return " ".join(parts)[:3000]
    return ""

def extract_nsf_deadlines_from_text(text: str) -> tuple:
    """Regex-based extraction of posted/deadline dates from raw text.

    More robust than extract_nsf_deadlines() — works on the full
    page body text rather than split lines.

    Returns:
        tuple[str | None, str | None]: (open_date, close_date)
    """
    open_date = None
    close_date = None

    for match in re.finditer(
        r"(posted|published).*?(" + DATE_RE.pattern + ")",
        text,
        re.I | re.S
    ):
        open_date = normalize_date(match.group(2))

    for match in re.finditer(
        r"(proposal deadline|full proposal deadline).*?(" + DATE_RE.pattern + ")",
        text,
        re.I | re.S
    ):
        close_date = normalize_date(match.group(2))

    return open_date, close_date

def extract_nsf_deadlines(lines: list) -> tuple:
    """Parse open/close dates from a list of text lines.

    Looks for lines containing "posted on" (open) and
    "full proposal deadline" (close), then reads the next line
    as the date value.

    Returns:
        tuple[str | None, str | None]: (open_date, close_date)
    """
    open_date = None
    close_date = None
    for i, line in enumerate(lines):
        l = line.lower()
        if "posted on" in l and i + 1 < len(lines):
            open_date = normalize_date(lines[i + 1])
        if "full proposal deadline" in l and i + 1 < len(lines):
            close_date = normalize_date(lines[i + 1])
    return open_date, close_date


def extract_nsf_eligibility(soup: "BeautifulSoup") -> str:
    """Extract the eligibility section from an NSF page.

    Looks for h2/h3 tags containing "eligibility information" or
    "who may submit proposals" and collects the following text
    (up to 2 000 characters).
    """
    for tag in soup.find_all(["h2","h3"]):
        txt = tag.get_text(" ",strip=True).lower()
        if "eligibility information" in txt or "who may submit proposals" in txt:
            parts = []
            for sib in tag.find_next_siblings():
                if sib.name in ["h2","h3"]:
                    break
                t = sib.get_text(" ",strip=True)
                if t:
                    parts.append(t)
            if parts:
                return " ".join(parts)[:2000]

    return ""


def find_nsf_solicitation_url(soup: "BeautifulSoup", base_url: str) -> "str | None":
    """Locate a linked solicitation page from an NSF opportunity page.

    Checks anchor hrefs for "solicitation" path segments or link text.
    Returns the absolute URL, or None if not found.
    """
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "solicitation" in href.lower():
            return urljoin(base_url, href)

        if "nsf" in href.lower() and "solicitation" in a.get_text().lower():
            return urljoin(base_url, href)
    
    return None



# ── PDF Helpers ────────────────────────────────────────────────────────────────

def extract_pdf_text(url: str, timeout: int = 30) -> str:
    """Download a PDF from *url* and extract its plain text.

    Returns an empty string on any error (network or parse failure).
    """
    try:
        resp = http_get(url, timeout)
        pdf_file = BytesIO(resp.content)
        text = extract_text(pdf_file)
        return text or ""
    except Exception:
        return ""


def find_pdf_links(soup: "BeautifulSoup", base_url: str) -> list:
    """Return all absolute PDF href URLs found in *soup*."""
    pdfs = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if ".pdf" in href.lower():
            pdfs.append(urljoin(base_url, href))
    return pdfs


def extract_section_from_text(text: str, headings: list) -> str:
    """Extract a section of plain text following a heading keyword.

    Searches *text* (lowercased) for the first occurrence of any
    heading in *headings* and returns the following 1 500 characters.
    """
    lower = text.lower()
    for h in headings:
        idx = lower.find(h.lower())
        if idx != -1:
            snippet = text[idx:idx+2000]
            return snippet[:1500]
    return ""


def merge_results(base: dict, extra: dict) -> dict:
    """Fill missing fields in *base* from *extra* (in-place, returns base).

    Only copies a value from *extra* if the corresponding key in *base*
    is falsy (None, empty string, etc.).
    """
    for k,v in extra.items():
        if not base.get(k) and v:
            base[k] = v

    return base


def extract_fields_from_pdf(pdf_url: str) -> dict:
    """Extract structured FOA fields from a PDF document.

    Returns a partial record dict (dates, eligibility, description,
    award_range) which can be merged via merge_results().
    """
    text = extract_pdf_text(pdf_url)
    if not text:
        return {}

    open_date = extract_date_pattern(text, ["posted", "release"])
    close_date = extract_date_pattern(text, ["deadline", "proposal due"])

    eligibility = extract_section_from_text(
        text,
        ["Eligibility Information", "Who May Submit Proposals"]
    )

    award_range = extract_nsf_award(text)
    description = extract_section_from_text(
        text,
        ["Synopsis", "Overview", "Program Description"]
    )

    return {
        "open_date": open_date,
        "close_date": close_date,
        "eligibility": eligibility,
        "description": description,
        "award_range": award_range
    }


# ── Grants.gov Adapter ────────────────────────────────────────────────────────

def _grants_post_fetch(opp_id: int, timeout: int) -> Dict:
    """POST to v1/api/fetchOpportunity with up to 3 retries."""
    api_url = "https://api.grants.gov/v1/api/fetchOpportunity"
    headers = {"User-Agent": _BROWSER_UA, "Accept": "application/json,text/html"}
    last_err: Optional[Exception] = None
    for _ in range(3):
        try:
            r = requests.post(api_url, json={"opportunityId": opp_id}, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"fetchOpportunity failed after 3 retries: {last_err}")


def resolve_grantsgov_url(url: str, timeout: int = 20) -> str:
    """
    If given a simpler.grants.gov opportunity page,
    extract the real grants.gov search-results-detail URL.
    Otherwise return the original URL.
    """
    if "simpler.grants.gov/opportunity" not in url:
        return url

    res = requests.get(url, timeout=timeout)
    soup = BeautifulSoup(res.text, "html.parser")

    link = soup.select_one('a[href*="grants.gov/search-results-detail"]')

    if link:
        return link["href"]

    raise ValueError("Could not find grants.gov link on simpler page")

def _join_applicant_types(syn: Dict) -> str:
    out: List[str] = []
    for it in syn.get("applicantTypes") or []:
        if isinstance(it, dict):
            d = (it.get("description") or "").strip()
            if d:
                out.append(d)
    return "; ".join(out)

def fetch_grantsgov(url: str, timeout: int = 20) -> Dict:
    # Strict URL validation as per notebook: only /search-results-detail/<id>
    url = resolve_grantsgov_url(url, timeout)
    match = re.search(r"/search-results-detail/(\d+)", url)
    if match:
        opp_id = int(match.group(1))
        try:
            payload = _grants_post_fetch(opp_id, timeout)
            data = payload.get("data") or {}
            syn = data.get("synopsis") or {}

            eligibility = " ".join(filter(None, [
                syn.get("applicantEligibilityDesc"),
                _join_applicant_types(syn)
            ]))
            award_floor = syn.get("awardFloor")
            award_ceiling = syn.get("awardCeiling")
            award_range = None
            if award_floor or award_ceiling:
                award_range = {
                "min": safe_int(award_floor),
                "max": safe_int(award_ceiling)
            }
            return {
                "foa_id": str(data.get("opportunityNumber") or data.get("id") or opp_id),
                "title": (data.get("opportunityTitle") or "").strip(),
                "agency": syn.get("agencyName") or data.get("owningAgencyCode") or "Grants.gov",
                "open_date": normalize_date(syn.get("postingDate")),
                "close_date": normalize_date(syn.get("closeDate") or syn.get("responseDate")),
                "eligibility": eligibility,
                "description": syn.get("synopsisDesc") or "",
                "award_range": award_range,
                "source_url": url,
                "_raw_text": " ".join(filter(None, [
                    data.get("opportunityTitle", ""),
                    syn.get("synopsisDesc", ""),
                    eligibility,
                ])),
            }
        except Exception as exc:
            print(f"[WARN] Grants.gov API failed ({exc}); falling back to HTML scrape")
    else:
        print("[WARN] URL does not match /search-results-detail/<id> — using generic scrape")

    return scrape_nsf(url, timeout=timeout)

# ── NSF Scraper ───────────────────────────────────────────────────────────────

def scrape_nsf(url: str, timeout: int = 20) -> dict:
    """Scrape a structured FOA record from an NSF programme page.

    Strategy:
    1. Fetch and parse the HTML with BeautifulSoup.
    2. Extract title, ID, dates, description, and eligibility.
    3. If dates/eligibility are missing, follow the linked solicitation page.
    4. Augment with any linked PDF documents.

    Returns:
        dict: Structured FOA record including a ``_raw_text`` field
              that is consumed by the tagger and removed before export.
    """
    resp = http_get(url, timeout)
    soup = get_html_soup(resp.text)

    title = extract_nsf_title(soup)
    agency_name = get_agency_name(url)
    text = soup.get_text(" ", strip=True)
    foa_id = extract_nsf_id(text)

    open_date, close_date = extract_nsf_deadlines_from_text(text)

    sol_url = find_nsf_solicitation_url(soup, url)
    soup2, text2 = None, ""
    if sol_url:
        resp2   = http_get(sol_url, timeout)
        soup2   = get_html_soup(resp2.text)
        text2   = soup2.get_text(" ", strip=True)

    open_date, close_date = extract_nsf_deadlines_from_text(text)
    if (not open_date or not close_date) and text2:
        o2, c2   = extract_nsf_deadlines_from_text(text2)
        open_date  = open_date  or o2
        close_date = close_date or c2


    description = extract_nsf_section(soup, ["Synopsis"])
    eligibility = extract_nsf_section(
        soup,
        ["Eligibility Information", "Who May Submit Proposals"]
    )

    # If eligibility missing → check solicitation page
    if not eligibility and soup2:
        eligibility = extract_nsf_section(soup2, ["Eligibility Information", "Who May Submit Proposals"])

    award_range = extract_nsf_award(text)

    if not award_range and text2:
        award_range = extract_nsf_award(text2)

    raw = " ".join(filter(None, [title, description, eligibility]))
    result = {
        "foa_id": foa_id,
        "title": title,
        "agency": agency_name,
        "open_date": open_date,
        "close_date": close_date,
        "eligibility": eligibility,
        "description": description,
        "award_range": award_range,
        "source_url": url,
        "_raw_text": raw
    }

    pdf_links = find_pdf_links(soup, url)
    if pdf_links:
        for pdf in pdf_links:
            pdf_data = extract_fields_from_pdf(pdf)
            result = merge_results(result, pdf_data)

    return result


def scrape_foa(url: str) -> dict:
    """Route a URL to the appropriate source adapter.

    Dispatches Grants.gov URLs to ``fetch_grantsgov`` and all other
    URLs to ``scrape_nsf``.

    Returns:
        dict: Raw FOA record with a ``_raw_text`` field.
    """
    host = safe_hostname(url).lower()
    if "grants.gov" in host:
        return fetch_grantsgov(url)
    return scrape_nsf(url)


# ── Ontology & Tagger ────────────────────────────────────────────────────────

ONTOLOGY = {
    # ── AXIS 1: What scientific field? ──
    "research_domains": {
        "health_biomedical": [
            "health", "biomedical", "clinical", "disease", "cancer",
            "mental health", "public health", "nursing", "medicine",
            "epidemiology", "genomics", "neuroscience", "therapeutics",
            "pharmacology", "medical", "patient", "diagnosis", "treatment",
            "substance use", "opioid", "addiction",  
        ],
        "social_sciences": [
            "social science", "sociology", "psychology", "anthropology",
            "political science", "economics", "behavioral", "cognitive",
            "demography", "criminology",
            "criminal justice", "law enforcement", "victim", "trafficking",
            "human trafficking", "task force", "multidisciplinary",
            "victim services", "victim identification", "case investigation",
            "justice", "crime", "criminal",
        ],
        "education": [
            # 'education' standalone — too generic, fires in eligibility exclusions
            # 'higher education' — fires in eligibility exclusion clauses
            "learning outcomes", "curriculum", "pedagogy",
            "k-12", "stem education", "literacy",
            "classroom instruction", "teacher training",
            "academic achievement", "school-based",
            "early childhood education", "early learning",
        ],
        "environment": [
            "environment", "climate", "ecology", "sustainability",
            "biodiversity", "water quality", "energy", "carbon",
            "pollution", "conservation", "renewable energy", "greenhouse"
        ],
        "engineering_technology": [
            "engineering", "robotics", "manufacturing",
            "materials science", "nanomaterials", "advanced materials",
            "infrastructure", "transportation systems", "aerospace",
            "semiconductor", "hardware"
        ],
        "computer_science": [
            "artificial intelligence", "machine learning", "data science",
            "cybersecurity", "software", "algorithm", "computing",
            "computer science", "deep learning", "neural network",
            "natural language processing", "computer vision",
            "open source", "software supply chain"
        ],
        "arts_humanities": [
            "humanities", "history", "linguistics", "literature",
            "philosophy", "cultural studies", "arts", "music", "archaeology"
        ],
    },

    # ── AXIS 2: How is research done? ──
    "methods": {
        "survey": [
            "survey", "questionnaire", "interview", "focus group"
        ],
        "randomized_controlled": [
            "randomized", "rct", "controlled trial", "experimental design"
        ],
        "computational": [
            "computational", "simulation", "modeling", "algorithm",
            "machine learning", "deep learning", "neural network", "data-driven"
        ],
        "qualitative": [
            "qualitative", "ethnograph", "case study", "grounded theory", "thematic"
        ],
        "longitudinal": [
            "longitudinal", "cohort", "follow-up", "prospective", "panel study"
        ],
        "meta_analysis": [
            "meta-analysis", "systematic review", "meta analysis"
        ],
        "mixed_methods": [
            "mixed methods", "mixed-methods"
        ],
        "observational": [
            "observational", "cross-sectional", "retrospective"
        ],
    },

    # ── AXIS 3: Who is studied/served? ──
    "populations": {
        "underserved_communities": [
            "underserved", "disadvantaged", "low-income", "poverty",
            "marginalized", "underrepresented", "under-resourced",
            "trafficking victim",
            "victim identification",  
            "victim service",         
            "service provision",       
        ],
        "rural":          ["rural", "remote", "frontier", "non-urban"],
        "minority":       ["minority", "racial", "ethnic", "indigenous",
                           "tribal", "hispanic", "african american", "black",
                           "native american"],
        "youth_children": ["youth", "children", "adolescent", "pediatric",
                           "juvenile", "infant", "minor"],
        "elderly":        ["elderly", "older adult", "aging population", "geriatric"],
        "veterans":       ["veteran", "military", "armed forces", "service member"],
        "women":          [
            "women", "gender-based", "female", "maternal", "pregnancy",
            "human trafficking", "sex trafficking",       
            "gender violence", "domestic violence", "sexual exploitation",
        ],
        "persons_with_disabilities": [
            "disability", "disabilities", "disabled", "impairment", "accessibility",
        ],
    },

    # ── AXIS 4: What is the funder's goal? ──
    "sponsor_themes": {
        "workforce_development": [
            "workforce", "job training", "employment", "career",
            "apprenticeship", "upskilling", "vocational",
        ],
        "equity_inclusion": [
            "equity", "inclusion", "diversity", "belonging",
            "dei", "equal opportunity", "broadening participation",
            "disparities",  
        ],
        "innovation": [
            "innovation", "entrepreneurship", "commercialization",
            "startup", "technology transfer",
        ],
        "capacity_building": [
            "capacity building", "institutional capacity",
            "collaborative", "collaboration", "task force",
            "develop and expand", "multidisciplinary",
            "service provision",
        ],
        "community_engagement": [
            "community engagement", "community-based", "participatory",
            "outreach", "partnership", "stakeholder",
            "victim service", "service organization", "coordinated response",
        ],
        "national_security": [
            "national security", "defense", "homeland",
            "cybersecurity workforce",
        ],
    }
}


NEGATION_PHRASES = [
    r"other than",
    r"not eligible",
    r"ineligible",
    r"excluding",
    r"except for",
    r"except\s+\w+\s+for",
    r"does not include",
    r"not include",
    r"shall not",
    r"are not",
    r"not available",
    r"not apply",
    r"not eligible to apply",
    r"not considered",
]

# Pre-compile for speed
_NEGATION_RE = re.compile(
    '|'.join(NEGATION_PHRASES),
    re.IGNORECASE
)


def is_negated(text: str, match_start: int, lookback: int = 80) -> bool:
    """
    Check if the keyword match at match_start is preceded by a negation phrase.

    Looks backward up to `lookback` characters from the match start.
    Returns True if a negation phrase is found in that window.

    Example:
      text = "...other than institutions of higher education..."
      match_start = position of 'higher education'
      lookback window: "...other than institutions of "
      → 'other than' found → returns True → suppress tag
    """
    window_start = max(0, match_start - lookback)
    preceding = text[window_start:match_start]
    return bool(_NEGATION_RE.search(preceding))

def apply_tags(raw_text: str, ontology: dict = None) -> dict:
    """
    Scan text against ONTOLOGY using word-boundary regex.

    Returns:
        dict: { category: [matched_tag_names] }
    """
    if ontology is None:
        ontology = ONTOLOGY
    
    text_lower = raw_text.lower()
    
    result = {}
    for category, tags in ontology.items():
        matched = []
        for tag_name, keywords in tags.items():
            tag_fired = False
            for kw in keywords:
                pattern = r'\b' + re.escape(kw.lower()) + r'\b'
                for m in re.finditer(pattern, text_lower):
                  if not is_negated(text_lower, m.start(), lookback=80):
                      matched.append(tag_name)
                      tag_fired = True
                      break
                if tag_fired:
                  break
        result[category] = matched
    return result


# ── Pipeline Orchestrator & Export ────────────────────────────────────────────


def build_foa_record(url: str) -> dict:
    """
    Full pipeline:
    1. Ingest from web
    2. Build tag corpus from all text fields
    3. Apply semantic tags
    4. Clean up internal fields
    5. Return final record
    """
    # Step 1: Ingest
    raw = scrape_foa(url)

    # Step 2: Build tag corpus
    # Combine: title + description + eligibility + raw page text
    # We use title + description + eligibility even though they're
    # subsets of raw_text, because they're cleaner/more focused
    raw_text = raw.pop("_raw_text", "")
    tag_corpus = " ".join(filter(None, [
        raw.get("title", ""),
        raw.get("description", ""),
        raw.get("eligibility", ""),
        raw_text[:5000]  # Cap to first 5000 chars of full page
    ]))

    # Step 3: Apply semantic tags
    raw["tags"] = apply_tags(tag_corpus)

    # Step 4: Add metadata
    raw["ingested_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return raw


def export_json(record: dict, out_dir: str):
    """Export full nested record to JSON."""
    path = os.path.join(out_dir, "foa.json")
    with open(path, "w", encoding="utf-8") as f:
        # indent=2: human-readable formatting
        # ensure_ascii=False: preserve Unicode characters
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f"[OK] JSON → {path}")

def export_csv(record: dict, out_dir: str):
    """
    Export as flat CSV.

    Problem: CSV is flat (no nesting), but our record has:
    - award_range: {min: 100000, max: 500000}  → 2 columns
    - tags: {research_domains: [...], ...}     → 4 columns

    Solution: Flatten everything.
    tags → one column per category, values joined with ';'
    """
    flat = {
        "foa_id":       record.get("foa_id", ""),
        "title":        record.get("title", ""),
        "agency":       record.get("agency", ""),
        "open_date":    record.get("open_date", ""),
        "close_date":   record.get("close_date", ""),
        # Cap long text at 500 chars for CSV readability
        "eligibility":  (record.get("eligibility") or "")[:500],
        "description":  (record.get("description") or "")[:500],
        "source_url":   record.get("source_url", ""),
        "ingested_at":  record.get("ingested_at", ""),
    }

    # Flatten award_range
    ar = record.get("award_range") or {}
    flat["award_min"] = ar.get("min", "")
    flat["award_max"] = ar.get("max", "")

    # Flatten tags: e.g. tags_research_domains = "health_biomedical;computer_science"
    tags = record.get("tags", {})
    for category in ONTOLOGY:
        flat[f"tags_{category}"] = ";".join(tags.get(category, []))

    path = os.path.join(out_dir, "foa.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(flat)
    print(f"[OK] CSV  → {path}")


def main_pipeline(test_url: str, out_dir: str) -> None:
    """Run the full FOA pipeline for a single URL.

    Ingests the FOA, applies tags, exports JSON and CSV to OUT_DIR,
    and prints a human-readable summary to stdout.

    Args:
        test_url: A Grants.gov or NSF funding opportunity URL.
        out_dir: Output directory for exported files.
    """
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)

    # Run the full pipeline
    record = build_foa_record(test_url)

    # Export
    export_json(record, out_dir)
    export_csv(record, out_dir)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FOA pipeline runner")
    parser.add_argument("--url", required=True, help="Grants.gov or NSF FOA URL")
    parser.add_argument(
        "--out_dir",
        default="./out",
        help="Output directory for foa.json and foa.csv (default: ./out)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main_pipeline(args.url, args.out_dir)

