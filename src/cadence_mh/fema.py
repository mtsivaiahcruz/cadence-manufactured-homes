"""FEMA registrations from Hurricane Michael by households living in mobile homes.

The source is OpenFEMA's Individuals and Households Program Valid Registrations
(v2): one row per household that applied for help in a declared county, had
damage from the storm, and applied within the registration period. Michael is
disaster 4399. The download keeps residence type M (mobile home) in each study
county, filtered by its 5-digit FIPS code, since the county name has a space
in it that the API doesn't match.

The build uses the counts to set a floor on each county's homes. Only households
that applied are counted, so a county's registrations can only undercount its
mobile homes. Each record also has the 2010 block group, inspected damage, and
whether the home was destroyed, which the Michael replay in step 9 uses.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Mapping

API_URL = "https://www.fema.gov/api/open/v2/IndividualsAndHouseholdsProgramValidRegistrations"
RECORDS_KEY = "IndividualsAndHouseholdsProgramValidRegistrations"
MICHAEL_DISASTER = 4399
MOBILE_HOME = "M"
PAGE_SIZE = 10_000
FEMA_DIR = Path("data") / "raw"


def fema_file(county_name: str, fema_dir: Path = FEMA_DIR) -> Path:
    return fema_dir / f"openfema_michael_{county_name.lower()}_mh.json"


def page_url(fips: str, skip: int = 0) -> str:
    """API address for one page of a county's mobile home registrations."""
    query = {
        "$filter": f"disasterNumber eq {MICHAEL_DISASTER} and fips eq '{fips}' "
        f"and residenceType eq '{MOBILE_HOME}'",
        "$inlinecount": "allpages",
        "$top": str(PAGE_SIZE),
        "$skip": str(skip),
    }
    return API_URL + "?" + urllib.parse.urlencode(query, quote_via=urllib.parse.quote, safe="$'")


def download(counties: Mapping[str, str], fema_dir: Path = FEMA_DIR) -> Dict[str, Path]:
    """Download each county's registrations (fips -> county name). Skips files already there."""
    fema_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for fips, name in counties.items():
        path = fema_file(name, fema_dir)
        paths[fips] = path
        if path.exists() and read_count(path) > 0:
            print(f"{path} already there, skipping")
            continue
        records, total, skip = [], None, 0
        while total is None or skip < total:
            with urllib.request.urlopen(page_url(fips, skip), timeout=600) as response:
                page = json.loads(response.read())
            total = page["metadata"]["count"]
            records.extend(page[RECORDS_KEY])
            skip += PAGE_SIZE
        page["metadata"]["skip"] = 0
        page[RECORDS_KEY] = records
        path.write_text(json.dumps(page))
        print(f"{name}: {len(records):,} mobile home registrations")
    return paths


def read_records(path: Path) -> list:
    return json.loads(Path(path).read_text())[RECORDS_KEY]


def read_count(path: Path) -> int:
    """Mobile home registrations in one county's file."""
    return sum(1 for record in read_records(path) if record.get("residenceType") == MOBILE_HOME)


def read_counts(counties: Mapping[str, str], fema_dir: Path = FEMA_DIR) -> Dict[str, int]:
    """Registrations by county FIPS, for the counties whose file is there."""
    return {fips: read_count(fema_file(name, fema_dir))
            for fips, name in counties.items() if fema_file(name, fema_dir).exists()}
