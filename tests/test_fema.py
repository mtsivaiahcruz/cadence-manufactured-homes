import json
import urllib.parse

from cadence_mh import fema


def _write(path, residence_types):
    records = [{"residenceType": kind, "fips": "12063"} for kind in residence_types]
    path.write_text(json.dumps({"metadata": {"count": len(records)}, fema.RECORDS_KEY: records}))


def test_page_url_filters_by_fips_and_mobile_home():
    url = fema.page_url("12063", skip=10_000)
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert query["$filter"] == ["disasterNumber eq 4399 and fips eq '12063' and residenceType eq 'M'"]
    assert query["$skip"] == ["10000"] and query["$top"] == ["10000"]
    assert "%20" in url and "+" not in url


def test_read_counts_counts_mobile_homes_in_files_that_exist(tmp_path):
    _write(fema.fema_file("Jackson", tmp_path), ["M", "M", "H"])
    counts = fema.read_counts({"12063": "Jackson", "12005": "Bay"}, tmp_path)
    assert counts == {"12063": 2}
