"""Download the inputs into data/: BTS T-100 segments for 2025, airport coordinates, Natural Earth roads."""
import http.cookiejar, os, re, urllib.parse, urllib.request, zipfile

T100 = "https://transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FMG&QO_fu146_anzr=Nv4%20Pn44vr45"
FILES = {"airports.csv": "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv",
         "ne_10m_roads.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_roads.geojson"}
COLS = "DEPARTURES_PERFORMED PAYLOAD FREIGHT MAIL DISTANCE RAMP_TO_RAMP AIR_TIME UNIQUE_CARRIER UNIQUE_CARRIER_NAME ORIGIN ORIGIN_COUNTRY DEST DEST_COUNTRY AIRCRAFT_TYPE AIRCRAFT_CONFIG YEAR MONTH CLASS".split()


def t100(year="2025"):
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    op.addheaders = [("User-Agent", "Mozilla/5.0")]
    html = op.open(T100, timeout=120).read().decode("utf8", "ignore")
    form = {n: v for n, v in re.findall(r'name="(__\w+)"[^>]*value="([^"]*)"', html)}
    form.update(cboGeography="All", cboYear=year, cboPeriod="All", chkDownloadZip="on", btnDownload="Download", **{c: "on" for c in COLS})
    open("data/t100.zip", "wb").write(op.open(T100, data=urllib.parse.urlencode(form).encode(), timeout=600).read())
    zipfile.ZipFile("data/t100.zip").extractall("data")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for name, url in FILES.items():
        urllib.request.urlretrieve(url, f"data/{name}"); print("saved", name)
    t100(); print("saved T-100")
