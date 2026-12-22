#!/usr/bin/env python3
"""
Downloads US macro data that moves gold and writes two files (separator ","):

1) macro_events.csv - one row per event since START: what was announced and what was expected
   datetime_utc    time of the announcement (UTC)
   event           fed_rate  = Fed statement: 8 scheduled meetings a year + unscheduled statements
                   cpi, core_cpi = US inflation, monthly change in % (published at 8:30 New York time)
   actual          fed_rate: new upper bound of the target range, %; cpi: published change, %
   forecast        what was expected just before the announcement
   previous        value before this announcement
   surprise        actual - forecast. Positive = higher rate / inflation than expected (usually bad for gold)
   surprise_broad  fed_rate only: surprise about the rate path over about a year ahead, percentage points
                   (it also reacts to the text of the statement, not only to the rate itself)
   unscheduled     1 = Fed statement outside the scheduled meetings: the emergency cuts of March 2020, but
                   also announcements that did not change the rate

   fed_rate: `surprise` is measured, not `forecast`: it is the change in fed funds futures in the
   30 minutes around the statement (MP1), and forecast = actual - surprise.
   cpi: forecast is the last Cleveland Fed nowcast before the release (a model, not a survey of analysts).
   Nonfarm payrolls are not included: no free source with forecasts was found.

2) us_yields.csv - one row per trading day
   us_2y, us_10y_real   2-year Treasury yield and real (inflation-protected) 10-year yield, %
   fed_rate             upper bound of the Fed target range in force that day, %
   Yields are taken at the END of the US trading day. For gold prices at 08:00 UTC use the row of the
   PREVIOUS day, otherwise the feature looks into the future.

Sources:
  Fed surprises: US Monetary Policy Event-Study Database, San Francisco Fed (Acosta et al., 2025,
                 FRBSF Working Paper 2025-30)
  CPI:           Inflation Nowcasting, Cleveland Fed
  Yields, rate:  FRED, series DGS2, DFII10, DFEDTARU

Run: python3 fetch_macro_data.py
"""

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import requests

START = "2016-12-09"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd=2016-11-01"
USMPD = "https://www.frbsf.org/wp-content/uploads/USMPD.xlsx"
MPS = "https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises.zip"
NOWCAST = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json"
CPI_SERIES = {"cpi": ("CPI Inflation", "Actual CPI Inflation"),
              "core_cpi": ("Core CPI Inflation", "Actual Core CPI Inflation")}
EVENT_COLS = ["datetime_utc", "event", "actual", "forecast", "previous", "surprise", "surprise_broad", "unscheduled"]
X = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def download(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.content


def fred(series):
    s = pd.read_csv(io.BytesIO(download(FRED.format(series))), index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def read_sheet(content, sheet):
    """One sheet of an .xlsx file as a table of strings (no openpyxl needed)."""
    z = zipfile.ZipFile(io.BytesIO(content))
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).iter(X + "sheet")]
    rows = []
    for row in ET.fromstring(z.read(f"xl/worksheets/sheet{names.index(sheet) + 1}.xml")).iter(X + "row"):
        cells = {}
        for c in row.iter(X + "c"):
            v = c.find(X + "v")
            text = "".join(t.text or "" for t in c.iter(X + "t")) if v is None else v.text   # text cells are inline
            cells[re.match("[A-Z]+", c.get("r"))[0]] = text
        rows.append(cells)
    return pd.DataFrame(rows[1:]).rename(columns=rows[0])


def to_utc(local):
    return local.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)


def fed_events(rate):
    d = read_sheet(download(USMPD), "Statements")
    d = d.assign(**{c: pd.to_numeric(d[c], errors="coerce") for c in ("date_time", "MP1", "Unscheduled")})
    local = (pd.Timestamp("1899-12-30") + pd.to_timedelta(d["date_time"], unit="D")).dt.round("min")
    day = local.dt.normalize()
    mps = pd.read_csv(zipfile.ZipFile(io.BytesIO(download(MPS))).open("mps.csv"), parse_dates=["Date"], na_values="NA")
    out = pd.DataFrame({"datetime_utc": to_utc(local), "event": "fed_rate",
                        # a new rate is in force from the next day
                        "actual": rate.reindex(day + pd.Timedelta("1D"), method="ffill").to_numpy(),
                        "previous": rate.reindex(day - pd.Timedelta("1D"), method="ffill").to_numpy(),
                        "surprise": d["MP1"], "unscheduled": d["Unscheduled"].astype(int),
                        "surprise_broad": day.map(mps.set_index("Date")["STMT"])})
    out["forecast"] = out["actual"] - out["surprise"]
    return out


def cpi_events():
    rows = []
    for chart in json.loads(download(NOWCAST)):
        year, month = map(int, chart["chart"]["subcaption"].split("-"))
        labels = [c["label"] for c in chart["categories"][0]["category"] if re.fullmatch(r"\d\d/\d\d", c["label"])]
        data = {s["seriesname"]: [v.get("value", "") for v in s["data"]] for s in chart["dataset"]}
        for event, (nowcast, actual) in CPI_SERIES.items():
            published = [i for i, v in enumerate(data[actual]) if v != ""]
            if not published:
                continue
            i = published[0]
            before = [v for v in data[nowcast][:i] if v != ""]
            m, dd = map(int, labels[i].split("/"))
            rows.append({"local": pd.Timestamp(year + (m < month), m, dd, 8, 30), "event": event,
                         "actual": float(data[actual][i]), "forecast": float(before[-1]) if before else None})
    d = pd.DataFrame(rows).sort_values("local")
    d["datetime_utc"] = to_utc(d["local"])
    d["previous"] = d.groupby("event")["actual"].shift()
    d["surprise"] = d["actual"] - d["forecast"]
    return d.drop(columns="local").assign(unscheduled=0)


def main():
    rate, y2, real = fred("DFEDTARU"), fred("DGS2"), fred("DFII10")
    ev = pd.concat([fed_events(rate), cpi_events()]).sort_values(["datetime_utc", "event"])
    ev = ev[ev["datetime_utc"] >= START][EVENT_COLS]
    num = ["actual", "forecast", "previous", "surprise", "surprise_broad"]
    ev[num] = ev[num].round(4) + 0.0
    ev.to_csv("macro_events.csv", index=False)
    print(f"macro_events.csv: {len(ev)} rows, {ev['event'].value_counts().to_dict()}, "
          f"{ev['datetime_utc'].min()} .. {ev['datetime_utc'].max()}")

    y = pd.DataFrame({"us_2y": y2, "us_10y_real": real}).dropna(how="all")
    y["fed_rate"] = rate.reindex(y.index, method="ffill")
    y = y[y.index >= START].rename_axis("date")
    y.to_csv("us_yields.csv")
    print(f"us_yields.csv: {len(y)} rows, {y.index.min().date()} .. {y.index.max().date()}, "
          f"empty {y.isna().sum().to_dict()}")


if __name__ == "__main__":
    main()
