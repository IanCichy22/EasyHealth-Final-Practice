"""
Call list booking-rate app (single file).

Block 1: CSV parser (pandas)            <- this block
Block 2: booking-rate math              <- next
Block 3: Streamlit UI + actionables     <- last
"""

import datetime as dt

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------
# BLOCK 1: CSV PARSER
# ---------------------------------------------------------------

EXPECTED_COLUMNS = [
    "call_date",
    "scheduler",
    "outreach_list",
    "member_id",
    "disposition",
    "booked",
]

ALLOWED_DISPOSITIONS = [
    "booked",
    "no_answer",
    "not_interested",
    "callback_requested",
    "bad_number",
]

REQUIRED_NOT_NULL = ["call_date", "scheduler", "outreach_list", "booked"]

DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d"]  # 12/8/2026 or 2026-12-08
MEMBER_ID_PATTERN = r"^M\d+$"


def parse_dates(series):
    """Parse each date with the first matching format. Unparseable -> NaT."""
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        still_missing = result.isna()
        result[still_missing] = pd.to_datetime(
            series[still_missing], format=fmt, errors="coerce"
        )
    return result


def parse_call_list(source):
    """
    Read a call-list CSV (file path or file-like object, e.g. a Streamlit
    UploadedFile) and return a typed DataFrame.

    Rows with a blank call_date, scheduler, outreach_list or booked are
    dropped. Returns (dataframe, number_of_dropped_rows).

    Raises ValueError listing every problem found (with file row numbers)
    if the headers or any remaining cell fail validation.
    """
    # Read everything as text so every conversion is done (and checked) here.
    # keep_default_na=False keeps blank cells as "" so they can be flagged.
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()

    if df.empty:
        raise ValueError("CSV has a header but no data rows.")

    # --- headers: must match exactly (order is enforced below) ---
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    unexpected = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Bad column headers. Missing: {missing or 'none'}. "
            f"Unexpected: {unexpected or 'none'}. "
            f"Expected exactly: {EXPECTED_COLUMNS}"
        )
    df = df[EXPECTED_COLUMNS]

    # strip stray whitespace from every cell
    df = df.apply(lambda col: col.str.strip())

    # --- check every row against each rule ---
    parsed_dates = parse_dates(df["call_date"])
    booked_lower = df["booked"].str.lower()
    booked_ok = booked_lower.isin(["yes", "no"])
    disposition_ok = df["disposition"].isin(ALLOWED_DISPOSITIONS)

    # (reason, mask of rows that break it). Order matters: a row is counted
    # under the first reason that catches it.
    rules = [
        ("null required field",
         (df[REQUIRED_NOT_NULL] == "").any(axis=1)),
        ("null member_id or disposition",
         (df["member_id"] == "") | (df["disposition"] == "")),
        ("invalid call_date",
         parsed_dates.isna()),
        ("invalid member_id",
         ~df["member_id"].str.match(MEMBER_ID_PATTERN)),
        ("invalid disposition",
         ~disposition_ok),
        ("invalid booked (not yes/no)",
         ~booked_ok),
        ("disposition and booked disagree",
         disposition_ok & booked_ok
         & ((df["disposition"] == "booked") != (booked_lower == "yes"))),
    ]

    # --- drop bad rows, and count drops per reason ---
    drop_reasons = {}
    to_drop = pd.Series(False, index=df.index)
    for reason, mask in rules:
        drop_reasons[reason] = int((mask & ~to_drop).sum())
        to_drop = to_drop | mask

    dropped_count = int(to_drop.sum())
    keep = ~to_drop
    df = df[keep]
    parsed_dates = parsed_dates[keep]
    booked_lower = booked_lower[keep]

    # --- build the typed output ---
    clean = pd.DataFrame({
        "call_date": parsed_dates,
        "scheduler": df["scheduler"].astype("string"),
        "outreach_list": df["outreach_list"].astype("string"),
        "member_id": df["member_id"].astype("string"),
        "disposition": pd.Categorical(df["disposition"], categories=ALLOWED_DISPOSITIONS),
        "booked": booked_lower.map({"yes": True, "no": False}).astype(bool),
    })
    return clean, dropped_count, drop_reasons


# ---------------------------------------------------------------
# BLOCK 2: BOOKING-RATE MATH
# ---------------------------------------------------------------

def add_week_start(calls):
    """Add a week_start column: the Monday of each call's week."""
    calls = calls.copy()
    calls["week_start"] = calls["call_date"] - pd.to_timedelta(
        calls["call_date"].dt.weekday, unit="D"
    )
    return calls


def build_rate_table(calls, key):
    """
    Booking rate per `key` (e.g. "scheduler" or "outreach_list") for each week.

    Columns:
      - one week_of_YYYY-MM-DD column per week (booking rate = booked / calls)
      - change_pct: % change from the first week to the last week
        (a negative value is a drop)

    Rows are sorted with the biggest drop at the top; rows with no change
    value (only one week, or a zero first-week rate) go to the bottom.
    """
    weekly_rates = calls.groupby([key, "week_start"])["booked"].mean()
    table = weekly_rates.unstack("week_start")

    week_starts = sorted(table.columns)
    table = table[week_starts]
    table.columns = [f"week_of_{w:%Y-%m-%d}" for w in week_starts]

    first_col, last_col = table.columns[0], table.columns[-1]
    if len(table.columns) > 1:
        first_rate = table[first_col].where(table[first_col] != 0)  # avoid divide-by-zero
        table["change_pct"] = (table[last_col] - table[first_col]) / first_rate * 100
    else:
        table["change_pct"] = float("nan")

    table = table.sort_values("change_pct", ascending=True, na_position="last")
    return table


def build_actionables(scheduler_table, outreach_table):
    """
    Two copy-ready paragraphs based on the biggest drop in each table
    (the top row, since tables are sorted biggest drop first).
    """
    week_cols = [c for c in scheduler_table.columns if c.startswith("week_of_")]
    if len(week_cols) < 2:
        return "Not enough weeks of data to measure a change in booking rate."

    first_col, last_col = week_cols[0], week_cols[-1]
    first_date = dt.datetime.strptime(first_col[len("week_of_"):], "%Y-%m-%d")
    last_date = dt.datetime.strptime(last_col[len("week_of_"):], "%Y-%m-%d")
    first_label = first_date.strftime("%m/%d/%Y")
    last_label = last_date.strftime("%m/%d/%Y")
    next_label = (last_date + dt.timedelta(days=7)).strftime("%m/%d/%Y")

    def drop_sentence(name, row):
        """Shared evidence sentence: rates and % change, first week to last."""
        change = row["change_pct"]
        return (
            f"{name}'s booking rate changed {change:+.1f}%, from "
            f"{row[first_col] * 100:.1f}% in the week of {first_label} to "
            f"{row[last_col] * 100:.1f}% in the week of {last_label}."
        )

    s_name, s_row = scheduler_table.index[0], scheduler_table.iloc[0]
    o_name, o_row = outreach_table.index[0], outreach_table.iloc[0]

    if pd.isna(s_row["change_pct"]):
        scheduler_para = (
            f"No booking rate change could be measured for {s_name} "
            f"(the week of {first_label} rate was 0%)."
        )
    elif s_row["change_pct"] >= 0:
        scheduler_para = (
            f"No scheduler's booking rate dropped between the week of {first_label} "
            f"and the week of {last_label}, so no coaching is flagged this week."
        )
    else:
        scheduler_para = (
            f"Please coach {s_name}, the scheduler with the largest drop in booking rate. "
            + drop_sentence(s_name, s_row)
            + f" Please review {s_name}'s booking rate change for the week of "
            f"{next_label} and confirm whether the coaching has improved it."
        )

    if pd.isna(o_row["change_pct"]):
        outreach_para = (
            f"No booking rate change could be measured for the {o_name} outreach list "
            f"(the week of {first_label} rate was 0%)."
        )
    elif o_row["change_pct"] >= 0:
        outreach_para = (
            f"No outreach list's booking rate dropped between the week of {first_label} "
            f"and the week of {last_label}, so no data review is flagged this week."
        )
    else:
        outreach_para = (
            f"Please ask the data team to investigate whether the {o_name} outreach list, "
            f"which had the largest drop in booking rate, has gone stale, and to refresh "
            f"its numbers if so. " + drop_sentence(o_name, o_row)
            + f" Please ask the data team to track the booking rate for the {o_name} "
            f"outreach list for the week of {next_label}."
        )

    return scheduler_para + "\n\n" + outreach_para


# ---------------------------------------------------------------
# BLOCK 3: STREAMLIT APP
# Run with:  streamlit run call_list_app.py
# ---------------------------------------------------------------

def show_results(uploaded_file):
    """Parse the uploaded CSV and display the counts, date range and tables."""
    try:
        calls, dropped, drop_reasons = parse_call_list(uploaded_file)
    except ValueError as err:
        st.error(str(err))
        return

    accepted = len(calls)
    if accepted == 0:
        st.error(f"No usable rows. {dropped} row(s) were rejected.")
        return

    calls = add_week_start(calls)
    start, end = calls["call_date"].min(), calls["call_date"].max()

    # very small summary line: total rows, accepted/rejected, date range
    st.markdown(
        f'<span style="font-size:10px;color:gray">'
        f'Rows: {accepted + dropped} total ({accepted} accepted, {dropped} rejected) '
        f'&middot; Dates: {start:%m/%d/%Y} to {end:%m/%d/%Y}'
        f'</span>',
        unsafe_allow_html=True,
    )

    scheduler_table = build_rate_table(calls, "scheduler")
    outreach_table = build_rate_table(calls, "outreach_list")

    st.subheader("Actionables")
    st.code(build_actionables(scheduler_table, outreach_table),
            language=None, wrap_lines=True)


st.set_page_config(page_title="Call list booking rates")
st.title("Call list booking rates")

uploaded = st.file_uploader("Drop a call list CSV here", type=["csv"])
if uploaded is not None:
    show_results(uploaded)
