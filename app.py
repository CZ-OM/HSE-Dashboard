import io
import re
from difflib import SequenceMatcher

import pandas as pd
import streamlit as st

YES = {"yes", "y"}
NO = {"no", "n"}
NA = {"na", "n/a", "n\\a", "n.a", "n.a.", "not applicable"}
STD = ["Yes", "No", "NA", "Not answered"]
OTHER = "Other value"  # measurements / free text such as "1.5 mtr"
STOP = {"the", "and", "are", "for", "with", "any", "all", "does", "have", "has", "can", "that",
        "this", "from", "per", "site", "there", "provided", "available"}
MATCH_MIN = 0.05   # below this a question is left unmatched
CHECK_BELOW = 40   # score % below which a match is flagged for review

st.set_page_config(page_title="HSE Form Dashboard", layout="wide")


def norm(x) -> str:
    return " ".join(str(x).split())


def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    seen: dict[str, int] = {}
    cols = []
    for c in df.columns:
        base = norm(c) or "Column"
        seen[base] = seen.get(base, 0) + 1
        cols.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    df.columns = cols
    return df


@st.cache_data(show_spinner=False)
def load_workbook(data: bytes) -> dict:
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    return {name: clean_cols(df) for name, df in sheets.items() if df.shape[1] > 0}


def clean_answer(v) -> str:
    if pd.isna(v):
        return "Not answered"
    s = norm(v)
    if not s:
        return "Not answered"
    low = s.lower()
    if low in YES:
        return "Yes"
    if low in NO:
        return "No"
    if low in NA:
        return "NA"
    return s


@st.cache_data(show_spinner=False)
def to_xlsx(df: pd.DataFrame, sheet: str) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet)
    return buf.getvalue()


def pick(label, cols, wanted, fallback=0):
    lower = [c.lower() for c in cols]
    idx = lower.index(wanted.lower()) if wanted.lower() in lower else min(fallback, max(0, len(cols) - 1))
    return st.selectbox(label, cols, index=idx)


# ------------------- question matching (long form text -> short form) -------------------
def stem(text: str) -> str:
    """Question sentence only: drops numbering and the 'Note: Safe/Unsafe' part."""
    s = re.split(r"\bNote\b|[✅❌⚪⬜]", norm(text))[0]
    return re.sub(r"^\W*\d+\.\s*", "", s).strip().lower()


def prep_text(text: str) -> tuple[str, set[str]]:
    s = stem(text)
    return s, {w for w in re.findall(r"[a-z0-9]+", s) if len(w) > 2 and w not in STOP}


def similarity(qa: tuple[str, set[str]], qb: tuple[str, set[str]]) -> float:
    """Blend of character similarity and typo-tolerant word overlap (0 to 1)."""
    sa, wa = qa
    sb, wb = qb
    seq = SequenceMatcher(None, sa, sb).ratio()
    if not wa or not wb:
        return 0.4 * seq
    hits = sum(
        1 for x in wa
        if any(x == y or (x[0] == y[0] and SequenceMatcher(None, x, y).ratio() >= 0.8) for y in wb)
    )
    return 0.4 * seq + 0.6 * hits / min(len(wa), len(wb))


@st.cache_data(show_spinner="Matching questions to short forms...")
def match_questions(questions: tuple, olds: tuple):
    """Order-preserving best alignment of form questions to the mapping-sheet rows."""
    n, m = len(questions), len(olds)
    q_prep = [prep_text(q) for q in questions]
    o_prep = [prep_text(o[0]) for o in olds]
    sim = [[similarity(qp, op) for op in o_prep] for qp in q_prep]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            if sim[i - 1][j - 1] >= MATCH_MIN:
                best = max(best, dp[i - 1][j - 1] + sim[i - 1][j - 1] - MATCH_MIN + 0.01)
            dp[i][j] = best
    match, i, j = {}, n, m
    while i > 0 and j > 0:
        if dp[i][j] == dp[i - 1][j]:
            i -= 1
        elif dp[i][j] == dp[i][j - 1]:
            j -= 1
        else:
            match[i - 1] = (j - 1, sim[i - 1][j - 1])
            i, j = i - 1, j - 1
    return match


@st.cache_data(show_spinner=False)
def build_dataset(
    resp: pd.DataFrame,
    date_col: str,
    eng_col: str,
    site_col: str,
    sid_col: str,
    q_cols: tuple[str, ...],
    shorts_items: tuple[tuple[str, str], ...],
    qnum_items: tuple[tuple[str, int], ...],
    dayfirst: bool,
):
    shorts = dict(shorts_items)
    qnum = dict(qnum_items)
    raw = resp[date_col]
    if pd.api.types.is_datetime64_any_dtype(raw):
        dates = raw
        date_check = None
    else:
        dates = pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst)
        i0 = raw.first_valid_index()
        date_check = (
            f"Date check: '{raw[i0]}' is read as {dates[i0]:%d %b %Y}"
            if i0 is not None and pd.notna(dates[i0])
            else None
        )

    wide = resp[[date_col, eng_col, site_col, sid_col] + list(q_cols)].copy()
    wide.columns = ["Date", "Engineer", "Site Name", "Station ID"] + list(q_cols)
    wide["Date"] = dates
    for col in ["Engineer", "Site Name", "Station ID"]:
        uniq = wide[col].dropna().unique()
        wide[col] = wide[col].map({v: norm(v) for v in uniq}).fillna("")
    wide = wide[wide["Engineer"] != ""].copy()
    if wide.empty:
        return None, {}, (), date_check

    # same engineer typed with different case/spacing -> one name (most common spelling)
    key = wide["Engineer"].str.casefold()
    wide["Engineer"] = key.map(wide.groupby(key)["Engineer"].agg(lambda s: s.mode().iat[0]))
    wide["_row"] = wide.index
    wide["Month"] = wide["Date"].dt.strftime("%b %Y")
    wide["Date_str"] = wide["Date"].dt.strftime("%d-%m-%Y")

    counts = wide.groupby("Engineer")["_row"].nunique().to_dict()
    valid_dates = wide["Date"].dropna()
    global_date_range = (
        (valid_dates.min().date(), valid_dates.max().date())
        if not valid_dates.empty
        else (None, None)
    )

    long = wide.melt(
        id_vars=["_row", "Date", "Date_str", "Month", "Engineer", "Site Name", "Station ID"],
        value_vars=list(q_cols),
        var_name="Form question",
        value_name="Answer",
    )
    long["Short Question"] = long["Form question"].map(shorts)
    long["Q#"] = long["Form question"].map(qnum)
    uniq_ans = long["Answer"].unique()
    long["Answer"] = long["Answer"].map({v: clean_answer(v) for v in uniq_ans})
    long["Group"] = long["Answer"].where(long["Answer"].isin(STD), OTHER)
    return long, counts, global_date_range, date_check


# ================================= Main =================================
st.title("HSE Form Dashboard")
uploaded = st.file_uploader("Upload the HSE Excel workbook (responses + question short-form sheet)", type=["xlsx"])
if not uploaded:
    st.info("Upload the workbook to begin. Everything else is automatic.")
    st.stop()

try:
    sheets = load_workbook(uploaded.getvalue())
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()
names = list(sheets)
if not names:
    st.error("The uploaded workbook has no non-empty sheets.")
    st.stop()

# ---- auto-detected setup (change only if wrong) ----
with st.expander("Setup (auto-detected, change only if wrong)"):
    resp_name = st.selectbox("Responses sheet", names, index=names.index(max(names, key=lambda n: sheets[n].shape[1])))
    resp = sheets[resp_name]
    cols = list(resp.columns)
    a, b, c, d = st.columns(4)
    with a:
        date_col = pick("Date column", cols, "Start time")
    with b:
        eng_col = pick("Engineer column", cols, "Name of the Inspector", 1)
    with c:
        site_col = pick("Site name column", cols, "Site Name", 2)
    with d:
        sid_col = pick("Station ID column", cols, "Site Station Id Number", 3)

    map_options = ["(none)"] + [n for n in names if n != resp_name and sheets[n].shape[1] >= 2]
    map_name = st.selectbox("Question short-form sheet", map_options, index=1 if len(map_options) > 1 else 0)
    olds = ()
    if map_name != "(none)":
        mdf = sheets[map_name]
        mcols = list(mdf.columns)
        short_default = next((x for x in mcols if "short" in x.lower()), mcols[min(1, len(mcols) - 1)])
        long_default = next((x for x in mcols if x != short_default), mcols[0])
        e1, e2 = st.columns(2)
        with e1:
            long_c = pick("Long description column", mcols, long_default)
        with e2:
            short_c = pick("Short form column", mcols, short_default)
        olds = tuple(
            (norm(x), norm(y)) for x, y in zip(mdf[long_c], mdf[short_c]) if pd.notna(x) and pd.notna(y)
        )
    order = st.radio("If dates are text, '8-7-26' means", ["8 July 2026 (day first)", "7 Aug 2026 (month first)"])

if len({date_col, eng_col, site_col, sid_col}) < 4:
    st.error("Date, Engineer, Site Name and Station ID must be four different columns.")
    st.stop()

# ---- question columns = columns after Station ID (very short headers like 'Column' skipped) ----
after = cols[cols.index(sid_col) + 1:]
q_cols = [c for c in after if len(c) >= 10]
if not q_cols:
    st.error("No question columns found after the Station ID column.")
    st.stop()

# ---- auto-match to short forms; the table is editable for corrections ----
match = match_questions(tuple(q_cols), olds) if olds else {}
rows = []
for i, q in enumerate(q_cols):
    if i in match:
        j, score = match[i]
        rows.append({"Q#": i + 1, "Form question": q, "Matched description": olds[j][0],
                     "Score %": round(score * 100), "Short Form": olds[j][1]})
    else:
        rows.append({"Q#": i + 1, "Form question": q, "Matched description": "",
                     "Score %": 0, "Short Form": stem(q)[:60].capitalize()})
report = pd.DataFrame(rows)
need_check = int((report["Score %"] < CHECK_BELOW).sum())
with st.expander(f"Question matching report ({need_check} of {len(report)} need a check)", expanded=False):
    st.caption("Matching uses text similarity and question order. Low-score rows are the ones to verify. "
               "Edit any Short Form below; the dashboard updates immediately. Clear a cell to hide that question.")
    edited = st.data_editor(
        report, hide_index=True, use_container_width=True,
        disabled=["Q#", "Form question", "Matched description", "Score %"],
        key=f"match_{abs(hash((tuple(q_cols), olds)))}",
    )

shorts = {r["Form question"]: norm(r["Short Form"]) for _, r in edited.iterrows()
          if pd.notna(r["Short Form"]) and norm(r["Short Form"])}
qnum = {r["Form question"]: int(r["Q#"]) for _, r in edited.iterrows()}
q_cols = [q for q in q_cols if q in shorts]
if not q_cols:
    st.warning("All questions are hidden. Fill at least one Short Form in the matching report.")
    st.stop()

# ---- clean & melt (cached across filter interactions) ----
long, counts, global_date_range, date_check = build_dataset(
    resp,
    date_col,
    eng_col,
    site_col,
    sid_col,
    tuple(q_cols),
    tuple(shorts.items()),
    tuple(qnum.items()),
    order.endswith("(day first)"),
)
if date_check:
    st.caption(date_check)
if long is None:
    st.info("No rows with an engineer name.")
    st.stop()

# ---- engineer search ----
engineer = st.selectbox("Search engineer name (type to search)", sorted(counts), index=None,
                        placeholder=f"All engineers ({len(counts)} found — type or select to filter)",
                        format_func=lambda e: f"{e}  ({counts[e]} entries)")

eng = long if engineer is None else long[long["Engineer"] == engineer]
total_entries = sum(counts.values()) if engineer is None else counts[engineer]

with st.sidebar:
    st.header("Filters")
    newest = st.radio("Sort by date", ["Newest first", "Oldest first"]) == "Newest first"
    present_groups = set(eng["Group"].unique())
    options = [x for x in STD + [OTHER] if x in present_groups]
    chosen = st.multiselect("Answer", options, default=options)
    search = st.text_input("Search short question")

    valid = eng["Date"].dropna()
    start_date, end_date = None, None
    if not valid.empty and global_date_range[0] is not None:
        eng_min = valid.min().date()
        eng_max = valid.max().date()
        g_min, g_max = global_date_range
        st.subheader("Date range")
        st.caption(f"Available: {eng_min:%d-%m-%Y} to {eng_max:%d-%m-%Y}")
        start_date = st.date_input("From date", value=eng_min, min_value=g_min, max_value=g_max, key=f"from_{engineer}")
        end_date = st.date_input("To date", value=eng_max, min_value=g_min, max_value=g_max, key=f"to_{engineer}")

mask = eng["Group"].isin(chosen)
if search:
    mask &= eng["Short Question"].str.contains(search, case=False, na=False, regex=False)
if start_date and end_date:
    if start_date > end_date:
        st.sidebar.error("'From date' cannot be later than 'To date'.")
        mask = mask & False
    elif not valid.empty and (start_date != valid.min().date() or end_date != valid.max().date()):
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        mask &= eng["Date"].notna() & (eng["Date"] >= start_ts) & (eng["Date"] < end_ts)
filtered = eng[mask].sort_values(["Date", "_row", "Q#"], ascending=[not newest, not newest, True], na_position="last")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total entries", total_entries)
c2.metric("Filtered entries", int(filtered["_row"].nunique()))
c3.metric("Unique Station IDs", int(filtered["Station ID"][filtered["Station ID"] != ""].nunique()))
c4.metric("Rows shown (after filters)", len(filtered))

view = filtered[["Q#", "Date_str", "Engineer", "Site Name", "Station ID", "Short Question", "Answer"]].rename(
    columns={"Date_str": "Date"}
)
pd.set_option("styler.render.max_elements", max(262144, int(view.size)))
styler = view.style
apply_fn = styler.map if hasattr(styler, "map") else styler.applymap
styled = apply_fn(lambda v: "background-color: #f8d7da; color: #842029" if v == "No" else "", subset=["Answer"])
st.dataframe(styled, use_container_width=True, hide_index=True)
st.download_button("Download filtered result (Excel)", data=to_xlsx(view, "HSE"),
                   file_name=f"HSE_{engineer or 'all'}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")