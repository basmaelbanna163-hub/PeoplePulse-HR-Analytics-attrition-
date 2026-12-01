from pathlib import Path
import json
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

# ============================================================
# PEOPLEPULSE | Workforce & retention
# ============================================================
st.set_page_config(page_title="PeoplePulse", page_icon="◉", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#0b1220;--panel:#111d30;--panel2:#16243a;--line:rgba(148,163,184,.15);--text:#edf4ff;--muted:#9eafc6;--teal:#35d6c5;--blue:#6ea8fe;--gold:#f5bd4f;--green:#4bd3a2;--red:#ff7185}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 12% 0%,rgba(53,214,197,.09),transparent 32%),radial-gradient(ellipse at 95% 8%,rgba(110,168,254,.09),transparent 30%),var(--bg);color:var(--text)}
[data-testid="stHeader"]{background:rgba(11,18,32,.82)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101c2e,#0d1727);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:var(--text)}
.block-container{padding-top:1.5rem;padding-bottom:3rem;max-width:1550px}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.035em}
.hero{padding:26px 29px;border:1px solid rgba(53,214,197,.22);border-radius:22px;background:linear-gradient(115deg,rgba(21,45,65,.96),rgba(17,29,48,.92) 58%,rgba(25,44,68,.94));box-shadow:0 18px 50px rgba(0,0,0,.18);margin-bottom:22px}
.eyebrow{color:var(--teal);font-size:11px;font-weight:800;letter-spacing:.17em;text-transform:uppercase}
.hero h1{font-size:32px;line-height:1.15;margin:8px 0;color:#f4f8ff}
.hero p{color:#aebed2;margin:0;font-size:14px;max-width:850px}
.section-kicker{color:var(--teal);font-size:11px;font-weight:800;letter-spacing:.13em;text-transform:uppercase;margin:10px 0 5px}
.section-title{font-family:'Manrope';font-size:20px;font-weight:800;color:#edf4ff;margin:0 0 14px}
.metric-card{background:linear-gradient(145deg,#172840,#111e31);border:1px solid var(--line);border-radius:17px;padding:16px 18px;min-height:112px;box-shadow:0 8px 26px rgba(0,0,0,.12)}
.metric-label{color:#9eafc6;font-size:12px;font-weight:600;margin-bottom:9px}
.metric-value{font-family:'Manrope';font-size:27px;font-weight:800;color:#f3f7ff;line-height:1.1}
.metric-note{font-size:11px;color:#7f93ad;margin-top:8px}
.info-card{background:rgba(22,36,58,.78);border:1px solid var(--line);border-radius:16px;padding:17px 19px}
.info-card h3{font-size:15px!important;margin:0 0 8px!important;color:#edf4ff}
.info-card p{font-size:13px;color:#aebed2;margin:0;line-height:1.6}
.stButton>button{border-radius:11px;border:1px solid rgba(53,214,197,.35);background:rgba(53,214,197,.1);color:#dffffb;font-weight:700}
.stButton>button:hover{border-color:var(--teal);color:white;background:rgba(53,214,197,.18)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px}
hr{border-color:var(--line)} footer{visibility:hidden}
.small-muted{font-size:12px;color:#91a4bd}
div[data-testid="stAlert"]{border-radius:12px}
</style>
""", unsafe_allow_html=True)

C = {"teal":"#35d6c5","blue":"#6ea8fe","gold":"#f5bd4f","green":"#4bd3a2","red":"#ff7185"}
TEMPLATE = "plotly_dark"
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "datasets"
DATA_DIR.mkdir(exist_ok=True)


def dataset_catalog():
    files = []
    preferred = [ROOT / "WA_Fn-UseC_-HR-Employee-Attrition.csv", ROOT / "data Final.csv", ROOT / "data_final.csv"]
    for candidate in preferred:
        if candidate.exists():
            files.append(candidate)
    for candidate in sorted(DATA_DIR.glob("*")):
        if candidate.suffix.lower() in {".csv", ".xlsx", ".xls"} and candidate.is_file():
            files.append(candidate)
    # Keep unique paths while preserving order.
    unique = []
    seen = set()
    for item in files:
        key = str(item.resolve()).lower()
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def read_data(path_string):
    path = Path(path_string)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


available_datasets = dataset_catalog()
if not available_datasets:
    st.error("No dataset found. Add your HR CSV or Excel file beside app.py or upload it in Data Library.")
    st.stop()

with st.sidebar:
    st.markdown("# ◉ PeoplePulse")
    st.caption("PEOPLE & WORK")
    st.markdown("---")
    page = st.radio("MENU", [
        "Overview", "Risk & Trends", "Employee Groups", "Retention",
        "Research Library", "Ask PeoplePulse", "Data Library"
    ], label_visibility="visible")
    st.caption("Choose a section, then use the filters below to explore your team.")
    st.markdown("---")
    dataset_labels = [f"{f.name} · {'Project file' if f.parent == ROOT else 'Added file'}" for f in available_datasets]
    default_idx = next((i for i, f in enumerate(available_datasets)
                        if f.name == "WA_Fn-UseC_-HR-Employee-Attrition.csv"), 0)
    active_label = st.selectbox("Choose your data", dataset_labels, index=default_idx,
                                help="Switch between the original dataset and files you have added.")
    data_path = available_datasets[dataset_labels.index(active_label)]

@st.cache_data(show_spinner=False)
def cached_read_data(path_string, modified_time):
    return read_data(path_string)

df = cached_read_data(str(data_path), data_path.stat().st_mtime)
df.columns = [str(c).strip() for c in df.columns]
ATTR = "Attrition"
required_columns = ["Attrition", "Age", "Department", "JobRole", "YearsAtCompany",
                    "MonthlyIncome", "TotalWorkingYears", "OverTime", "BusinessTravel", "WorkLifeBalance"]
missing_required = [c for c in required_columns if c not in df.columns]
if missing_required:
    st.error("This dataset is not yet compatible with all PeoplePulse pages. Missing columns: " + ", ".join(missing_required))
    st.info("Use a dataset with the same HR field structure as the original project. Column mapping for different company schemas can be added as a later upgrade.")
    st.stop()
if df[ATTR].isna().any():
    st.error("The Attrition column contains blank values. Please clean the outcome field before using this dataset.")
    st.stop()
df[ATTR] = df[ATTR].astype(str).str.strip().str.title()
if not df[ATTR].map(lambda x: str(x).strip().lower() in {"yes", "no", "1", "0", "true", "false"}).all():
    st.error("Attrition values should be Yes/No or 1/0 for this version.")
    st.stop()

def yes(s):
    return s.astype(str).str.strip().str.lower().isin(["yes","1","true"])

def pct(x):
    return f"{x:.1%}"

def metric(label, value, note="", accent="teal"):
    st.markdown(f"""<div class="metric-card"><div class="metric-label">{label}</div>
    <div class="metric-value" style="color:{C.get(accent,C['teal'])}">{value}</div>
    <div class="metric-note">{note}</div></div>""", unsafe_allow_html=True)

def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def section(title, kicker="ANALYTICS"):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>', unsafe_allow_html=True)

def style(fig, height=340):
    fig.update_layout(template=TEMPLATE,height=height,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans",color="#dce7f5",size=12),margin=dict(l=12,r=12,t=42,b=12),
        legend=dict(orientation="h",y=1.12,x=0),title_font=dict(size=15,color="#edf4ff"))
    fig.update_xaxes(showgrid=False,zeroline=False,linecolor="rgba(148,163,184,.15)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)",zeroline=False)
    return fig

@st.cache_data(ttl=3600, show_spinner=False)
def search_research_records(term, year_from, year_to, sort_by):
    """Search OpenAlex first, then Crossref if OpenAlex is temporarily rate-limited."""
    sort_map = {"Relevance": "relevance_score:desc", "Publication date": "publication_date:desc", "Citations": "cited_by_count:desc"}
    params = {"search": term, "per-page": 20,
              "filter": f"from_publication_date:{int(year_from)}-01-01,to_publication_date:{int(year_to)}-12-31",
              "sort": sort_map.get(sort_by, "relevance_score:desc")}
    headers = {"User-Agent": "PeoplePulse/1.0 (HR research discovery; contact: app user)"}
    try:
        response = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=20)
        response.raise_for_status()
        works = response.json().get("results", [])
        records = []
        for w in works:
            loc = w.get("primary_location") or {}
            source = loc.get("source") or {}
            authors = [a.get("author", {}).get("display_name", "") for a in w.get("authorships", [])[:5]]
            inv = w.get("abstract_inverted_index") or {}
            abstract = " ".join(word for pos, word in sorted((pos, word) for word, positions in inv.items() for pos in positions)) if inv else ""
            records.append({"title": w.get("title") or "Untitled", "year": w.get("publication_year"),
                "date": w.get("publication_date"), "doi": w.get("doi"), "url": w.get("doi") or w.get("id"),
                "authors": ", ".join(authors), "journal": source.get("display_name", ""),
                "citations": w.get("cited_by_count", 0), "type": w.get("type", ""), "abstract": abstract[:2200]})
        return records, "OpenAlex", None
    except requests.RequestException as openalex_error:
        # Crossref is an independent scholarly metadata service; use it as a fallback.
        try:
            cross_params = {"query.bibliographic": term, "rows": 20, "filter": f"from-pub-date:{int(year_from)}-01-01,until-pub-date:{int(year_to)}-12-31"}
            if sort_by == "Publication date":
                cross_params.update({"sort": "published", "order": "desc"})
            elif sort_by == "Citations":
                cross_params.update({"sort": "is-referenced-by-count", "order": "desc"})
            cr = requests.get("https://api.crossref.org/works", params=cross_params, headers=headers, timeout=20)
            cr.raise_for_status()
            items = cr.json().get("message", {}).get("items", [])
            records = []
            for w in items:
                date_parts = (w.get("published", {}).get("date-parts") or [[None]])[0]
                year = date_parts[0] if date_parts else None
                authors = [" ".join(x for x in [a.get("given"), a.get("family")] if x) for a in w.get("author", [])[:5]]
                title = (w.get("title") or ["Untitled"])[0]
                doi = w.get("DOI")
                records.append({"title": title, "year": year, "date": "-".join(map(str, date_parts)) if date_parts else None,
                    "doi": f"https://doi.org/{doi}" if doi else None, "url": f"https://doi.org/{doi}" if doi else w.get("URL"),
                    "authors": ", ".join(authors), "journal": (w.get("container-title") or [""])[0],
                    "citations": w.get("is-referenced-by-count", 0), "type": w.get("type", ""), "abstract": w.get("abstract", "")[:2200]})
            return records, "Crossref", str(openalex_error)
        except requests.RequestException as crossref_error:
            raise RuntimeError(f"OpenAlex and Crossref are temporarily unavailable. OpenAlex: {openalex_error}; Crossref: {crossref_error}")


def group_stats(data, dim):
    if dim not in data.columns or data.empty:
        return pd.DataFrame()
    out = data.groupby(dim,dropna=False,observed=False).agg(Employees=(ATTR,"size"),Attrition=(ATTR,lambda x:int(yes(x).sum()))).reset_index()
    out["Attrition Rate"] = out["Attrition"]/out["Employees"].replace(0,np.nan)
    return out.sort_values("Attrition Rate",ascending=False)

# -------------------------- MODEL --------------------------
MODEL_FEATURES = ["Age","BusinessTravel","DailyRate","Department","DistanceFromHome","Education",
"EducationField","EnvironmentSatisfaction","Gender","JobInvolvement","JobLevel","JobRole",
"JobSatisfaction","MaritalStatus","MonthlyIncome","NumCompaniesWorked","OverTime","PercentSalaryHike",
"PerformanceRating","RelationshipSatisfaction","StockOptionLevel","TotalWorkingYears",
"TrainingTimesLastYear","WorkLifeBalance","YearsAtCompany","YearsInCurrentRole",
"YearsSinceLastPromotion","YearsWithCurrManager"]
MODEL_FEATURES = [c for c in MODEL_FEATURES if c in df.columns]
if len(MODEL_FEATURES) < 3 or yes(df[ATTR]).nunique() < 2 or yes(df[ATTR]).value_counts().min() < 2:
    st.error("The selected dataset does not have enough labelled records or model features for training.")
    st.stop()
NUM_FEATURES = [c for c in MODEL_FEATURES if pd.api.types.is_numeric_dtype(df[c])]
CAT_FEATURES = [c for c in MODEL_FEATURES if c not in NUM_FEATURES]

@st.cache_resource(show_spinner="Training and validating the attrition model...")
def train_model(data, feature_cols, numeric_cols, categorical_cols):
    X = data[feature_cols].copy()
    y = yes(data[ATTR]).astype(int)
    numeric_pipe = Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical_pipe = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                 ("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num",numeric_pipe,numeric_cols),("cat",categorical_pipe,categorical_cols)])
    model = Pipeline([("prep",prep),("rf",RandomForestClassifier(n_estimators=350,min_samples_leaf=3,
                    class_weight="balanced_subsample",random_state=42,n_jobs=-1,max_features="sqrt"))])
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    eval_model = Pipeline([("prep",prep),("rf",RandomForestClassifier(n_estimators=350,min_samples_leaf=3,
                    class_weight="balanced_subsample",random_state=42,n_jobs=-1,max_features="sqrt"))])
    eval_model.fit(X_train,y_train)
    pred = eval_model.predict(X_test)
    metrics = {"accuracy":accuracy_score(y_test,pred),"precision":precision_score(y_test,pred,zero_division=0),
               "recall":recall_score(y_test,pred,zero_division=0),"f1":f1_score(y_test,pred,zero_division=0),
               "matrix":confusion_matrix(y_test,pred).tolist(),"test_size":len(y_test)}
    model.fit(X,y)
    return model,metrics

model, model_metrics = train_model(df,MODEL_FEATURES,NUM_FEATURES,CAT_FEATURES)
df_scored = df.copy()
df_scored["Predicted Attrition Probability"] = model.predict_proba(df[MODEL_FEATURES])[:,1]
df_scored["Predicted Risk"] = pd.cut(df_scored["Predicted Attrition Probability"],
    bins=[-0.001,0.30,0.60,1.001],labels=["Lower","Moderate","Higher"])

# ----------------------- GLOBAL FILTERS -----------------------
FILTERS = {
    "Department":"Department","Job Role":"JobRole","Age Group":None,"Gender":"Gender",
    "Job Level":"JobLevel","Overtime":"OverTime","Marital Status":"MaritalStatus",
    "Business Travel":"BusinessTravel","Education Field":"EducationField"
}
with st.sidebar:
    st.markdown("### FILTER YOUR WORKFORCE")
    st.caption("Choose one or more values. Leave a filter empty to include everyone.")
    if st.button("Reset filters", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key.startswith("global_"):
                del st.session_state[key]
        st.rerun()
    selected = {}
    with st.expander("Organization", expanded=True):
        for label, col_name in [("Department", "Department"), ("Job Role", "JobRole"),
                                ("Job Level", "JobLevel"), ("Education Field", "EducationField")]:
            if col_name in df.columns:
                opts = sorted(df[col_name].dropna().unique().tolist(), key=lambda x: str(x))
                selected[label] = st.multiselect(label, opts, default=[], key=f"global_{col_name}",
                                                  placeholder="All")
    with st.expander("People & work", expanded=False):
        for label, col_name in [("Gender", "Gender"), ("Overtime", "OverTime"),
                                ("Marital Status", "MaritalStatus"), ("Business Travel", "BusinessTravel")]:
            if col_name in df.columns:
                opts = sorted(df[col_name].dropna().unique().tolist(), key=lambda x: str(x))
                selected[label] = st.multiselect(label, opts, default=[], key=f"global_{col_name}",
                                                  placeholder="All")
    age_range = None
    if "Age" in df.columns:
        with st.expander("Age range", expanded=False):
            amin, amax = int(df.Age.min()), int(df.Age.max())
            age_range = st.slider("Age", amin, amax, (amin, amax), key="global_age_range")
    st.markdown("---")
    st.caption(f"● Dataset connected · {len(df):,} records")
    st.caption(f"Source: {data_path.name}")

filtered = df.copy()
for label,col in FILTERS.items():
    if col and col in filtered.columns:
        vals = selected.get(label, [])
        if vals:
            filtered = filtered[filtered[col].isin(vals)]
if age_range and "Age" in filtered.columns:
    filtered = filtered[filtered.Age.between(age_range[0],age_range[1])]
scored = df_scored.loc[filtered.index].copy()
N = len(filtered)
EXITS = int(yes(filtered[ATTR]).sum()) if N else 0
RATE = EXITS/N if N else 0
LEAVERS = filtered[yes(filtered[ATTR])] if N else filtered.iloc[0:0]
filter_context = {k: (v if v else "All") for k, v in selected.items()}
filter_context["Age range"] = list(age_range) if age_range else "All"

def filter_caption():
    st.caption(f"Active filter context · {N:,} employees · {EXITS:,} exits · Attrition rate {pct(RATE)}")

def empty_state():
    st.warning("No employees match the current global filters. Reset or widen the filters in the sidebar.")

def plot_group(data,dim,title=None,height=330):
    d=group_stats(data,dim)
    if d.empty:
        st.info("Not enough data for this comparison.")
        return
    fig=px.bar(d,x="Attrition Rate",y=dim,orientation="h",text=d["Attrition Rate"].map(pct),
        color="Attrition Rate",color_continuous_scale=["#35d6c5","#6ea8fe","#ff7185"],hover_data=["Employees","Attrition"])
    fig.update_layout(coloraxis_showscale=False,title=title)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig,height),use_container_width=True)

def aggregate_context(data):
    n=len(data)
    if n==0:return {"employees":0,"exits":0,"attrition_rate_percent":None}
    return {"employees":n,"exits":int(yes(data[ATTR]).sum()),"attrition_rate_percent":round(float(yes(data[ATTR]).mean()*100),2)}

# -------------------------- PAGE 1 --------------------------
if page == "Overview":
    hero("PEOPLEPULSE / AT A GLANCE","Your workforce, at a glance",
         "A unified workforce view. Use the global filters to explore multiple dimensions and compare employee groups in one place.")
    st.caption("Start here. Choose filters on the left to focus every analysis page on the same workforce group.")
    filter_caption()
    if N==0: empty_state()
    else:
        k1,k2,k3,k4=st.columns(4)
        with k1:metric("FILTERED EMPLOYEES",f"{N:,}","Employees matching global filters","teal")
        with k2:metric("ATTRITION COUNT",f"{EXITS:,}","Historical exits in selected group","red")
        with k3:metric("ATTRITION RATE",pct(RATE),"Historical rate in selected group","gold")
        with k4:metric("RETAINED",f"{N-EXITS:,}",pct((N-EXITS)/N)+" retained","green")
        left,right=st.columns([1,1.35],gap="large")
        with left:
            section("Workforce outcome","STAYED VS LEFT")
            fig=go.Figure(go.Pie(labels=["Stayed","Left"],values=[N-EXITS,EXITS],hole=.72,
                marker=dict(colors=[C["teal"],C["red"]]),textinfo="label+percent"))
            fig.update_layout(annotations=[dict(text=f"{pct(RATE)}<br><sup>ATTRITION</sup>",x=.5,y=.5,showarrow=False,font=dict(size=21,color="white"))])
            st.plotly_chart(style(fig,320),use_container_width=True)
        with right:
            section("Attrition by department","GROUP COMPARISON")
            plot_group(filtered,"Department","Department attrition rate") if "Department" in df.columns else st.info("Department unavailable.")
        a,b=st.columns(2,gap="large")
        with a:
            section("Attrition by job role","ROLE COMPARISON")
            plot_group(filtered,"JobRole")
        with b:
            section("Attrition by age group","DEMOGRAPHIC VIEW")
            age_data=filtered.copy()
            age_data["Age Group"]=pd.cut(age_data.Age,bins=[17,25,35,45,55,100],labels=["18–25","26–35","36–45","46–55","56+"])
            plot_group(age_data,"Age Group")
        a,b,c=st.columns(3,gap="large")
        with a:
            section("Overtime","WORKLOAD")
            plot_group(filtered,"OverTime",height=280)
        with b:
            section("Business travel","MOBILITY")
            plot_group(filtered,"BusinessTravel",height=280)
        with c:
            section("Years at company","TENURE")
            ten=filtered.copy()
            ten["Tenure Group"]=pd.cut(ten.YearsAtCompany,bins=[-1,5,10,15,100],labels=["0–5","6–10","11–15","16+"])
            plot_group(ten,"Tenure Group",height=280)
        section("Group-level workforce table","GROUP-LEVEL VIEW")
        d=group_stats(filtered,"Department")
        if not d.empty:
            d["Attrition Rate"]=d["Attrition Rate"].map(pct)
            st.dataframe(d.rename(columns={"Department":"Department"}),use_container_width=True,hide_index=True)
        st.caption("All rates are descriptive historical associations. Filters apply to this page and all analytical/AI pages.")

# -------------------------- PAGE 2 --------------------------
elif page == "Risk & Trends":
    hero("RISK & TRENDS","Risk & Trends",
         "A validated model is trained on the full historical sample. Current global filters select which workforce segment is scored and analyzed.")
    filter_caption()
    if N<1: empty_state()
    else:
        probabilities=scored["Predicted Attrition Probability"]
        high=int((scored["Predicted Risk"]=="Higher").sum())
        moderate=int((scored["Predicted Risk"]=="Moderate").sum())
        meanrisk=float(probabilities.mean())
        k1,k2,k3,k4=st.columns(4)
        with k1:metric("FILTERED HEADCOUNT",f"{N:,}","Current selection")
        with k2:metric("OBSERVED ATTRITION",pct(RATE),"Historical outcome","gold")
        with k3:metric("AVERAGE MODEL SCORE",pct(meanrisk),"Mean predicted probability","blue")
        with k4:metric("HIGHER-RISK SHARE",pct(high/N),"Model score ≥ 60%","red")
        st.info("Predicted probabilities are model scores, not certainty or proof that an employee will leave. This is a retrospective sample model and requires external validation before operational HR use.")
        section("Predicted risk distribution","YOUR CURRENT SELECTION")
        risk_counts=scored["Predicted Risk"].value_counts().reindex(["Lower","Moderate","Higher"],fill_value=0).rename_axis("Risk band").reset_index(name="Employees")
        fig=px.bar(risk_counts,x="Risk band",y="Employees",color="Risk band",
            color_discrete_map={"Lower":C["green"],"Moderate":C["gold"],"Higher":C["red"]},text="Employees")
        st.plotly_chart(style(fig,300),use_container_width=True)
        l,r=st.columns(2,gap="large")
        with l:
            section("Observed attrition by department","FILTERED GROUPS")
            plot_group(filtered,"Department",height=330)
        with r:
            section("Observed attrition by job role","FILTERED GROUPS")
            plot_group(filtered,"JobRole",height=330)
        section("Model validation","HELD-OUT TEST SET · FULL DATASET")
        m=model_metrics
        x1,x2,x3,x4=st.columns(4)
        with x1:metric("ACCURACY",pct(m["accuracy"]),"Held-out sample")
        with x2:metric("PRECISION",pct(m["precision"]),"Positive predictions correct","gold")
        with x3:metric("ATTRITION RECALL",pct(m["recall"]),"Actual leavers detected","blue")
        with x4:metric("F1 SCORE",f'{m["f1"]:.2f}',"Precision / recall balance","green")
        cm=m["matrix"]
        fig=px.imshow(cm,text_auto=True,x=["Predicted stayed","Predicted left"],y=["Actual stayed","Actual left"],
            color_continuous_scale=["#14243a","#35d6c5"],aspect="auto")
        st.plotly_chart(style(fig,280),use_container_width=True)
        st.caption(f"Model: Random Forest, stratified 80/20 holdout, {m['test_size']} test records. Metrics are evaluated on the full dataset, not recalculated for each filter.")
        section("Model feature importance","GLOBAL MODEL")
        try:
            prep=model.named_steps["prep"]
            names=prep.get_feature_names_out()
            importances=model.named_steps["rf"].feature_importances_
            imp=pd.DataFrame({"Feature":names,"Importance":importances})
            imp["Feature"]=imp["Feature"].str.replace("num__","",regex=False).str.replace("cat__","",regex=False)
            imp=imp.groupby("Feature",as_index=False)["Importance"].sum().sort_values("Importance",ascending=False).head(12)
            fig=px.bar(imp.sort_values("Importance"),x="Importance",y="Feature",orientation="h",
                       color="Importance",color_continuous_scale=["#35d6c5","#6ea8fe"],text=imp.sort_values("Importance")["Importance"].map(lambda x:f"{x:.1%}"))
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style(fig,390),use_container_width=True)
        except Exception as e:
            st.caption(f"Feature importance is temporarily unavailable: {e}")

# -------------------------- PAGE 3 --------------------------
elif page == "Employee Groups":
    hero("WORKFORCE PATTERNS","Employee Groups",
         "Clusters are recalculated for the workforce currently selected by the global filters. Segments describe patterns, not individual employee risk.")
    filter_caption()
    if N<30:
        st.warning("At least 30 employees are required for a stable exploratory segmentation. Widen the global filters.")
    else:
        cluster_features=[c for c in ["MonthlyIncome","TotalWorkingYears","YearsAtCompany","YearsInCurrentRole",
            "YearsSinceLastPromotion","YearsWithCurrManager","DistanceFromHome","JobLevel","JobSatisfaction",
            "EnvironmentSatisfaction","WorkLifeBalance","OverTime"] if c in filtered.columns]
        cluster_data=filtered[cluster_features].copy()
        if "OverTime" in cluster_data:
            cluster_data["OverTime"]=cluster_data["OverTime"].map({"Yes":1,"No":0}).fillna(0)
        cluster_data=cluster_data.apply(pd.to_numeric,errors="coerce")
        cluster_data=cluster_data.fillna(cluster_data.median()).fillna(0)
        unique_rows=len(cluster_data.drop_duplicates())
        k=min(3,unique_rows)
        if k<2:
            st.warning("The selected workforce does not contain enough variation to form meaningful clusters.")
        else:
            scaler=StandardScaler()
            scaled=scaler.fit_transform(cluster_data)
            km=KMeans(n_clusters=k,random_state=42,n_init=20)
            labels=km.fit_predict(scaled)
            seg=filtered.copy()
            seg["Cluster"]=labels.astype(str)
            seg["Cluster"]=seg["Cluster"].map(lambda x:f"Segment {int(x)+1}")
            prof=seg.groupby("Cluster").agg(Employees=(ATTR,"size"),Attrition=(ATTR,lambda x:int(yes(x).sum())),
                Avg_Age=("Age","mean"),Avg_Income=("MonthlyIncome","mean"),
                Avg_Company_Tenure=("YearsAtCompany","mean"),Avg_Total_Experience=("TotalWorkingYears","mean"),
                Overtime_Share=("OverTime",lambda x:(x=="Yes").mean()),
                Avg_WorkLifeBalance=("WorkLifeBalance","mean")).reset_index()
            prof["Attrition Rate"]=prof.Attrition/prof.Employees
            a,b,c=st.columns(3)
            for box,(_,row),accent in zip([a,b,c],prof.iterrows(),["teal","blue","gold"]):
                with box:
                    metric(row["Cluster"].upper(),f'{int(row.Employees):,} employees',
                           f'Historical attrition {pct(row["Attrition Rate"])}',accent)
            section("Segment profiles","DYNAMIC K-MEANS")
            show=prof.copy()
            show["Attrition Rate"]=show["Attrition Rate"].map(pct)
            show["Overtime Share"]=show["Overtime_Share"].map(pct)
            show=show.rename(columns={"Avg_Age":"Average age","Avg_Income":"Average monthly income",
                "Avg_Company_Tenure":"Average years at company","Avg_Total_Experience":"Average total experience",
                "Overtime_Share":"Overtime share","Avg_WorkLifeBalance":"Average work-life balance"})
            st.dataframe(show,use_container_width=True,hide_index=True)
            l,r=st.columns(2,gap="large")
            with l:
                fig=px.bar(prof,x="Cluster",y="Attrition Rate",color="Cluster",text=prof["Attrition Rate"].map(pct),
                           title="Historical attrition rate by segment")
                st.plotly_chart(style(fig,320),use_container_width=True)
            with r:
                fig=px.scatter(seg,x="YearsAtCompany",y="MonthlyIncome",color="Cluster",
                    hover_data=["JobRole","Department"],title="Segment distribution · tenure vs income")
                st.plotly_chart(style(fig,320),use_container_width=True)
            st.caption("K-Means is fitted only on the filtered subset. Cluster numbers are arbitrary and can change when filters change; compare profile characteristics, not cluster IDs across selections.")

# -------------------------- PAGE 4 --------------------------
elif page == "Retention":
    hero("RETENTION PLANNING","Retention",
         "Explore transparent retention scenarios for the currently selected workforce. Scenario estimates are assumptions for planning—not causal forecasts.")
    filter_caption()
    if N==0: empty_state()
    else:
        k1,k2,k3=st.columns(3)
        with k1:metric("CURRENT ATTRITION RATE",pct(RATE),"Historical selected-group rate","gold")
        with k2:metric("HISTORICAL EXITS",f"{EXITS:,}","Observed in selected group","red")
        with k3:metric("EMPLOYEES IN SCOPE",f"{N:,}","Selected workforce")
        section("Retention scenario builder","ASSUMPTION-BASED SIMULATION")
        l,r=st.columns([1,1.25],gap="large")
        with l:
            intervention=st.selectbox("Intervention focus",["Overtime and workload redesign","Career development and internal mobility",
                "Manager support and employee experience","Compensation and recognition","Targeted onboarding and early-career support"])
            reach=st.slider("Share of selected workforce reached",10,100,60,5)
            assumed_effect=st.slider("Assumed reduction in attrition among reached employees",0,50,15,1)
            duration=st.select_slider("Planning horizon",options=["3 months","6 months","9 months","12 months"],value="6 months")
        reached=int(N*reach/100)
        avoided=EXITS*(reach/100)*(assumed_effect/100)
        projected=max(0,EXITS-avoided)
        projected_rate=projected/N if N else 0
        with r:
            metric("ESTIMATED EXITS AVOIDED",f"{avoided:.1f}","Scenario estimate · not a model prediction","green")
            metric("ILLUSTRATIVE ATTRITION RATE",pct(projected_rate),f"After assumed {assumed_effect}% reduction for {reach}% reached","teal")
            st.markdown(f"""<div class="info-card"><h3>Proposed intervention</h3><p><b>{intervention}</b><br>
            Reach: {reached:,} employees · Horizon: {duration}<br>
            Estimated exits under scenario: {projected:.1f}<br><br>
            Track monthly: attrition rate, internal mobility, overtime exposure, employee pulse feedback, and retention by tenure group.</p></div>""",unsafe_allow_html=True)
        if st.button("Save scenario to my action plan"):
            st.session_state.setdefault("saved_scenarios",[]).append({"Intervention":intervention,"Reach":reach,
                "Assumed reduction":assumed_effect,"Horizon":duration,"Estimated exits avoided":round(avoided,1),
                "Filtered employees":N,"Filter context":filter_context})
            st.success("Scenario saved in this session.")
        if st.session_state.get("saved_scenarios"):
            section("Saved scenarios","SAVED PLANS")
            st.dataframe(pd.DataFrame(st.session_state["saved_scenarios"]),use_container_width=True,hide_index=True)
        st.caption("This simulator applies user-entered assumptions to observed exits. It does not establish that an intervention will cause the estimated reduction.")

# -------------------------- PAGE 5 --------------------------
elif page == "Research Library":
    hero("RESEARCH", "Research Library",
         "Find trusted studies about employee experience, turnover and retention. Search results include publication details and source links.")
    topics=["Employee turnover and retention","Job satisfaction and turnover intention","Work-life balance and employee retention",
            "Overtime, workload and burnout","Career development and employee turnover","Compensation, rewards and retention",
            "Employee engagement and organizational commitment","Manager support and turnover"]
    q1,q2=st.columns([2,1])
    with q1: query=st.text_input("What would you like to learn about?", value=st.session_state.get("research_query",""), placeholder="e.g. employee turnover, overtime, retention")
    with q2: topic=st.selectbox("Or choose a topic",topics)
    c1,c2,c3=st.columns(3)
    with c1: year_from=st.number_input("From year",min_value=1990,max_value=2026,value=2015,step=1)
    with c2: year_to=st.number_input("To year",min_value=1990,max_value=2026,value=2026,step=1)
    with c3: sort_by=st.selectbox("Order results",["Relevance","Publication date","Citations"])
    if st.button("Search studies",type="primary",disabled=int(year_from)>int(year_to)):
        term=query.strip() or topic
        with st.spinner("Looking for relevant studies..."):
            try:
                results, provider, fallback_reason = search_research_records(term, year_from, year_to, sort_by)
                st.session_state["research_results"]=results
                st.session_state["research_query"]=term
                st.session_state["research_provider"]=provider
                st.session_state["research_fallback"]=bool(fallback_reason)
            except Exception as e:
                st.error(str(e))
    results=st.session_state.get("research_results",[])
    if results:
        provider=st.session_state.get("research_provider","research services")
        if st.session_state.get("research_fallback"):
            st.info("OpenAlex is temporarily busy, so these results were retrieved from Crossref instead.")
        st.success(f"Found {len(results)} records · Source: {provider}")
        for i,item in enumerate(results,1):
            with st.expander(f"{i}. {item['title']} · {item.get('year') or 'Year not listed'}"):
                st.write(f"**Authors:** {item['authors'] or 'Not listed'}")
                st.write(f"**Journal/source:** {item['journal'] or 'Not listed'}")
                st.write(f"**Type:** {item['type'] or 'Not listed'} · **Citations:** {item['citations']}")
                if item["abstract"]: st.write(item["abstract"])
                else: st.caption("An abstract was not provided in the publication record.")
                if item["doi"]: st.markdown(f"[Open publication]({item['doi']})")
                elif item["url"]: st.markdown(f"[Open publication record]({item['url']})")
                if st.button("Save reference",key=f"save_research_{i}"):
                    st.session_state.setdefault("saved_references",[])
                    if item not in st.session_state["saved_references"]: st.session_state["saved_references"].append(item)
                    st.success("Reference saved for this session.")
    else:
        st.info("Search for a topic to see matching studies. If one research service is busy, PeoplePulse will try another source automatically.")
    if st.session_state.get("saved_references"):
        section("Saved studies","YOUR REFERENCES")
        for item in st.session_state["saved_references"]:
            st.markdown(f"- **{item['title']}** ({item.get('year') or 'n.d.'}) · {item.get('doi') or item.get('url','')}")

# -------------------------- PAGE 6 --------------------------
elif page == "Ask PeoplePulse":
    hero("ASK A QUESTION", "Ask PeoplePulse",
         "Ask in everyday Arabic or English. Get a direct answer, supporting evidence, and practical next steps when you need them.")
    filter_caption()
    api_key=""
    try: api_key=st.secrets.get("GEMINI_API_KEY","")
    except Exception: pass
    if not api_key:
        st.warning("The assistant needs a Gemini API key. Add GEMINI_API_KEY to .streamlit/secrets.toml.")
    research=st.session_state.get("research_results",[])
    if N:
        probs=scored["Predicted Attrition Probability"]
        risk_summary={"lower":int((scored["Predicted Risk"]=="Lower").sum()),
                      "moderate":int((scored["Predicted Risk"]=="Moderate").sum()),
                      "higher":int((scored["Predicted Risk"]=="Higher").sum()),
                      "average_probability_percent":round(float(probs.mean()*100),2)}
        group_evidence={}
        for dim in ["Department","JobRole","OverTime","BusinessTravel","JobLevel","EducationField","MaritalStatus"]:
            if dim in filtered.columns:
                g=group_stats(filtered,dim).head(8)
                group_evidence[dim]=[{"group":str(row[dim]),"employees":int(row.Employees),
                    "exits":int(row.Attrition),"attrition_rate_percent":round(float(row["Attrition Rate"]*100),2)}
                    for _,row in g.iterrows()]
    else:
        risk_summary={}
        group_evidence={}
    context={"dataset":data_path.name,"active_filters":filter_context,
        "filtered_workforce":aggregate_context(filtered),"risk_distribution":risk_summary,
        "group_attrition_evidence":group_evidence,
        "model_validation_full_dataset":{k:v for k,v in model_metrics.items() if k!="matrix"},
        "model_method":f"Random Forest trained on historical data ({len(df):,} rows); validation is separate from the predictions.",
        "research_records":[{"title":x["title"],"year":x.get("year"),"authors":x.get("authors"),
            "journal":x.get("journal"),"doi":x.get("doi"),"url":x.get("url"),"abstract":x.get("abstract","")[:1000]}
            for x in research[:8]],
        "limits":["Model scores are estimates, not certain future events.","Associations do not prove causation.","No employee names or identifiers are included."]}
    lang_instruction="Answer in Arabic if the question is Arabic; otherwise answer in English. Follow the user's language naturally."
    # st.chat_input sends the message with Enter, without a separate submit button.
    question=st.chat_input("اكتبي سؤالك هنا… / Type your HR question…", disabled=not bool(api_key and N))
    if question:
        prompt=f"""You are PeoplePulse, a practical bilingual HR assistant. {lang_instruction}
PRIORITY: Answer the user's exact question first. Do not automatically produce a full dashboard analysis or a long seven-part report.
Use plain, beginner-friendly language. Start with a direct answer in 1-3 sentences. Then give only the evidence, numbers, or explanation needed to answer that question. If the user asks for recommendations, provide a short actionable list with owner/action/KPI where relevant. If the user asks for a forecast, use the supplied model scores and explain uncertainty; never invent a forecast or claim certainty.
Use the current dataset and selected filters when relevant. Mention sample size and denominators for rates. Use research records only when relevant and cite their actual title/year/link. If no relevant study is supplied, say so briefly. Never invent statistics, publications, causal claims, or capabilities. Explain technical terms simply. Do not profile or recommend automatic decisions about individual employees.
If the user asks a general HR question unrelated to this dataset, answer it as a general HR question and clearly distinguish general knowledge from company-specific findings.
CURRENT CONTEXT:
{json.dumps(context,ensure_ascii=False,default=str)}
USER QUESTION:
{question}
"""
        with st.spinner("Preparing your answer..."):
            try:
                endpoint="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
                resp=requests.post(endpoint,headers={"x-goog-api-key":api_key,"Content-Type":"application/json"},
                    json={"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"temperature":0.35,"maxOutputTokens":1400}},timeout=60)
                resp.raise_for_status()
                payload=resp.json()
                answer=payload["candidates"][0]["content"]["parts"][0]["text"]
                st.session_state["last_copilot_answer"]=answer
                st.session_state["last_copilot_question"]=question
                st.rerun()
            except requests.exceptions.Timeout:
                st.error("The assistant took too long to respond. Please try again.")
            except requests.HTTPError as e:
                st.error(f"The assistant service returned an error ({e.response.status_code}). Please try again shortly.")
            except Exception as e:
                st.error(f"Could not generate an answer: {e}")
    if st.session_state.get("last_copilot_answer"):
        section("Answer","PEOPLEPULSE")
        if st.session_state.get("last_copilot_question"):
            st.caption("Your question: " + st.session_state["last_copilot_question"])
        st.markdown(st.session_state["last_copilot_answer"])
        st.caption("Use this as decision support. Check important decisions against your company's own policies and evidence.")
    st.caption("PeoplePulse uses the selected workforce data and its trained model when relevant. Employee names and identifiers are not sent to the AI service.")


# -------------------------- DATA LIBRARY --------------------------
elif page == "Data Library":
    hero("YOUR WORKFORCE DATA", "Data Library", 
         "Keep your existing dataset, add new versions, and switch between them whenever you need.")
    st.markdown("### Your saved datasets")
    catalog = dataset_catalog()
    rows = []
    for item in catalog:
        try:
            temp = read_data(str(item))
            rows.append({"Dataset": item.name, "Employees / rows": len(temp),
                         "Columns": len(temp.columns), "Attrition field": "Available" if "Attrition" in temp.columns else "Missing",
                         "Storage": "Original project file" if item.parent == ROOT else "Added dataset"})
        except Exception:
            rows.append({"Dataset": item.name, "Employees / rows": "—", "Columns": "—",
                         "Attrition field": "Could not read", "Storage": "Added dataset"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info("Your current dataset remains saved. Uploading another file adds it to the library; it does not overwrite the original.")
    st.markdown("### Add a dataset")
    uploaded = st.file_uploader("Upload workforce data", type=["csv", "xlsx", "xls"],
                                help="For the current attrition analysis, include an Attrition column with Yes/No values.")
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                candidate = pd.read_excel(uploaded)
            else:
                candidate = pd.read_csv(uploaded)
            candidate.columns = [str(c).strip() for c in candidate.columns]
            st.markdown("#### File preview")
            st.caption(f"{len(candidate):,} rows · {len(candidate.columns)} columns")
            st.dataframe(candidate.head(8), use_container_width=True, hide_index=True)
            required_upload_columns = ["Attrition", "Age", "Department", "JobRole", "YearsAtCompany",
                                       "MonthlyIncome", "TotalWorkingYears", "OverTime", "BusinessTravel", "WorkLifeBalance"]
            missing_upload_columns = [c for c in required_upload_columns if c not in candidate.columns]
            class_counts = candidate["Attrition"].dropna().astype(str).str.strip().str.lower().value_counts() if "Attrition" in candidate.columns else pd.Series(dtype=int)
            valid_classes = len(class_counts) >= 2 and class_counts.min() >= 2
            valid_labels = ("Attrition" in candidate.columns and candidate["Attrition"].dropna().astype(str).str.strip().str.lower().isin(["yes", "no", "1", "0", "true", "false"]).all())
            if missing_upload_columns:
                st.warning("Missing required fields: " + ", ".join(missing_upload_columns) + ". This file needs the same column structure as the current project before it can be activated.")
            elif len(candidate) < 50 or not valid_classes or not valid_labels or candidate["Attrition"].isna().any():
                st.warning("For model validation, use at least 50 rows, no blank Attrition values, supported Yes/No or 1/0 labels, and at least 2 records in each class.")
            else:
                st.success(f"Ready to add: {len(candidate):,} rows, both outcome classes, and all required workforce fields.")
            dataset_name = st.text_input("Dataset name", value=Path(uploaded.name).stem)
            if st.button("Add dataset to my library", type="primary"):
                safe_name = "".join(ch for ch in dataset_name.strip() if ch.isalnum() or ch in " _-").strip()
                if not safe_name:
                    st.error("Enter a dataset name first.")
                elif (len(candidate) < 50 or "Attrition" not in candidate.columns
                      or candidate["Attrition"].isna().any()
                      or not candidate["Attrition"].astype(str).str.strip().str.lower().isin(["yes", "no", "1", "0", "true", "false"]).all()
                      or candidate["Attrition"].dropna().astype(str).str.strip().str.lower().nunique() < 2
                      or candidate["Attrition"].dropna().astype(str).str.strip().str.lower().value_counts().min() < 2
                      or any(c not in candidate.columns for c in ["Age", "Department", "JobRole", "YearsAtCompany", "MonthlyIncome", "TotalWorkingYears", "OverTime", "BusinessTravel", "WorkLifeBalance"])):
                    st.error("This version needs at least 50 rows, both Attrition outcomes, and all required HR fields before activation.")
                else:
                    destination = DATA_DIR / f"{safe_name}{Path(uploaded.name).suffix.lower()}"
                    if destination.exists():
                        st.error("A dataset with this filename already exists. Choose a different name to keep both versions.")
                    else:
                        uploaded.seek(0)
                        destination.write_bytes(uploaded.getvalue())
                        st.cache_data.clear()
                        st.success(f"Added {destination.name}. Select it from ACTIVE DATASET in the sidebar.")
                        st.rerun()
        except Exception as exc:
            st.error(f"We couldn't read this file: {exc}")
    st.markdown("### How dataset switching works")
    st.markdown("""- Choose the dataset from **ACTIVE DATASET** in the sidebar.
- All charts, filters, segmentation and AI context refresh using the selected dataset.
- Existing files are kept in the `datasets` folder; new uploads are added, not substituted.
- For reliable ML comparison, datasets should use compatible column names and include historical Attrition outcomes.""")
    st.caption("Privacy note: uploaded files are stored in the app's local datasets folder. If you deploy the app to a hosting service, check that platform's storage persistence and access controls before uploading real employee data.")

# ---------------------------- FOOTER ----------------------------
st.markdown("---")
st.markdown('<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#8194ad;font-size:11px;"><span>✦ PEOPLEPULSE · PEOPLE ANALYTICS</span><span>Understand your workforce. Make better people decisions.</span></div>',unsafe_allow_html=True)
