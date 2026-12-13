"""Streamlit front end. Start the API first, then run from the repository root:

    python -m streamlit run frontend/app.py
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `src` can be imported

from src.features import DTI_BANDS  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DTI_CSV = ROOT / "reports" / "dti_rates.csv"
DEFAULTS = {
    "loan_amount": 400_000, "property_value": 500_000, "income": 120_000,
    "dti_band": "36-42%", "loan_term": 360, "loan_type": "Conventional",
    "lien_status": "First", "construction_method": "Site-built", "total_units": 1,
}


def call_api(method, path, payload=None):
    """Return (data, None) on success or (None, friendly message) on failure."""
    try:
        response = requests.request(method, f"{API_URL}{path}", json=payload, timeout=30)
        if response.status_code == 503:
            return None, "The service is running, but its model could not be loaded. Check the API log."
        if response.status_code == 422:
            detail = response.json()["detail"]
            if isinstance(detail, list):
                detail = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in detail)
            return None, f"Please check your inputs. {detail}"
        response.raise_for_status()
        return response.json(), None
    except (requests.ConnectionError, requests.Timeout):
        return None, (f"Can't reach the estimate service at {API_URL}. "
                      "Start it with `python -m uvicorn api.main:app`, then reload this page.")
    except (requests.RequestException, ValueError, KeyError):
        return None, "The estimate service returned an unexpected response. Check the API log."


def input_fields(prefix, start):
    """Draw every model input and return them as one API request."""
    def pick(label, field, options, help_text):
        return st.selectbox(label, options, index=options.index(start[field]),
                            key=f"{prefix}_{field}", help=help_text)

    def number(label, field, help_text, **limits):
        return st.number_input(label, value=start[field], key=f"{prefix}_{field}",
                               help=help_text, **limits)

    left, right = st.columns(2)
    with left:
        loan_amount = number("Loan amount (USD)", "loan_amount", "How much you plan to borrow. "
                             "The model rounds to $10,000 bands.", min_value=1_000, step=10_000)
        property_value = number("Property value (USD)", "property_value", "The expected value of "
                                "the home. Also rounded to $10,000 bands.", min_value=1_000, step=10_000)
        income = number("Yearly income (USD)", "income", "Total yearly income before tax of "
                        "everyone on the application.", min_value=1_000, step=5_000)
        dti_band = pick("Debt-to-income (DTI) band", "dti_band", list(DTI_BANDS),
                        "All monthly debt payments, including the new mortgage, divided by "
                        "monthly income before tax.")
        loan_term = number("Loan term (months)", "loan_term", "360 months is 30 years. "
                           "180 months is 15 years.", min_value=1, max_value=600, step=12)
    with right:
        loan_type = pick("Loan type", "loan_type", ["Conventional", "FHA", "VA", "USDA"],
                         "Conventional loans are not government insured. FHA, VA (veterans) and "
                         "USDA (eligible rural areas) are government programs.")
        lien_status = pick("Lien position", "lien_status", ["First", "Second"],
                           "First: the main mortgage. Second: an extra loan behind it.")
        construction = pick("Construction", "construction_method", ["Site-built", "Manufactured"],
                            "Manufactured homes are built in a factory and moved to the site.")
        total_units = pick("Units in the home", "total_units", [1, 2, 3, 4],
                           "A single-family home has 1 unit.")
    return {
        "loan_amount": loan_amount, "property_value": property_value, "income": income,
        "dti_band": dti_band, "loan_term": int(loan_term), "loan_type": loan_type,
        "lien_status": lien_status, "construction_method": construction,
        "total_units": total_units,
    }


def shap_chart(contributions):
    """Horizontal bars: the largest effects on this estimate."""
    rows = contributions[::-1]  # barh draws bottom-up, so the largest ends on top
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(range(len(rows)), [c["shap_value"] for c in rows],
            color=["#c0392b" if c["shap_value"] > 0 else "#2471a3" for c in rows])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{c['name']}: {c['value']}" for c in rows], parse_math=False)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("← lowers the estimate    |    raises the estimate →  (log-odds)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def dti_chart(selected_band=None):
    """Denial rate by DTI band in the training data, with counts."""
    st.subheader("Denial rate by DTI band")
    try:
        rates = pd.read_csv(DTI_CSV)
        labels, shares = rates["label"], rates["denial_rate"]
        counts, denials = rates["applications"], rates["denials"]
    except (OSError, KeyError, ValueError):
        st.info("The DTI chart needs reports/dti_rates.csv. Run the modeling notebook to create it.")
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#e67e22" if label == selected_band else "#7f8c8d" for label in labels]
    bars = ax.bar(labels, shares * 100, color=colors)
    ax.bar_label(bars, labels=[f"{s:.1%}\n{d:,.0f} of {n:,.0f}" if pd.notna(s) else "no data"
                               for s, d, n in zip(shares, denials, counts)], fontsize=8, padding=3)
    ax.set_ylim(0, min(shares.max() * 100 * 1.25, 115))
    ax.set_ylabel("Denied (%)")
    ax.set_xlabel("DTI band")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Past applications in the training data: share denied, then denied of total. "
               "This describes the group, not your own chance, and does not show cause.")


def show_result(result, average):
    probability = result["probability"]
    columns = st.columns(2)
    columns[0].metric("Estimated chance of denial", f"{probability:.1%}")
    if average is not None:
        columns[1].metric("Average in the data", f"{average:.1%}")
    position = "at or above" if result["above_threshold"] else "below"
    st.info(f"This estimate is {position} the model's flag level of {result['threshold']:.1%}. "
            "The flag level was set to catch most past denials, so many flagged applications "
            "were not denied. Being below it does not mean a loan will be approved.")
    st.subheader("What moves this estimate")
    shap_chart(result["contributions"])
    st.caption("These show what the model used, not why a lender would decide anything.")


st.set_page_config(page_title="Mortgage Pre-Application Checker")
st.title("Mortgage Pre-Application Checker")
st.write("Enter a planned home purchase to see how often similar applications were denied, "
         "as estimated by a model trained on 2022 New Jersey data.")

metadata, offline_message = call_api("GET", "/metadata")
if offline_message:
    st.warning(offline_message)
else:
    st.caption(metadata["disclaimer"])

with st.form("application"):
    request = input_fields("main", DEFAULTS)
    submitted = st.form_submit_button("Estimate")

if submitted:
    result, error = call_api("POST", "/predict", request)
    if error:
        st.session_state.pop("baseline", None)  # never show a result for old inputs
        st.error(error)
    else:
        run = st.session_state.get("run", 0) + 1
        st.session_state.update(run=run, baseline=(request, result))
        st.session_state.pop("what_if", None)

selected_band = None
if "baseline" in st.session_state:
    base_request, base_result = st.session_state["baseline"]
    selected_band = base_request["dti_band"]
    st.header("Result")
    show_result(base_result, (metadata or {}).get("denial_rate"))

    st.header("What if?")
    st.write("Change any input and compare with the result above. Other inputs stay as they are, "
             "so update DTI too if your change would affect it.")
    with st.form("what_if_form"):
        changed = input_fields(f"what_if_{st.session_state['run']}", base_request)
        compare = st.form_submit_button("Compare")
    if compare:
        result, error = call_api("POST", "/predict", changed)
        if error:
            st.session_state.pop("what_if", None)
            st.error(error)
        else:
            st.session_state["what_if"] = result
    if "what_if" in st.session_state:
        new = st.session_state["what_if"]
        difference = (new["probability"] - base_result["probability"]) * 100
        columns = st.columns(2)
        columns[0].metric("Before", f"{base_result['probability']:.1%}")
        columns[1].metric("After", f"{new['probability']:.1%}",
                          f"{difference:+.1f} percentage points", delta_color="inverse")
        shap_chart(new["contributions"])
        st.caption("A change in the estimate is how the model responds. It does not mean "
                   "making that change would change a real decision.")

dti_chart(selected_band)
