from typing import Dict, Any
from langchain_core.tools import tool

# Import underlying tool implementations from teammates' modules
from ml_model.predict import (
    predict_churn as _predict_churn,
    compare_scenarios as _compare_scenarios,
)
from graph_db.query_graph import query_retention_graph as _query_retention_graph
from vector_db.search import search_policies as _search_policies


@tool
def predict_churn(features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict whether a TeleNova telecom customer will churn and return their risk level,
    customer segments, and top churn drivers.

    Required keys in `features`:
    - tenure (int: 0-72 months)
    - Contract (str: "Month-to-month", "One year", or "Two year")
    - InternetService (str: "DSL", "Fiber optic", or "No")
    - PaymentMethod (str: "Electronic check", "Mailed check", "Bank transfer (automatic)", or "Credit card (automatic)")
    - MonthlyCharges (float >= 0)
    - SeniorCitizen (int: 0 or 1)
    - TechSupport (str: "Yes", "No", or "No internet service")
    - PaperlessBilling (str: "Yes" or "No")

    Optional keys in `features`:
    gender, Partner, Dependents, PhoneService, MultipleLines, OnlineSecurity,
    OnlineBackup, DeviceProtection, StreamingTV, StreamingMovies, TotalCharges.
    """
    return _predict_churn(features=features)


@tool
def compare_scenarios(features: Dict[str, Any], changes: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a what-if churn comparison for a customer by comparing their baseline churn probability
    against a modified scenario (e.g., changing Contract from "Month-to-month" to "One year").

    Args:
        features: The customer's baseline feature dictionary (same schema as predict_churn).
        changes: Dictionary of fields to modify for the simulated scenario.
    """
    return _compare_scenarios(features=features, changes=changes)


@tool
def query_retention_graph(query_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the TeleNova retention Knowledge Graph for offers, plans, segments, and eligibility rules.

    Valid `query_type` values and their required `params` keys:
    - "offers_for_segment": {"segment": "<Segment Name>"}
    - "offers_for_plan": {"plan": "<Plan Name>"}
    - "eligibility_for_offer": {"offer": "<Offer Name>"}
    - "plans_by_contract": {"contract": "<Contract Type>"}
    - "offers_for_profile": {"segments": ["<Segment1>", ...], "plan": "<Optional Plan>", "customer_profile": {<Optional dict from predict_churn>}}
    """
    return _query_retention_graph(query_type=query_type, params=params)


@tool
def search_policies(query: str, top_k: int = 3) -> Dict[str, Any]:
    """
    Perform semantic search over official TeleNova policy documents (contracts,
    early termination fees, billing rules, and offer terms).

    Args:
        query: Natural language search question or keywords.
        top_k: Number of policy passages to retrieve (1 to 10, default 3).
    """
    return _search_policies(query=query, top_k=top_k)