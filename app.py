"""Streamlit decision-support system for reverse-logistics collection planning."""

from __future__ import annotations

import io
import json
import html
from pathlib import Path
from typing import Any

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from streamlit_folium import st_folium

from src.data_processing import (
    DEMAND,
    DEPOT_ID,
    LATITUDE,
    LONGITUDE,
    PICKUP_REQUEST,
    STORAGE_CAPACITY,
    STORE_ID,
    STORE_NAME,
    build_geodesic_matrix,
    load_default_inputs,
    validate_distance_matrix,
    validate_stores,
)
from src.evaluation import compare_solutions
from src.export_results import (
    executive_report,
    route_plan_frame,
    slot_utilization_frame,
    store_collection_frame,
    vehicle_performance_frame,
)
from src.local_search import LocalSearchResult, improve_routes
from src.priority import calculate_store_priorities
from src.routing import generate_routes
from src.scenario_analysis import run_scenario, summarize_scenario
from src.scheduling import SchedulingInfeasibleError, schedule_routes
from src.formatting import (
    absolute_change,
    format_count,
    format_distance,
    format_percent,
    format_ratio,
    format_time,
    percentage_point_change,
    safe_relative_change,
)
from src.visualization import (
    ROUTE_COLORS,
    build_space_time_figure,
    build_vehicle_gantt,
    route_color,
)


ROOT = Path(__file__).resolve().parent
PAGE_NAMES = [
    "Overview",
    "Data Management",
    "Optimization",
    "Collection Plan & Insights",
]
NAV_ICONS = ["📊", "🗃️", "⚙️", "🗺️"]
NAV_LABELS = [
    f"{icon}  {name}" for icon, name in zip(NAV_ICONS, PAGE_NAMES, strict=True)
]

st.set_page_config(
    page_title="Reverse Logistics Control Tower",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pio.templates.default = "plotly_white"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [
    "#2563EB",
    "#198754",
    "#D97706",
    "#DC2626",
    "#64748B",
]


@st.cache_data(show_spinner=False)
def _cached_default_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    return load_default_inputs(ROOT)


def _initialize_state() -> None:
    st.session_state.setdefault("dark_mode", False)
    if "stores" not in st.session_state:
        original, matrix, parameters = _cached_default_inputs()
        validated, report = validate_stores(original)
        st.session_state.stores_original = original.copy(deep=True)
        st.session_state.stores = validated
        st.session_state.distance_matrix = matrix
        st.session_state.distance_matrix_source = "Bundled sample matrix"
        st.session_state.distance_matrix_source = "Bundled sample matrix"
        st.session_state.store_validation_report = report
        st.session_state.parameters = parameters
        st.session_state.warehouse = parameters["warehouse"]
        st.session_state.optimization_config = {
            "vehicle_capacity": parameters["vehicle_capacity_crates"]["value"],
            "vehicle_count": 1,
            "number_of_slots": parameters["number_of_available_time_slots"]["value"],
            "slot_duration_minutes": parameters[
                "maximum_route_duration_minutes_per_slot"
            ]["value"],
            "route_duration_limit_minutes": parameters[
                "maximum_route_duration_minutes_per_slot"
            ]["value"],
            "max_routes_per_slot": parameters["maximum_routes_per_time_slot"]["value"],
            "vehicle_speed_kmh": parameters["average_vehicle_speed_km_per_hour"]["value"],
            "fixed_collection_time_minutes": parameters[
                "fixed_collection_time_minutes_per_store"
            ]["value"],
            "variable_collection_time_minutes_per_crate": parameters[
                "variable_collection_time_minutes_per_crate"
            ]["value"],
            "max_iterations": 100,
            "min_improvement_minutes": 0.01,
        }
        st.session_state.greedy_solution = None
        st.session_state.optimized_solution = None
        st.session_state.scenarios = {}
        st.session_state.last_optimization_error = None


def _inject_styles() -> None:
    css_path = ROOT / "assets" / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        dark_theme = ""
        if st.session_state.get("dark_mode", False):
            dark_theme = """
            :root {
                --navy: #E5EDF8;
                --main-bg: #0B1220;
                --card-bg: #111C2E;
                --secondary-bg: #1B2A41;
                --text-primary: #E6EDF7;
                --text-secondary: #A8B5C8;
                --text-muted: #8B9AAF;
                --border: #2B3A50;
                --blue: #60A5FA;
                --sidebar-bg: #0D1B2A;
                --selected-surface: #172437;
                --control-bg: #152238;
                --shadow: 0 1px 3px rgba(0, 0, 0, 0.24);
                --background-color: var(--main-bg);
                --secondary-background-color: var(--secondary-bg);
                --text-color: var(--text-primary);
                --primary-color: var(--blue);
            }

            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            .stApp {
                background-color: var(--main-bg);
                color: var(--text-primary);
            }

            [data-testid="stHeader"] {
                background-color: var(--main-bg);
            }

            [data-testid="stTextInput"] input,
            [data-testid="stNumberInput"] input,
            [data-testid="stDateInput"] input,
            [data-testid="stTimeInput"] input,
            [data-testid="stTextArea"] textarea,
            [data-testid="stSelectbox"] [data-baseweb="select"] > div,
            [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
            [data-testid="stFileUploader"] section {
                background-color: var(--control-bg);
                color: var(--text-primary);
                border-color: var(--border);
            }

            [data-testid="stSelectbox"] [role="listbox"],
            [data-testid="stMultiSelect"] [role="listbox"],
            [data-testid="stSelectbox"] [role="option"],
            [data-testid="stMultiSelect"] [role="option"] {
                background-color: var(--card-bg);
                color: var(--text-primary);
            }

            [data-testid="stWidgetLabel"],
            [data-testid="stWidgetLabel"] label,
            [data-testid="stMarkdownContainer"],
            [data-testid="stCaptionContainer"],
            [data-testid="stAlert"] {
                color: var(--text-primary);
            }

            [data-testid="stTable"],
            [data-testid="stDataFrame"] {
                background-color: var(--card-bg);
            }
            """
        st.markdown(
            f"<style>{css}\n{dark_theme}</style>",
            unsafe_allow_html=True,
        )


def _plotly_chart(figure: go.Figure, **kwargs: Any) -> None:
    dark_mode = bool(st.session_state.get("dark_mode", False))
    surface = "#111C2E" if dark_mode else "#FFFFFF"
    text_color = "#E6EDF7" if dark_mode else "#172B4D"
    figure.update_layout(
        template="plotly_dark" if dark_mode else "plotly_white",
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        font_color=text_color,
        title_font_color=text_color,
        legend_font_color=text_color,
    )
    figure.update_xaxes(
        color=text_color,
        title_font_color=text_color,
        tickfont_color=text_color,
    )
    figure.update_yaxes(
        color=text_color,
        title_font_color=text_color,
        tickfont_color=text_color,
    )
    figure.update_annotations(font_color=text_color)
    st.plotly_chart(figure, **kwargs)


def _page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="enterprise-page-header"><h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def _section_header(title: str) -> None:
    st.markdown(
        f'<div class="enterprise-section-header"><h2>{html.escape(title)}</h2></div>',
        unsafe_allow_html=True,
    )


def _status_badge(text: str, status: str = "neutral") -> str:
    allowed = {"success", "warning", "critical", "information", "neutral"}
    badge_status = status if status in allowed else "neutral"
    return (
        f'<span class="enterprise-badge enterprise-badge-{badge_status}">'
        f'{html.escape(text)}</span>'
    )


def _kpi_card(label: str, value: str, detail: str | None = None) -> None:
    detail_html = (
        f'<div class="enterprise-kpi-detail">{html.escape(detail)}</div>'
        if detail
        else ""
    )
    st.markdown(
        '<div class="enterprise-kpi">'
        f'<div class="enterprise-kpi-label">{html.escape(label)}</div>'
        f'<div class="enterprise-kpi-value">{html.escape(value)}</div>'
        f"{detail_html}</div>",
        unsafe_allow_html=True,
    )


def _kpi_grid(items: list[tuple[str, str, str | None]]) -> None:
    for start in range(0, len(items), 4):
        cols = st.columns(4)
        row = items[start:start + 4]
        for col, (label, value, detail) in zip(cols, row):
            with col:
                _kpi_card(label, value, detail)


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def _stores() -> pd.DataFrame:
    return st.session_state.stores


def _matrix() -> pd.DataFrame:
    return st.session_state.distance_matrix


def _config() -> dict[str, Any]:
    return st.session_state.optimization_config


def _current_store_report() -> pd.DataFrame:
    report = st.session_state.store_validation_report.copy()
    matrix_report = validate_distance_matrix(_matrix(), _stores())
    return pd.concat([report, pd.DataFrame(matrix_report)], ignore_index=True)


def _optimization_ready() -> tuple[bool, str]:
    report = _current_store_report()
    failed = report[report["Status"] == "Failed"]
    if not failed.empty:
        return False, "Resolve failed data or distance-matrix validation checks first."
    missing = {DEPOT_ID, *_stores()[STORE_ID].astype(str)}.difference(_matrix().index)
    if missing:
        return False, "Distance matrix does not cover every store and the warehouse."
    required_coordinates = {LATITUDE, LONGITUDE}
    if not required_coordinates.issubset(_stores().columns):
        return False, "Coordinates are required by the route model."
    return True, ""


def _current_parameters() -> dict[str, Any]:
    config = _config()
    return {
        "vehicle_capacity": int(config["vehicle_capacity"]),
        "vehicle_speed_kmh": float(config["vehicle_speed_kmh"]),
        "fixed_collection_time_minutes": float(
            config["fixed_collection_time_minutes"]
        ),
        "variable_collection_time_minutes_per_crate": float(
            config["variable_collection_time_minutes_per_crate"]
        ),
        "route_duration_limit_minutes": float(
            config["route_duration_limit_minutes"]
        ),
        "slot_duration_minutes": float(config["slot_duration_minutes"]),
        "number_of_slots": int(config["number_of_slots"]),
        "max_routes_per_slot": int(config["max_routes_per_slot"]),
    }


def _build_greedy_solution() -> dict[str, Any]:
    ready, explanation = _optimization_ready()
    if not ready:
        raise ValueError(explanation)
    parameters = _current_parameters()
    priority_stores = calculate_store_priorities(_stores())
    route_result = generate_routes(
        priority_stores,
        _matrix(),
        vehicle_capacity=parameters["vehicle_capacity"],
        vehicle_speed_kmh=parameters["vehicle_speed_kmh"],
        fixed_collection_time_minutes=parameters[
            "fixed_collection_time_minutes"
        ],
        variable_collection_time_minutes_per_crate=parameters[
            "variable_collection_time_minutes_per_crate"
        ],
        route_duration_limit_minutes=parameters[
            "route_duration_limit_minutes"
        ],
    )
    schedule = schedule_routes(
        route_result.routes,
        slot_duration_minutes=parameters["slot_duration_minutes"],
        max_routes_per_slot=parameters["max_routes_per_slot"],
        number_of_slots=parameters["number_of_slots"],
    )
    unserved = route_result.unserved_stores.copy()
    visited = {
        store_id
        for route in route_result.routes
        for store_id in route["sequence"][1:-1]
    }
    positive = set(
        _stores().loc[_stores()[DEMAND] > 0, STORE_ID].astype(str)
    )
    missing_positive = positive - visited
    for store_id in sorted(missing_positive):
        if store_id not in set(unserved.get(STORE_ID, pd.Series(dtype=str))):
            unserved.loc[len(unserved)] = [
                store_id,
                "infeasible",
                "positive_demand_store_not_routed",
            ]
    feasible = unserved.empty or not (unserved["status"] == "infeasible").any()
    return {
        "routes": route_result.routes,
        "schedule": schedule,
        "unserved_stores": unserved,
        "feasible": feasible,
        "parameters": parameters,
        "reason": "All positive-demand stores were routed and scheduled."
        if feasible
        else "One or more stores were reported as infeasible.",
    }


def _run_greedy() -> bool:
    try:
        candidate = _build_greedy_solution()
    except SchedulingInfeasibleError as exc:
        st.session_state.last_optimization_error = str(exc)
        st.session_state.last_infeasible_attempt = {
            "partial_schedule": exc.partial_schedule,
            "unscheduled_route_ids": exc.unscheduled_route_ids,
            "reason": str(exc),
        }
        st.error(f"Scheduling is infeasible: {exc}")
        return False
    except (ValueError, TypeError, KeyError) as exc:
        st.session_state.last_optimization_error = str(exc)
        st.error(f"Optimization could not be completed: {exc}")
        return False
    if not candidate["feasible"]:
        st.session_state.last_infeasible_attempt = candidate
        st.warning(
            "The attempted route plan is incomplete. The last successful greedy solution, "
            "if any, has been preserved."
        )
        return False
    st.session_state.greedy_solution = candidate
    st.session_state.optimized_solution = None
    st.session_state.last_optimization_error = None
    st.success("Greedy routes were generated and scheduled successfully.")
    return True


def _run_local_search() -> None:
    initial = st.session_state.greedy_solution
    if initial is None or not initial["feasible"]:
        st.error("Generate a feasible greedy solution before running local search.")
        return
    parameters = initial["parameters"]
    config = _config()
    try:
        result = improve_routes(
            initial["routes"],
            initial["schedule"],
            _stores(),
            _matrix(),
            vehicle_capacity=parameters["vehicle_capacity"],
            vehicle_speed_kmh=parameters["vehicle_speed_kmh"],
            fixed_collection_time_minutes=parameters[
                "fixed_collection_time_minutes"
            ],
            variable_collection_time_minutes_per_crate=parameters[
                "variable_collection_time_minutes_per_crate"
            ],
            route_duration_limit_minutes=parameters[
                "route_duration_limit_minutes"
            ],
            slot_duration_minutes=parameters["slot_duration_minutes"],
            max_routes_per_slot=parameters["max_routes_per_slot"],
            max_iterations=int(config["max_iterations"]),
            min_improvement_minutes=float(config["min_improvement_minutes"]),
        )
    except (ValueError, TypeError, KeyError) as exc:
        st.session_state.last_optimization_error = str(exc)
        st.error(f"Local search could not be completed: {exc}")
        return
    if not result.feasible:
        st.error("Local search returned an infeasible solution; prior results are preserved.")
        return
    st.session_state.optimized_solution = {
        "routes": result.optimized_routes,
        "schedule": result.optimized_schedule,
        "feasible": result.feasible,
        "reason": result.termination_reason,
        "parameters": parameters,
        "search_result": result,
    }
    st.session_state.last_optimization_error = None
    st.success("Local search completed; only feasible strict improvements were accepted.")


def _solution(name: str) -> dict[str, Any] | None:
    if name == "Optimized local search":
        return st.session_state.optimized_solution
    return st.session_state.greedy_solution


def _solution_unserved_stores(solution: dict[str, Any] | None) -> pd.DataFrame:
    """Return unserved stores safely for greedy and optimized result objects."""
    if solution is None:
        return pd.DataFrame()
    unserved = solution.get("unserved_stores")
    if unserved is not None:
        return unserved
    greedy = st.session_state.greedy_solution
    if greedy is not None:
        return greedy.get("unserved_stores", pd.DataFrame())
    return pd.DataFrame()


def _route_records_table(solution: dict[str, Any]) -> pd.DataFrame:
    slot_by_route = dict(
        zip(solution["schedule"]["Route ID"], solution["schedule"]["Time slot"])
    )
    parameters = solution["parameters"]
    rows = []
    for index, route in enumerate(solution["routes"]):
        rows.append(
            {
                "Route ID": route["route_id"],
                "Vehicle ID": "Vehicle 1",
                "Time slot": slot_by_route.get(route["route_id"]),
                "Ordered stores": "DEPOT → " + " → ".join(route["sequence"][1:-1]) + " → DEPOT",
                "Collection quantity (crates)": route["total_crates_collected"],
                "Remaining capacity (crates)": parameters["vehicle_capacity"]
                - route["total_crates_collected"],
                "Distance (km)": route["total_distance_km"],
                "Travel time (min)": route["total_travel_time_minutes"],
                "Collection time (min)": route["total_collection_time_minutes"],
                "Duration (min)": route["total_duration_minutes"],
                "Capacity utilization (%)": route["vehicle_utilization_percent"],
                "Feasible": route["total_duration_minutes"]
                <= parameters["route_duration_limit_minutes"] + 1e-9,
                "Color": route_color(index),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["Collection quantity (crates)"] = table[
            "Collection quantity (crates)"
        ].map(lambda value: format_count(value, "crates"))
        table["Remaining capacity (crates)"] = table[
            "Remaining capacity (crates)"
        ].map(lambda value: format_count(value, "crates"))
        table["Distance (km)"] = table["Distance (km)"].map(format_distance)
        table["Travel time (min)"] = table["Travel time (min)"].map(format_time)
        table["Collection time (min)"] = table[
            "Collection time (min)"
        ].map(format_time)
        table["Duration (min)"] = table["Duration (min)"].map(format_time)
        table["Capacity utilization (%)"] = table[
            "Capacity utilization (%)"
        ].map(format_percent)
    return table


def _render_alerts(solution: dict[str, Any] | None) -> None:
    stores = _stores()
    high_fill = stores[stores["Filling rate"] >= 0.90]
    left, right = st.columns(2)
    with left:
        st.subheader("Inventory alerts")
        if high_fill.empty:
            st.success("No stores are at or above 90% of storage capacity.")
        else:
            st.warning(f"{len(high_fill)} stores are at or above 90% filling rate.")
            st.dataframe(
                high_fill[[STORE_ID, STORE_NAME, DEMAND, STORAGE_CAPACITY, "Filling rate"]],
                width="stretch",
                hide_index=True,
            )
    with right:
        st.subheader("Operational alerts")
        if solution is None:
            st.info("Run the greedy heuristic to generate route-level alerts.")
            return
        served = {
            stop
            for route in solution["routes"]
            for stop in route["sequence"][1:-1]
        }
        high_priority_unserved = stores[
            (~stores[STORE_ID].isin(served)) & (stores["Collection priority score"] >= 0.5)
        ]
        unserved = _solution_unserved_stores(solution)
        if not unserved.empty:
            st.error(
                f"{len(unserved)} stores are explicitly listed as unserved/infeasible."
            )
        elif not high_priority_unserved.empty:
            st.warning(f"{len(high_priority_unserved)} high-priority stores are unserved.")
        else:
            st.success("All positive-demand stores are assigned.")
        over_duration = [
            route["route_id"]
            for route in solution["routes"]
            if route["total_duration_minutes"]
            > solution["parameters"]["route_duration_limit_minutes"]
        ]
        if over_duration:
            st.error(f"Routes over the duration limit: {', '.join(over_duration)}")
        utilization = [
            route["vehicle_utilization_percent"] for route in solution["routes"]
        ]
        if utilization and float(np.mean(utilization)) < 40:
            st.warning(
                "Average route vehicle-capacity utilization is low "
                f"({format_percent(float(np.mean(utilization))) })."
            )


def page_dashboard() -> None:
    _page_header(
        "Reverse Logistics Optimizer",
        "Decision support for reusable container collection planning.",
    )
    stores = _stores()
    solution = st.session_state.greedy_solution
    optimized = st.session_state.optimized_solution
    report = _current_store_report()
    failed_checks = int((report["Status"] == "Failed").sum())

    left, middle, right = st.columns(3)
    with left:
        st.markdown(
            _status_badge(
                "Data validated" if failed_checks == 0 else "Validation required",
                "success" if failed_checks == 0 else "warning",
            ),
            unsafe_allow_html=True,
        )
    with middle:
        if optimized is not None:
            status = ("Optimization complete", "success")
        elif solution is not None:
            status = ("Greedy solution available", "information")
        else:
            status = ("Optimization not run", "neutral")
        st.markdown(_status_badge(*status), unsafe_allow_html=True)
    with right:
        st.markdown(
            _status_badge("Baseline / one vehicle", "neutral"),
            unsafe_allow_html=True,
        )

    active_stores = int((stores[DEMAND] > 0).sum())
    crates = int(stores[DEMAND].sum())
    requests = int(stores[PICKUP_REQUEST].sum())
    routes = len(solution["routes"]) if solution else 0
    slots = solution["schedule"]["Time slot"].nunique() if solution and not solution["schedule"].empty else 0
    utilization = (
        float(
            sum(route["total_crates_collected"] for route in solution["routes"])
            / (len(solution["routes"]) * solution["parameters"]["vehicle_capacity"])
            * 100
        )
        if solution and solution["routes"]
        else 0.0
    )
    coverage = (
        100
        * len(
            {
                store
                for route in solution["routes"]
                for store in route["sequence"][1:-1]
            }
            & set(stores.loc[stores[DEMAND] > 0, STORE_ID])
        )
        / active_stores
        if solution and active_stores
        else 0.0
    )
    values = [
        ("Active stores", format_count(active_stores, "stores"), None),
        ("Available crates", format_count(crates, "crates"), None),
        ("Pickup requests", format_count(requests, "stores"), None),
        ("Generated routes", format_count(routes, "routes"), None),
        ("Vehicle utilization", format_percent(utilization), None),
        ("Store coverage", format_percent(coverage), None),
    ]
    _kpi_grid(values)

    if solution is not None:
        if optimized is not None:
            initial_distance = sum(
                float(route["total_distance_km"]) for route in solution["routes"]
            )
            optimized_distance = sum(
                float(route["total_distance_km"])
                for route in optimized["routes"]
            )
            initial_time = sum(
                float(route["total_duration_minutes"])
                for route in solution["routes"]
            )
            optimized_time = sum(
                float(route["total_duration_minutes"])
                for route in optimized["routes"]
            )
            with st.container(border=True):
                _section_header("Optimization outcome")
                st.markdown(
                    f"**Distance:** {format_distance(initial_distance)} → "
                    f"{format_distance(optimized_distance)} "
                    f"— absolute change {absolute_change(initial_distance, optimized_distance)} km  \n"
                    f"**Operational time:** {format_time(initial_time)} → "
                    f"{format_time(optimized_time)} "
                    f"— absolute change {absolute_change(initial_time, optimized_time)} min"
                )
        else:
            with st.container(border=True):
                _section_header("Optimization outcome")
                st.info("A feasible greedy solution is available. Run local search to generate an improved heuristic solution.")

    else:
        with st.container(border=True):
            _section_header("Optimization outcome")
            st.info("Run optimization to view the collection plan and performance results.")
            if st.button("Go to Optimization", key="overview_go_optimization", type="primary"):
                st.session_state.sidebar_navigation_request = NAV_LABELS[
                    PAGE_NAMES.index("Optimization")
                ]
                st.rerun()

    _section_header("Collection network")
    left, right = st.columns([2, 1])
    with left:
        inventory = stores.sort_values(DEMAND, ascending=True)
        inventory_fig = px.bar(
            inventory,
            x=DEMAND,
            y=STORE_ID,
            orientation="h",
            color="Filling rate",
            color_continuous_scale=["#2563EB", "#D97706", "#DC2626"],
            title="Current crate inventory by store",
        )
        inventory_fig.update_layout(
            xaxis_title="Inventory (crates)",
            yaxis_title="Store",
            template="plotly_white",
        )
        _plotly_chart(
            inventory_fig,
            width="stretch",
        )
    with right:
        filling_counts, filling_edges = np.histogram(
            stores["Filling rate"].dropna(),
            bins=10,
            range=(0, 1),
        )
        filling_centers = (filling_edges[:-1] + filling_edges[1:]) / 2
        filling_fig = px.line(
            pd.DataFrame({
                "Filling rate": filling_centers,
                "Stores": filling_counts,
            }),
            x="Filling rate",
            y="Stores",
            title="Store filling-rate distribution",
            markers=True,
            color_discrete_sequence=["#2563EB"],
        )
        filling_fig.update_layout(
            xaxis_title="Filling rate (0–1)",
            yaxis_title="Stores",
            template="plotly_white",
        )
        _plotly_chart(
            filling_fig,
            width="stretch",
        )
    _render_alerts(solution)


def page_store_inventory() -> None:
    _page_header(
        "Store Inventory",
        "Review store records, inventory levels, filling rates, and collection priority.",
    )
    stores = _stores()
    st.subheader("Filter store records")
    c1, c2, c3 = st.columns(3)
    ids = c1.multiselect("Store IDs", sorted(stores[STORE_ID].astype(str)), default=[])
    priority_min, priority_max = c2.slider(
        "Collection priority range", 0.0, 1.0, (0.0, 1.0), 0.01
    )
    fill_min, fill_max = c3.slider("Filling-rate range", 0.0, 1.0, (0.0, 1.0), 0.01)
    c1, c2 = st.columns(2)
    pickup_filter = c1.selectbox("Pickup request", ["All", "Requested", "Not requested"])
    max_inventory = int(stores[DEMAND].max()) if not stores.empty else 0
    inventory_range = c2.slider(
        "Current crate quantity",
        0,
        max(1, max_inventory),
        (0, max(1, max_inventory)),
    )
    filtered = stores[
        stores["Collection priority score"].between(priority_min, priority_max)
        & stores["Filling rate"].between(fill_min, fill_max)
        & stores[DEMAND].between(inventory_range[0], inventory_range[1])
    ]
    if ids:
        filtered = filtered[filtered[STORE_ID].astype(str).isin(ids)]
    if pickup_filter == "Requested":
        filtered = filtered[stores[PICKUP_REQUEST] == 1]
    elif pickup_filter == "Not requested":
        filtered = filtered[stores[PICKUP_REQUEST] == 0]
    display_store_table = filtered.rename(
        columns={
            DEMAND: "Inventory (crates)",
            STORAGE_CAPACITY: "Storage capacity (crates)",
            "Filling rate": "Filling rate (0–1)",
            "Collection priority score": "Collection priority (0–1)",
            PICKUP_REQUEST: "Pickup request (0/1)",
        }
    ).copy()
    st.dataframe(display_store_table, width="stretch", hide_index=True)


def page_data_upload_validation() -> None:
    _page_header(
        "Data Upload & Validation",
        "Upload and validate store data without silently dropping or repairing records.",
    )
    st.markdown("**Step 1 — Upload data**")
    st.caption("Accepted format: CSV. Required store fields are validated before loading.")
    with st.expander("Upload store CSV", expanded=True):
        with st.form("store_upload_form"):
            store_file = st.file_uploader(
                "Store dataset (CSV)", type=["csv"], key="store_csv_upload"
            )
            submit = st.form_submit_button("Validate and load uploaded data")
        if submit and store_file is not None:
            try:
                candidate = pd.read_csv(io.BytesIO(store_file.getvalue()))
                validated, report = validate_stores(candidate)
                st.session_state.upload_validation_report = report
                failures = report[report["Status"] == "Failed"]
                if not failures.empty:
                    st.error(
                        "The uploaded dataset has validation failures; "
                        "the last valid dataset is retained."
                    )
                else:
                    st.session_state.stores_original = candidate.copy(deep=True)
                    st.session_state.stores = validated
                    st.session_state.store_validation_report = report
                    st.session_state.greedy_solution = None
                    st.session_state.optimized_solution = None
                    st.success(f"Loaded {len(validated)} validated store records.")
                    if set(validated[STORE_ID].astype(str)) != set(_matrix().index) - {DEPOT_ID}:
                        st.warning("The current distance matrix does not match these store IDs.")
            except (ValueError, KeyError, pd.errors.ParserError) as exc:
                st.error(f"Could not load upload: {exc}")
        elif submit:
            st.warning("Choose a store CSV before submitting.")

    if "upload_validation_report" in st.session_state:
        st.markdown("**Step 2 — Review validation**")
        st.subheader("Latest upload validation report")
        st.dataframe(
            st.session_state.upload_validation_report,
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Step 3 — Review current data**")
    st.subheader("Validation report")
    report = _current_store_report()
    st.dataframe(report, width="stretch", hide_index=True)
    st.download_button(
        "Download validated dataset",
        _csv_bytes(_stores()),
        file_name="validated_stores.csv",
        mime="text/csv",
    )


def page_distance_matrix() -> None:
    _page_header(
        "Distance Matrix",
        "Upload or calculate the depot-to-store distance matrix used by route evaluation.",
    )
    source = getattr(st.session_state, "distance_matrix_source", "Bundled sample matrix")
    st.markdown(
        _status_badge(f"Current source: {source}", "information"),
        unsafe_allow_html=True,
    )
    st.subheader("Upload distance matrix")
    matrix_file = st.file_uploader(
        "Distance matrix (CSV)", type=["csv"], key="distance_matrix_csv_upload"
    )
    if st.button("Validate and load uploaded matrix"):
        if matrix_file is None:
            st.warning("Choose a distance matrix CSV before submitting.")
        else:
            try:
                uploaded_matrix = pd.read_csv(
                    io.BytesIO(matrix_file.getvalue())
                ).set_index("NodeID")
                matrix_report = validate_distance_matrix(uploaded_matrix, _stores())
                st.dataframe(
                    pd.DataFrame(matrix_report),
                    width="stretch",
                    hide_index=True,
                )
                if any(row["Status"] == "Failed" for row in matrix_report):
                    st.error("Uploaded matrix is invalid; the current matrix was retained.")
                else:
                    st.session_state.distance_matrix = uploaded_matrix
                    st.session_state.distance_matrix_source = "Uploaded matrix"
                    st.success("Loaded the validated distance matrix.")
            except (ValueError, KeyError, pd.errors.ParserError) as exc:
                st.error(f"Could not load distance matrix: {exc}")

    if {LATITUDE, LONGITUDE}.issubset(_stores().columns):
        if st.button("Build straight-line distance matrix from supplied coordinates"):
            try:
                warehouse = st.session_state.warehouse
                matrix = build_geodesic_matrix(
                    _stores(),
                    warehouse["latitude"],
                    warehouse["longitude"],
                )
                st.session_state.distance_matrix = matrix
                st.session_state.distance_matrix_source = "Generated geodesic matrix"
                st.success(
                    "Built geodesic distances from supplied coordinates "
                    "(not road distances)."
                )
            except (ValueError, TypeError) as exc:
                st.error(f"Could not build distance matrix: {exc}")
    else:
        st.warning(
            "Coordinates are missing. Geographic visualization and "
            "coordinate-derived distances are unavailable."
        )

    st.subheader("Current distance matrix")
    st.caption(
        "Distances are in kilometres. The bundled and generated matrices use "
        "straight-line/geodesic values, not road-network travel distances."
    )
    display_matrix = _matrix().copy()
    display_matrix.index.name = "Node ID"
    display_matrix.columns = [f"{column} (km)" for column in display_matrix.columns]
    st.dataframe(display_matrix, width="stretch")


def page_optimization_configuration() -> None:
    _section_header("Configuration")
    ready, explanation = _optimization_ready()
    if not ready:
        st.error(explanation)
        st.dataframe(_current_store_report(), width="stretch", hide_index=True)
        return

    config = _config()
    _section_header("Vehicle configuration")
    cols = st.columns(4)
    config["vehicle_capacity"] = cols[0].number_input(
        "Vehicle capacity (crates)", min_value=1, value=int(config["vehicle_capacity"]), step=1
    )
    cols[1].number_input("Available vehicles", min_value=1, value=1, disabled=True)
    config["number_of_slots"] = cols[2].number_input(
        "Available time slots", min_value=1, value=int(config["number_of_slots"]), step=1
    )
    config["slot_duration_minutes"] = cols[3].number_input(
        "Slot duration (minutes)", min_value=1.0,
        value=float(config["slot_duration_minutes"]), step=15.0,
    )
    _section_header("Collection and scheduling")
    cols = st.columns(4)
    config["route_duration_limit_minutes"] = cols[0].number_input(
        "Max route duration (minutes)", min_value=1.0,
        value=float(config["route_duration_limit_minutes"]), step=15.0,
    )
    config["max_routes_per_slot"] = cols[1].number_input(
        "Maximum routes per slot", min_value=1, value=int(config["max_routes_per_slot"]), step=1
    )
    config["vehicle_speed_kmh"] = cols[2].number_input(
        "Average speed (km/h)", min_value=0.1, value=float(config["vehicle_speed_kmh"]), step=1.0
    )
    config["max_iterations"] = cols[3].number_input(
        "Local-search iterations", min_value=0, max_value=10000,
        value=int(config["max_iterations"]), step=10,
    )
    _section_header("Optimization settings")
    cols = st.columns(3)
    config["fixed_collection_time_minutes"] = cols[0].number_input(
        "Fixed service time (min/store)", min_value=0.0,
        value=float(config["fixed_collection_time_minutes"]), step=0.5,
    )
    config["variable_collection_time_minutes_per_crate"] = cols[1].number_input(
        "Variable service time (min/crate)", min_value=0.0,
        value=float(config["variable_collection_time_minutes_per_crate"]), step=0.05,
    )
    config["min_improvement_minutes"] = cols[2].number_input(
        "Minimum improvement (min)", min_value=0.001,
        value=float(config["min_improvement_minutes"]), step=0.01, format="%.3f",
    )
    st.session_state.optimization_config = config
    st.info(
        "Current route generation supports one vehicle making sequential depot-return trips. "
        "The fleet-size control is fixed at one; multiple simultaneous vehicles are not modeled."
    )


def page_optimization_execution() -> None:
    _section_header("Optimization Execution")
    ready, explanation = _optimization_ready()
    if not ready:
        st.error(explanation)
        return
    config = _config()
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="enterprise-kpi">'
            '<div class="enterprise-kpi-label">Selected methods</div>'
            '<div class="enterprise-kpi-detail">Greedy Heuristic → Local Search</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="enterprise-kpi">'
            '<div class="enterprise-kpi-label">Execution capacity</div>'
            f'<div class="enterprise-kpi-detail">{format_count(config["vehicle_capacity"], "crates")} · '
            f'{format_count(config["number_of_slots"], "slots")}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    actions = st.columns(3)
    if actions[0].button("Run Greedy Heuristic", type="primary", width="stretch"):
        _run_greedy()
    if actions[1].button("Run Local Search", width="stretch"):
        _run_local_search()
    if actions[2].button("Run Complete Optimization", width="stretch"):
        if _run_greedy():
            _run_local_search()


def page_optimization_results() -> None:
    _section_header("Results Preview")
    if st.session_state.greedy_solution is not None:
        solution = st.session_state.greedy_solution
        st.subheader("Initial greedy route plan")
        st.caption(solution["reason"])
        st.dataframe(_route_records_table(solution), width="stretch", hide_index=True)
        st.dataframe(solution["schedule"], width="stretch", hide_index=True)
        if st.session_state.optimized_solution is not None:
            optimized = st.session_state.optimized_solution
            result: LocalSearchResult = optimized["search_result"]
            st.subheader("Optimized solution")
            columns = st.columns(4)
            optimized_kpis = [
                ("Time saved", format_time(result.time_saved_minutes), None),
                ("Distance change", format_distance(result.distance_saved_km), None),
                ("Accepted moves", format_count(
                    result.relocation_moves_accepted
                    + result.swap_moves_accepted
                    + result.two_opt_moves_accepted,
                    "moves",
                ), None),
                ("Iterations", format_count(result.iterations, "iterations"), None),
            ]
            for col, (label, value, detail) in zip(columns, optimized_kpis):
                with col:
                    _kpi_card(label, value, detail)
            st.dataframe(_route_records_table(optimized), width="stretch", hide_index=True)
            with st.expander("Local-search convergence and move counts"):
                st.write(
                    f"Relocate: {result.relocation_moves_accepted} · "
                    f"Swap: {result.swap_moves_accepted} · "
                    f"2-opt: {result.two_opt_moves_accepted} · "
                    f"Termination: {result.termination_reason}"
                )
                st.line_chart(
                    result.convergence_history.set_index("Iteration")["Total route time (min)"]
                )
        unserved = _solution_unserved_stores(solution)
        if not unserved.empty:
            st.error("Unserved stores are explicitly listed below.")
            st.dataframe(unserved, width="stretch", hide_index=True)
    else:
        st.info("No route plan is available yet. Run optimization in the Execution view.")


def page_optimization() -> None:
    _page_header(
        "Optimization Centre",
        "Configure, execute and evaluate the collection optimization process.",
    )

    ready, explanation = _optimization_ready()
    status_label = "Ready to optimize" if ready else "Configuration required"
    status_kind = "success" if ready else "warning"
    greedy_available = st.session_state.greedy_solution is not None
    optimized_available = st.session_state.optimized_solution is not None
    st.markdown(
        _status_badge(status_label, status_kind)
        + " "
        + _status_badge(
            "Optimized result available" if optimized_available
            else "Greedy result available" if greedy_available
            else "No result generated",
            "information" if greedy_available or optimized_available else "neutral",
        ),
        unsafe_allow_html=True,
    )

    _section_header("1. Optimization configuration")
    if not ready:
        st.error(explanation)
        st.dataframe(_current_store_report(), width="stretch", hide_index=True)
        return

    config = _config()
    st.markdown("**Vehicle configuration**")
    cols = st.columns(4)
    config["vehicle_capacity"] = cols[0].number_input(
        "Vehicle capacity (crates)",
        min_value=1,
        value=int(config["vehicle_capacity"]),
        step=1,
    )
    cols[1].number_input(
        "Available vehicles",
        min_value=1,
        value=1,
        disabled=True,
        help="The existing model supports one sequential vehicle.",
    )
    config["number_of_slots"] = cols[2].number_input(
        "Available time slots",
        min_value=1,
        value=int(config["number_of_slots"]),
        step=1,
    )
    config["slot_duration_minutes"] = cols[3].number_input(
        "Slot duration (minutes)",
        min_value=1.0,
        value=float(config["slot_duration_minutes"]),
        step=15.0,
    )

    st.markdown("**Collection and scheduling configuration**")
    cols = st.columns(4)
    config["route_duration_limit_minutes"] = cols[0].number_input(
        "Max route duration (minutes)",
        min_value=1.0,
        value=float(config["route_duration_limit_minutes"]),
        step=15.0,
    )
    config["max_routes_per_slot"] = cols[1].number_input(
        "Maximum routes per slot",
        min_value=1,
        value=int(config["max_routes_per_slot"]),
        step=1,
    )
    config["vehicle_speed_kmh"] = cols[2].number_input(
        "Average speed (km/h)",
        min_value=0.1,
        value=float(config["vehicle_speed_kmh"]),
        step=1.0,
    )
    config["max_iterations"] = cols[3].number_input(
        "Local-search iterations",
        min_value=0,
        max_value=10000,
        value=int(config["max_iterations"]),
        step=10,
    )

    st.markdown("**Optimization settings**")
    cols = st.columns(3)
    config["fixed_collection_time_minutes"] = cols[0].number_input(
        "Fixed service time (min/store)",
        min_value=0.0,
        value=float(config["fixed_collection_time_minutes"]),
        step=0.5,
    )
    config["variable_collection_time_minutes_per_crate"] = cols[1].number_input(
        "Variable service time (min/crate)",
        min_value=0.0,
        value=float(config["variable_collection_time_minutes_per_crate"]),
        step=0.05,
    )
    config["min_improvement_minutes"] = cols[2].number_input(
        "Minimum improvement (min)",
        min_value=0.001,
        value=float(config["min_improvement_minutes"]),
        step=0.01,
        format="%.3f",
    )
    st.session_state.optimization_config = config

    _section_header("2. Run optimization")
    st.caption(
        "Greedy creates the initial feasible plan. Local search improves it within existing slots "
        "and constraints. Complete Optimization runs both stages."
    )
    actions = st.columns(3)
    if actions[0].button("Run Greedy Heuristic", type="primary", width="stretch"):
        _run_greedy()
    if actions[1].button("Run Local Search", width="stretch"):
        _run_local_search()
    if actions[2].button("Run Complete Optimization", width="stretch"):
        if _run_greedy():
            _run_local_search()

    if st.session_state.last_optimization_error:
        st.warning(st.session_state.last_optimization_error)

    _section_header("3. Optimization results")
    page_optimization_results()

    _section_header("4. Solution explanation")
    greedy = st.session_state.greedy_solution
    optimized = st.session_state.optimized_solution
    if greedy is None:
        st.info("No result is available to explain. Run the greedy or complete optimization action.")
    else:
        active = optimized if optimized is not None else greedy
        served_count = sum(len(route["sequence"][1:-1]) for route in active["routes"])
        crates = sum(int(route["total_crates_collected"]) for route in active["routes"])
        unserved = _solution_unserved_stores(active)
        infeasible_count = (
            int((unserved["status"] == "infeasible").sum())
            if unserved is not None and not unserved.empty and "status" in unserved
            else 0
        )
        feasibility = "Feasible" if active["feasible"] else "Incomplete or infeasible"
        st.markdown(
            f"**Current result:** {feasibility}. The selected heuristic plan includes "
            f"{format_count(served_count, 'stores')} and collects "
            f"{format_count(crates, 'crates')} across "
            f"{format_count(len(active['routes']), 'routes')}."
        )
        if infeasible_count:
            st.warning(
                f"{format_count(infeasible_count, 'stores')} are explicitly infeasible "
                "under the existing route constraints."
            )
        else:
            st.success("All required positive-demand stores are covered by the generated plan.")
        st.caption(
            "This is a heuristic solution; feasibility does not prove global optimality."
        )

    if st.session_state.greedy_solution is not None:
        st.divider()
        if st.button("Continue to Collection Plan & Insights", type="primary"):
            st.session_state.sidebar_navigation_request = NAV_LABELS[
                PAGE_NAMES.index("Collection Plan & Insights")
            ]
            st.rerun()


def _make_route_layers_map(
    solution_layers: list[tuple[str, dict[str, Any], bool, bool]],
    selected_route: str,
    selected_slot: str,
    show_markers: bool,
    show_lines: bool,
    *,
    show_layer_control: bool = True,
) -> folium.Map:
    stores = _stores()
    warehouse = st.session_state.warehouse
    center = [
        float(warehouse["latitude"]),
        float(warehouse["longitude"]),
    ]
    map_view = folium.Map(location=center, zoom_start=13, control_scale=True, tiles="OpenStreetMap")
    store_lookup = stores.set_index(STORE_ID).to_dict("index")
    if show_markers:
        folium.Marker(
            center,
            popup=f"{warehouse['name']} · Central warehouse",
            tooltip="Central warehouse / depot",
            icon=folium.Icon(color="darkblue", icon="home", prefix="fa"),
        ).add_to(map_view)
        for store_id, record in store_lookup.items():
            if pd.isna(record.get(LATITUDE)) or pd.isna(record.get(LONGITUDE)):
                continue
            folium.CircleMarker(
                [float(record[LATITUDE]), float(record[LONGITUDE])],
                radius=5,
                color="#64748b",
                fill=True,
                fill_opacity=0.85,
                tooltip=f"{store_id} · {record.get(STORE_NAME, '')}",
                popup=(
                    f"<b>{store_id}</b><br>{record.get(STORE_NAME, '')}"
                    f"<br>Inventory: {record[DEMAND]} crates"
                    f"<br>Priority: {format_ratio(record.get('Collection priority score', 0))}"
                ),
            ).add_to(map_view)
    for layer_name, solution, show_by_default, dashed_lines in solution_layers:
        route_layer: folium.Map | folium.FeatureGroup
        if show_layer_control:
            route_layer = folium.FeatureGroup(
                name=layer_name,
                show=show_by_default,
                overlay=True,
                control=True,
            ).add_to(map_view)
        else:
            route_layer = map_view

        slot_by_route = dict(zip(
            solution["schedule"]["Route ID"],
            solution["schedule"]["Time slot"],
        ))
        routes = solution["routes"]
        visible_routes = routes if selected_route == "All routes" else [
            route for route in routes if route["route_id"] == selected_route
        ]
        if selected_slot != "All slots":
            visible_routes = [
                route
                for route in visible_routes
                if str(slot_by_route.get(route["route_id"])) == selected_slot
            ]

        route_order = {route["route_id"]: index for index, route in enumerate(routes)}
        for route in visible_routes:
            route_id = route["route_id"]
            color = route_color(route_order[route_id])
            route_slot = slot_by_route.get(route_id)
            slot_label = "Unscheduled" if pd.isna(route_slot) else str(route_slot)
            latlon = [center]
            for stop_number, store_id in enumerate(route["sequence"][1:-1], start=1):
                record = store_lookup[store_id]
                point = [float(record[LATITUDE]), float(record[LONGITUDE])]
                latlon.append(point)
                if show_markers:
                    folium.Marker(
                        point,
                        tooltip=f"{route_id} · Stop {stop_number} · {store_id}",
                        popup=(
                            f"<b>{store_id}</b><br>Inventory: {record[DEMAND]} crates"
                            f"<br>Collection quantity: {record[DEMAND]} crates"
                            f"<br>Priority: {format_ratio(record.get('Collection priority score', 0))}"
                            f"<br>Vehicle 1<br>Route {route_id}<br>Time slot {slot_label}"
                            f"<br>Plan: {layer_name}"
                        ),
                        icon=folium.DivIcon(
                            html=(
                                f'<div style="background:{color};color:white;border-radius:50%;'
                                f'width:24px;height:24px;text-align:center;line-height:24px;'
                                f'font-weight:bold;border:2px solid white">{stop_number}</div>'
                            )
                        ),
                    ).add_to(route_layer)
            latlon.append(center)
            if show_lines:
                folium.PolyLine(
                    latlon,
                    color=color,
                    weight=4,
                    opacity=0.8,
                    dash_array="8, 6" if dashed_lines else None,
                    tooltip=f"{layer_name} · {route_id} · Slot {slot_label} · straight-line connections",
                ).add_to(route_layer)

    if show_layer_control:
        folium.LayerControl(collapsed=False).add_to(map_view)
    return map_view


def _make_route_map(
    solution: dict[str, Any],
    selected_route: str,
    selected_slot: str,
    show_markers: bool,
    show_lines: bool,
) -> folium.Map:
    return _make_route_layers_map(
        [("Route plan", solution, True, False)],
        selected_route,
        selected_slot,
        show_markers,
        show_lines,
        show_layer_control=False,
    )


def page_route_explorer() -> None:
    _section_header("Geographic route view")
    solution_kind = st.radio(
        "Solution",
        ["Initial greedy", "Optimized local search"],
        horizontal=True,
        key="map_solution",
    )
    solution = _solution(solution_kind)
    if solution is None:
        st.info("Generate a feasible route plan on the Optimization Centre page.")
        return
    if not {LATITUDE, LONGITUDE}.issubset(_stores().columns):
        st.warning("Coordinates are unavailable; geographic mapping cannot be displayed.")
        return
    if _stores()[[LATITUDE, LONGITUDE]].isna().any().any():
        st.warning("Some coordinates are missing; fix them before displaying the map.")
        return
    route_names = ["All routes"] + [route["route_id"] for route in solution["routes"]]
    col1, col2, col3, col4 = st.columns(4)
    selected_route = col1.selectbox("Route filter", route_names)
    slot_names = ["All slots"] + sorted(
        str(int(slot)) for slot in solution["schedule"]["Time slot"].dropna().unique()
    )
    selected_slot = col2.selectbox("Time-slot filter", slot_names)
    col3.selectbox("Vehicle", ["Vehicle 1"], disabled=True)
    show_markers = col4.toggle("Show store markers", value=True)
    show_lines = st.toggle("Show route lines", value=True)
    st.caption("Straight-line segments use the project's geodesic distance matrix; actual road paths may differ.")
    map_view = _make_route_map(
        solution, selected_route, selected_slot, show_markers, show_lines
    )
    st_folium(map_view, use_container_width=True, height=580, returned_objects=[])
    table = _route_records_table(solution)
    st.subheader("Route details")
    if selected_route != "All routes":
        table = table[table["Route ID"] == selected_route]
    if selected_slot != "All slots":
        table = table[table["Time slot"].astype(str) == selected_slot]
    st.dataframe(table, width="stretch", hide_index=True)
    chosen = st.selectbox(
        "View complete stop sequence",
        [route["route_id"] for route in solution["routes"]],
    )
    if chosen:
        selected = next(route for route in solution["routes"] if route["route_id"] == chosen)
        st.code(" → ".join(selected["sequence"]), language=None)


def page_space_time() -> None:
    _section_header("Scheduling and route insights")
    kind = st.radio("Route set", ["Initial greedy", "Optimized local search"], horizontal=True)
    solution = _solution(kind)
    if solution is None:
        st.info("Generate a route plan before viewing vehicle activity.")
        return
    if not solution["routes"]:
        st.warning("There are no generated routes to visualize.")
        return
    parameters = solution["parameters"]
    total_distance = sum(float(route["total_distance_km"]) for route in solution["routes"])
    total_duration = sum(float(route["total_duration_minutes"]) for route in solution["routes"])
    occupied_slots = int(solution["schedule"]["Time slot"].nunique()) if not solution["schedule"].empty else 0
    _kpi_grid([
        ("Routes", format_count(len(solution["routes"]), "routes"), None),
        ("Distance", format_distance(total_distance), "Geodesic planning distance"),
        ("Operating time", format_time(total_duration), "Travel plus collection"),
        ("Used time slots", format_count(occupied_slots, "slots"), None),
    ])
    _plotly_chart(
        build_vehicle_gantt(
            solution["routes"],
            solution["schedule"],
            _stores(),
            _matrix(),
            parameters["vehicle_speed_kmh"],
            parameters["fixed_collection_time_minutes"],
            parameters["variable_collection_time_minutes_per_crate"],
            parameters["slot_duration_minutes"],
        ),
        width="stretch",
    )
    occupancy = slot_utilization_frame(
        solution["schedule"], parameters["slot_duration_minutes"]
    )
    st.subheader("Time-slot occupancy")
    st.dataframe(occupancy, width="stretch", hide_index=True)
    if not occupancy.empty:
        longest = max(solution["routes"], key=lambda item: item["total_duration_minutes"])
        longest_service = max(solution["routes"], key=lambda item: item["total_collection_time_minutes"])
        st.info(
            f"Longest route: {longest['route_id']} ({format_time(longest['total_duration_minutes'])}). "
            f"Longest collection service: {longest_service['route_id']} "
            f"({format_time(longest_service['total_collection_time_minutes'])}). "
            "Unused slot capacity is shown as idle; no vehicle overlap is inferred."
        )


def _comparison_table() -> pd.DataFrame | None:
    initial = st.session_state.greedy_solution
    optimized = st.session_state.optimized_solution
    if initial is None or optimized is None:
        return None
    parameters = initial["parameters"]
    return compare_solutions(
        _stores(),
        initial["routes"],
        initial["schedule"],
        optimized["routes"],
        optimized["schedule"],
        _matrix(),
        vehicle_capacity=parameters["vehicle_capacity"],
        vehicle_speed_kmh=parameters["vehicle_speed_kmh"],
        fixed_collection_time_minutes=parameters["fixed_collection_time_minutes"],
        variable_collection_time_minutes_per_crate=parameters[
            "variable_collection_time_minutes_per_crate"
        ],
        slot_duration_minutes=parameters["slot_duration_minutes"],
        bottles_per_crate=st.session_state.parameters["crate"]["bottles_per_crate"],
        route_duration_limit_minutes=parameters["route_duration_limit_minutes"],
        number_of_available_time_slots=parameters["number_of_slots"],
    )


def _combined_operational_comparison(indexed: pd.DataFrame) -> go.Figure:
    """Build one grouped chart for baseline/optimized distance and operating time."""
    rows = [
        {
            "Metric": "Distance (km)",
            "Solution": "Initial",
            "Value": float(indexed.loc["Total distance travelled", "Initial Greedy"]),
            "Label": format_distance(indexed.loc["Total distance travelled", "Initial Greedy"]),
        },
        {
            "Metric": "Distance (km)",
            "Solution": "Optimized",
            "Value": float(indexed.loc["Total distance travelled", "Optimized Heuristic"]),
            "Label": format_distance(indexed.loc["Total distance travelled", "Optimized Heuristic"]),
        },
        {
            "Metric": "Operating time (min)",
            "Solution": "Initial",
            "Value": float(indexed.loc["Total operational time", "Initial Greedy"]),
            "Label": format_time(indexed.loc["Total operational time", "Initial Greedy"]),
        },
        {
            "Metric": "Operating time (min)",
            "Solution": "Optimized",
            "Value": float(indexed.loc["Total operational time", "Optimized Heuristic"]),
            "Label": format_time(indexed.loc["Total operational time", "Optimized Heuristic"]),
        },
    ]
    frame = pd.DataFrame(rows)
    figure = px.bar(
        frame,
        x="Metric",
        y="Value",
        color="Solution",
        barmode="group",
        text="Label",
        color_discrete_map={"Initial": "#2563EB", "Optimized": "#198754"},
        title="Baseline vs optimized operational performance",
    )
    figure.update_traces(textposition="outside")
    figure.update_layout(
        yaxis_title="Value",
        xaxis_title="Operational measure",
        template="plotly_white",
        legend_title="Solution",
        bargap=0.18,
        bargroupgap=0.08,
    )
    return figure


def page_benchmarking() -> None:
    _page_header(
        "Performance Comparison",
        "Compare the initial and optimized plans using recalculated operational performance.",
    )
    summary = _comparison_table()
    if summary is None:
        st.info("Run Complete Optimization to compare the initial and improved solutions.")
        return

    indexed = summary.set_index("KPI")
    metrics = [
        "Total distance travelled",
        "Total operational time",
        "Vehicle capacity utilization",
        "Total time-slot utilization",
        "Percentage of stores served",
    ]
    _kpi_grid([
        (
            kpi,
            (
                format_distance(indexed.loc[kpi, "Optimized Heuristic"])
                if indexed.loc[kpi, "Unit"] == "km"
                else format_time(indexed.loc[kpi, "Optimized Heuristic"])
                if indexed.loc[kpi, "Unit"] == "minutes"
                else format_percent(indexed.loc[kpi, "Optimized Heuristic"])
                if indexed.loc[kpi, "Unit"] == "%"
                else str(indexed.loc[kpi, "Optimized Heuristic"])
            ),
            (
                f"Baseline: {format_distance(indexed.loc[kpi, 'Initial Greedy'])}"
                if indexed.loc[kpi, "Unit"] == "km"
                else f"Baseline: {format_time(indexed.loc[kpi, 'Initial Greedy'])}"
                if indexed.loc[kpi, "Unit"] == "minutes"
                else f"Baseline: {format_percent(indexed.loc[kpi, 'Initial Greedy'])}"
                if indexed.loc[kpi, "Unit"] == "%"
                else f"Baseline: {indexed.loc[kpi, 'Initial Greedy']}"
            ),
        )
        for kpi in metrics
    ])

    _plotly_chart(
        _combined_operational_comparison(indexed),
        width="stretch",
    )

    with st.expander("Detailed KPI comparison"):
        display_summary = summary.copy()
        display_summary["Relative / percentage-point change"] = [
            percentage_point_change(row["Initial Greedy"], row["Optimized Heuristic"])
            if row["Unit"] == "%"
            else safe_relative_change(row["Initial Greedy"], row["Optimized Heuristic"])
            for _, row in display_summary.iterrows()
        ]
        st.dataframe(display_summary, width="stretch", hide_index=True)


def page_benchmarking_detailed() -> None:
    _page_header(
        "Performance Benchmarking",
        "KPIs are independently recalculated from original demand, distance matrix, route sequences, and final schedules.",
    )
    summary = _comparison_table()
    if summary is None:
        st.info("Run Complete Optimization to compare the initial and improved solutions.")
        return
    display_summary = summary.copy()
    display_summary["Relative change (%)"] = [
        (
            percentage_point_change(row["Initial Greedy"], row["Optimized Heuristic"])
            if row["Unit"] == "%"
            else safe_relative_change(row["Initial Greedy"], row["Optimized Heuristic"])
        )
        for _, row in display_summary.iterrows()
    ]
    def format_summary_value(row: pd.Series) -> tuple[str, str]:
        unit = row["Unit"]
        if unit == "km":
            return format_distance(row["Initial Greedy"]), format_distance(row["Optimized Heuristic"])
        if unit == "minutes":
            return format_time(row["Initial Greedy"]), format_time(row["Optimized Heuristic"])
        if unit == "%":
            return format_percent(row["Initial Greedy"]), format_percent(row["Optimized Heuristic"])
        if unit in {"routes", "slots", "stores", "crates", "bottles"}:
            return (
                format_count(row["Initial Greedy"], unit),
                format_count(row["Optimized Heuristic"], unit),
            )
        return str(row["Initial Greedy"]), str(row["Optimized Heuristic"])
    display_values = display_summary.apply(format_summary_value, axis=1)
    display_summary["Initial Greedy"] = [value[0] for value in display_values]
    display_summary["Optimized Heuristic"] = [value[1] for value in display_values]
    st.dataframe(display_summary, width="stretch", hide_index=True)
    indexed = summary.set_index("KPI")
    metrics = [
        "Total distance travelled",
        "Total operational time",
        "Vehicle capacity utilization",
        "Total time-slot utilization",
        "Percentage of stores served",
    ]
    for kpi in metrics:
        row = indexed.loc[kpi]
        left, right = st.columns(2)
        unit = row["Unit"]
        if unit == "km":
            optimized_value = format_distance(row["Optimized Heuristic"])
            initial_value = format_distance(row["Initial Greedy"])
            change_detail = f"Absolute change: {absolute_change(row['Initial Greedy'], row['Optimized Heuristic'])} km"
        elif unit == "minutes":
            optimized_value = format_time(row["Optimized Heuristic"])
            initial_value = format_time(row["Initial Greedy"])
            change_detail = f"Absolute change: {absolute_change(row['Initial Greedy'], row['Optimized Heuristic'])} min"
        elif unit == "%":
            optimized_value = format_percent(row["Optimized Heuristic"])
            initial_value = format_percent(row["Initial Greedy"])
            change_detail = (
                "Difference: "
                + percentage_point_change(
                    row["Initial Greedy"], row["Optimized Heuristic"]
                )
            )
        else:
            optimized_value = str(row["Optimized Heuristic"])
            initial_value = str(row["Initial Greedy"])
            change_detail = "Absolute change: " + absolute_change(
                row["Initial Greedy"], row["Optimized Heuristic"]
            )
        with left:
            _kpi_card(
                kpi,
                optimized_value,
                change_detail,
            )
        with right:
            _kpi_card(
                "Initial greedy",
                initial_value,
                "Baseline comparison",
            )

    st.subheader("Visual comparison")
    _plotly_chart(
        _combined_operational_comparison(indexed),
        width="stretch",
    )
    cols = st.columns(2)
    for col, kpi, title in [
        (cols[0], "Vehicle capacity utilization", "Vehicle capacity utilization"),
        (cols[1], "Total time-slot utilization", "Time-slot utilization"),
    ]:
        figure = go.Figure(
            data=[
                go.Bar(
                    x=["Initial Greedy", "Optimized Heuristic"],
                    y=[indexed.loc[kpi, "Initial Greedy"], indexed.loc[kpi, "Optimized Heuristic"]],
                    marker_color=["#2563EB", "#198754"],
                    text=[
                        format_percent(indexed.loc[kpi, "Initial Greedy"]),
                        format_percent(indexed.loc[kpi, "Optimized Heuristic"]),
                    ],
                    textposition="outside",
                    hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
                )
            ]
        )
        figure.update_layout(
            title=title,
            yaxis_title="Utilization (%)",
            xaxis_title="Solution",
            template="plotly_white",
        )
        _plotly_chart(figure, width="stretch")
    served = pd.DataFrame(
        {
            "Solution": ["Initial Greedy", "Optimized Heuristic"],
            "Stores served (%)": [
                indexed.loc["Percentage of stores served", "Initial Greedy"],
                indexed.loc["Percentage of stores served", "Optimized Heuristic"],
            ],
        }
    )
    served_fig = px.bar(
        served,
        x="Solution",
        y="Stores served (%)",
        color="Solution",
        color_discrete_map={"Initial Greedy": "#2563EB", "Optimized Heuristic": "#198754"},
        title="Store collection coverage",
    )
    served_fig.update_layout(
        yaxis_title="Store coverage (%)",
        xaxis_title="Solution",
        template="plotly_white",
    )
    served_fig.update_traces(
        hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"
    )
    _plotly_chart(served_fig, width="stretch")
    route_rows = []
    for label, solution in [
        ("Initial Greedy", st.session_state.greedy_solution),
        ("Optimized Heuristic", st.session_state.optimized_solution),
    ]:
        route_rows.extend(
            {"Route ID": route["route_id"], "Solution": label, "Duration (min)": route["total_duration_minutes"]}
            for route in solution["routes"]
        )
    route_fig = px.bar(
        pd.DataFrame(route_rows),
        x="Route ID",
        y="Duration (min)",
        color="Solution",
        barmode="group",
        color_discrete_map={"Initial Greedy": "#2563EB", "Optimized Heuristic": "#198754"},
        title="Route-level duration comparison",
    )
    route_fig.update_layout(
        yaxis_title="Route duration (min)",
        xaxis_title="Route",
        template="plotly_white",
    )
    route_fig.update_traces(
        hovertemplate="%{x}<br>%{y:.2f} min<extra></extra>"
    )
    _plotly_chart(route_fig, width="stretch")
    count_rows = [
        {
            "Solution": label,
            "Count": indexed.loc[kpi, label],
            "Measure": measure,
        }
        for label in ["Initial Greedy", "Optimized Heuristic"]
        for kpi, measure in [
            ("Number of routes", "Routes"),
            ("Number of time slots used", "Time slots"),
        ]
    ]
    count_fig = px.bar(
        pd.DataFrame(count_rows),
        x="Measure",
        y="Count",
        color="Solution",
        barmode="group",
        color_discrete_map={
            "Initial Greedy": "#2563EB",
            "Optimized Heuristic": "#198754",
        },
        title="Route and time-slot counts",
    )
    count_fig.update_layout(
        yaxis_title="Count",
        xaxis_title="Measure",
        template="plotly_white",
    )
    count_fig.update_traces(
        hovertemplate="%{x}<br>%{y:,} items<extra></extra>"
    )
    _plotly_chart(count_fig, width="stretch")
    breakdown = []
    for label, solution in [
        ("Initial Greedy", st.session_state.greedy_solution),
        ("Optimized Heuristic", st.session_state.optimized_solution),
    ]:
        breakdown.extend(
            [
                {"Solution": label, "Activity": "Travel", "Minutes": sum(r["total_travel_time_minutes"] for r in solution["routes"])},
                {"Solution": label, "Activity": "Collection", "Minutes": sum(r["total_collection_time_minutes"] for r in solution["routes"])},
            ]
        )
    _plotly_chart(
        px.bar(pd.DataFrame(breakdown), x="Solution", y="Minutes", color="Activity",
               barmode="stack", title="Travel versus collection-time breakdown",
               color_discrete_map={"Travel": "#1769aa", "Collection": "#198754"}),
        width="stretch",
    )
    result: LocalSearchResult = st.session_state.optimized_solution["search_result"]
    st.subheader("Local-search convergence")
    history = result.convergence_history
    _plotly_chart(
        px.line(
            history,
            x="Iteration",
            y="Total route time (min)",
            markers=True,
            title="Objective after each accepted local-search move",
        ),
        width="stretch",
    )
    st.caption(
        f"Termination: {result.termination_reason}. "
        f"Accepted relocation={result.relocation_moves_accepted}, "
        f"swap={result.swap_moves_accepted}, 2-opt={result.two_opt_moves_accepted}."
    )
    with st.expander("KPI formula definitions"):
        st.markdown(
            """
            - **Vehicle utilization:** collected crates ÷ (routes × vehicle capacity).
            - **Store coverage:** unique positive-demand stores visited ÷ positive-demand stores.
            - **High-volume not collected:** demand ÷ vehicle capacity ≥ 90%, and store absent from that solution.
            - **Time-slot utilization:** recalculated route operating time ÷ (used slots × slot duration).
            - Percentage KPI changes are percentage points (optimized minus initial).
            """
        )
        st.caption("A higher capacity utilization is not automatically better; feasibility, service and time are considered together.")


def page_scenarios() -> None:
    _page_header(
        "Scenario & What-if Analysis",
        "Run alternative configurations separately; the baseline route and local-search results are not overwritten.",
    )
    base = _current_parameters()
    st.info("The underlying heuristic supports one vehicle. Fleet-size what-if scenarios are not modeled.")
    cols = st.columns(4)
    scenario_name = cols[0].text_input("Scenario name", value="Alternative scenario")
    capacity = cols[1].number_input("Vehicle capacity", min_value=1, value=base["vehicle_capacity"], step=1)
    slots = cols[2].number_input("Available slots", min_value=1, value=base["number_of_slots"], step=1)
    slot_duration = cols[3].number_input(
        "Slot duration (min)", min_value=1.0, value=base["slot_duration_minutes"], step=15.0
    )
    cols = st.columns(3)
    max_duration = cols[0].number_input(
        "Maximum route duration (min)", min_value=1.0,
        value=base["route_duration_limit_minutes"], step=15.0,
    )
    max_routes = cols[1].number_input(
        "Maximum routes per slot", min_value=1, value=base["max_routes_per_slot"], step=1
    )
    demand_multiplier = cols[2].number_input(
        "Demand multiplier", min_value=0.1, value=1.0, step=0.1, format="%.1f"
    )
    if st.button("Run scenario", type="primary"):
        try:
            scenario_stores = _stores().copy(deep=True)
            if demand_multiplier != 1.0:
                scenario_stores[DEMAND] = np.ceil(
                    scenario_stores[DEMAND] * demand_multiplier
                ).astype(int)
            if (scenario_stores[DEMAND] > scenario_stores[STORAGE_CAPACITY]).any():
                scenario_result = {
                    "scenario_name": scenario_name,
                    "feasible": False,
                    "routes": [],
                    "schedule": pd.DataFrame(columns=["Time slot", "Route ID"]),
                    "unserved_stores": pd.DataFrame(
                        [
                            {
                                STORE_ID: row[STORE_ID],
                                "status": "infeasible",
                                "reason": "scenario_demand_exceeds_store_capacity",
                            }
                            for _, row in scenario_stores[
                                scenario_stores[DEMAND] > scenario_stores[STORAGE_CAPACITY]
                            ].iterrows()
                        ]
                    ),
                    "unscheduled_route_ids": [],
                    "reason": "Scenario demand exceeds one or more store storage capacities.",
                    "parameters": {},
                }
            else:
                scenario_stores = calculate_store_priorities(scenario_stores)
                scenario_parameters = {
                    **base,
                    "vehicle_capacity": int(capacity),
                    "number_of_slots": int(slots),
                    "slot_duration_minutes": float(slot_duration),
                    "route_duration_limit_minutes": float(max_duration),
                    "max_routes_per_slot": int(max_routes),
                }
                scenario_result = run_scenario(
                    scenario_stores,
                    _matrix(),
                    scenario_parameters,
                    scenario_name,
                )
            st.session_state.scenarios[scenario_name] = {
                "result": scenario_result,
                "stores": scenario_stores,
                "parameters": scenario_result.get("parameters", {}),
            }
            if scenario_result["feasible"]:
                st.success(f"Scenario “{scenario_name}” completed.")
            else:
                st.warning(f"Scenario “{scenario_name}” is infeasible: {scenario_result['reason']}")
        except (ValueError, TypeError, KeyError, SchedulingInfeasibleError) as exc:
            st.error(f"Scenario could not be evaluated: {exc}")

    scenario_rows = []
    for record in st.session_state.scenarios.values():
        result = record["result"]
        params = record["parameters"]
        if params:
            scenario_rows.append(
                summarize_scenario(
                    result,
                    params["vehicle_capacity"],
                    params["slot_duration_minutes"],
                    record["stores"],
                )
            )
        else:
            scenario_rows.append(
                {
                    "Scenario": result["scenario_name"],
                    "Feasibility": "Infeasible",
                    "Stores served": 0,
                    "Crates collected": 0,
                    "Total distance (km)": 0.0,
                    "Total route duration (min)": 0.0,
                    "Number of routes": 0,
                    "Used time slots": 0,
                    "Vehicle utilization (%)": 0.0,
                    "Time-slot utilization (%)": 0.0,
                    "High-volume stores not collected": 0,
                    "Unserved stores": len(result["unserved_stores"]),
                    "Reason": result["reason"],
                }
            )
    if scenario_rows:
        st.subheader("Retained scenario results")
        scenario_table = pd.DataFrame(scenario_rows)
        display_scenarios = scenario_table.copy()
        display_scenarios["Stores served"] = display_scenarios["Stores served"].map(
            lambda value: format_count(value, "stores")
        )
        display_scenarios["Crates collected"] = display_scenarios[
            "Crates collected"
        ].map(lambda value: format_count(value, "crates"))
        display_scenarios["Total distance (km)"] = display_scenarios[
            "Total distance (km)"
        ].map(format_distance)
        display_scenarios["Total route duration (min)"] = display_scenarios[
            "Total route duration (min)"
        ].map(format_time)
        display_scenarios["Number of routes"] = display_scenarios[
            "Number of routes"
        ].map(lambda value: format_count(value, "routes"))
        display_scenarios["Used time slots"] = display_scenarios[
            "Used time slots"
        ].map(lambda value: format_count(value, "slots"))
        display_scenarios["Vehicle utilization (%)"] = display_scenarios[
            "Vehicle utilization (%)"
        ].map(format_percent)
        display_scenarios["Time-slot utilization (%)"] = display_scenarios[
            "Time-slot utilization (%)"
        ].map(format_percent)
        st.dataframe(display_scenarios, width="stretch", hide_index=True)
        selected = st.selectbox("Scenario details", list(st.session_state.scenarios))
        st.dataframe(
            st.session_state.scenarios[selected]["result"]["schedule"],
            width="stretch",
            hide_index=True,
        )


def page_exports(compact: bool = False) -> None:
    if not compact:
        _page_header(
            "Exports & Reports",
            "Download CSV plans and KPI summaries generated from the same route schedules shown in the application.",
        )
    initial = st.session_state.greedy_solution
    optimized = st.session_state.optimized_solution
    if initial is None:
        st.info("Run the greedy heuristic before exporting route plans.")
        return
    parameters = initial["parameters"]
    solution_kind = st.radio(
        "Route plan to export",
        ["Initial greedy", "Optimized local search"],
        horizontal=True,
    )
    selected = optimized if solution_kind == "Optimized local search" and optimized else initial
    route_plan = route_plan_frame(
        selected["routes"],
        selected["schedule"],
        _stores(),
        parameters["vehicle_capacity"],
        _matrix(),
        parameters["vehicle_speed_kmh"],
        parameters["fixed_collection_time_minutes"],
        parameters["variable_collection_time_minutes_per_crate"],
    )
    st.download_button(
        "Download route plan CSV",
        _csv_bytes(route_plan),
        file_name=f"{solution_kind.lower().replace(' ', '_')}_route_plan.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download store collection summary",
        _csv_bytes(store_collection_frame(_stores(), selected["routes"], selected["schedule"])),
        file_name="store_collection_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download vehicle-wise performance",
        _csv_bytes(vehicle_performance_frame(selected["routes"], parameters["vehicle_capacity"])),
        file_name="vehicle_performance.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download time-slot utilization",
        _csv_bytes(slot_utilization_frame(selected["schedule"], parameters["slot_duration_minutes"])),
        file_name="time_slot_utilization.csv",
        mime="text/csv",
    )
    if optimized:
        comparison = _comparison_table()
        if comparison is not None:
            st.download_button(
                "Download KPI comparison",
                _csv_bytes(comparison),
                file_name="kpi_comparison.csv",
                mime="text/csv",
            )
            report_text = executive_report(
                _stores(), comparison, comparison, selected["feasible"]
            )
            st.download_button(
                "Download executive report",
                report_text.encode("utf-8"),
                file_name="executive_report.txt",
                mime="text/plain",
            )
    st.download_button(
        "Download unserved stores",
        _csv_bytes(_solution_unserved_stores(selected)),
        file_name="unserved_stores.csv",
        mime="text/csv",
    )
    if st.session_state.scenarios:
        rows = []
        for record in st.session_state.scenarios.values():
            result = record["result"]
            params = record["parameters"]
            if params:
                rows.append(
                    summarize_scenario(
                        result,
                        params["vehicle_capacity"],
                        params["slot_duration_minutes"],
                        record["stores"],
                    )
                )
        if rows:
            scenario_export = pd.DataFrame(rows)
            scenario_export = scenario_export.rename(
                columns={
                    "Stores served": "Stores served (stores)",
                    "Crates collected": "Crates collected (crates)",
                    "Total distance (km)": "Total distance (km)",
                    "Total route duration (min)": "Total route duration (min)",
                    "Number of routes": "Number of routes (routes)",
                    "Used time slots": "Used time slots (slots)",
                    "Vehicle utilization (%)": "Vehicle utilization (%)",
                    "Time-slot utilization (%)": "Time-slot utilization (%)",
                    "High-volume stores not collected": "High-volume stores not collected (stores)",
                    "Unserved stores": "Unserved stores (stores)",
                }
            )
            st.download_button(
                "Download scenario comparison",
                _csv_bytes(scenario_export),
                file_name="scenario_comparison.csv",
                mime="text/csv",
            )
    if not compact:
        st.subheader("Route plan preview")
        st.dataframe(route_plan, width="stretch", hide_index=True)
        st.caption(
            "If a table column requires clock-time or vehicle assignment data not modeled by the current "
            "single-vehicle heuristic, the export identifies the vehicle as Vehicle 1 and reports elapsed "
            "time from the route departure, not fabricated clock timestamps."
        )


def page_data_management() -> None:
    _page_header(
        "Data Management",
        "Manage collection network inputs, store inventory and distance information.",
    )
    report = _current_store_report()
    failed_checks = int((report["Status"] == "Failed").sum())
    warning_checks = int((report["Status"] == "Warning").sum())
    st.markdown(
        _status_badge(
            "Data validated"
            if failed_checks == 0
            else f"{failed_checks} validation errors",
            "success" if failed_checks == 0 else "critical",
        )
        + (" " + _status_badge(
            f"{warning_checks} warnings",
            "warning",
        ) if warning_checks else ""),
        unsafe_allow_html=True,
    )
    secondary = st.segmented_control(
        "Data Management section",
        ["Store Inventory", "Upload & Validation", "Distance Matrix"],
        key="data_management_secondary",
        label_visibility="collapsed",
        selection_mode="single",
        default="Store Inventory",
    )
    if secondary == "Store Inventory":
        page_store_inventory()
    elif secondary == "Upload & Validation":
        page_data_upload_validation()
    else:
        page_distance_matrix()


def page_collection_plan_and_insights() -> None:
    _page_header(
        "Collection Plan & Insights",
        "Explore the optimized collection route, scheduling plan and operational performance in one workspace.",
    )

    initial = st.session_state.greedy_solution
    optimized = st.session_state.optimized_solution
    route_solutions: list[tuple[str, dict[str, Any], bool, bool]] = []
    if initial is not None and initial["routes"]:
        route_solutions.append(
            (
                "Initial Greedy · dashed",
                initial,
                optimized is None or not optimized["routes"],
                True,
            )
        )
    if optimized is not None and optimized["routes"]:
        route_solutions.append(
            ("Optimized Local Search · solid", optimized, True, False)
        )

    if optimized is not None:
        solution = optimized
        solution_kind = "Optimized local search"
    elif initial is not None:
        solution = initial
        solution_kind = "Initial greedy"
    else:
        solution = None
        solution_kind = None

    _section_header("Optimization result summary")
    if solution is None:
        with st.container(border=True):
            st.info("Run optimization to view the collection route, schedule and performance results.")
            if st.button("Go to Optimization", key="collection_go_optimization", type="primary"):
                st.session_state.sidebar_navigation_request = NAV_LABELS[
                    PAGE_NAMES.index("Optimization")
                ]
                st.rerun()
        st.markdown(
            '<div class="enterprise-empty">No route plan is available yet.</div>',
            unsafe_allow_html=True,
        )
        return

    parameters = solution["parameters"]
    total_distance = sum(float(route["total_distance_km"]) for route in solution["routes"])
    total_duration = sum(float(route["total_duration_minutes"]) for route in solution["routes"])
    collection_quantity = sum(int(route["total_crates_collected"]) for route in solution["routes"])
    vehicle_capacity = int(parameters["vehicle_capacity"])
    vehicle_utilization = (
        100 * collection_quantity / (len(solution["routes"]) * vehicle_capacity)
        if solution["routes"]
        else 0.0
    )
    used_slots = (
        int(solution["schedule"]["Time slot"].nunique())
        if not solution["schedule"].empty
        else 0
    )
    _kpi_grid([
        ("Solution", solution_kind, "Current available result"),
        ("Collection distance", format_distance(total_distance), "Geodesic planning distance"),
        ("Operating time", format_time(total_duration), "Travel plus collection"),
        ("Collection quantity", format_count(collection_quantity, "crates"), None),
        ("Vehicle utilization", format_percent(vehicle_utilization), None),
        ("Used time slots", format_count(used_slots, "slots"), None),
    ])

    _section_header("Geographic route map")
    st.caption("Straight-line segments use the project's geodesic distance matrix; actual road paths may differ.")
    st.caption(
        "Use the map layer control to compare Initial Greedy (dashed) and "
        "Optimized Local Search (solid) routes."
    )
    if not route_solutions:
        st.info("No routes are available in the current result.")
        map_col = None
        route_col = None
    else:
        map_col, route_col = st.columns([3, 1])
    route_ids = list(dict.fromkeys(
        route["route_id"]
        for _, route_solution, _, _ in route_solutions
        for route in route_solution["routes"]
    ))
    route_names = ["All routes", *route_ids]
    if route_solutions:
        selected_route = "All routes"
        show_markers = True
        show_lines = True
        with route_col:
            selected_route = st.selectbox("Route", route_names, key="collection_selected_route")
            selected_slot = "All slots"
            show_markers = st.toggle("Show store markers", value=True, key="collection_show_markers")
            show_lines = st.toggle("Show route lines", value=True, key="collection_show_lines")
            st.markdown("**Plan sequences**")
            for layer_name, route_solution, _, _ in route_solutions:
                st.markdown(f"_{layer_name}_")
                visible_routes = (
                    route_solution["routes"]
                    if selected_route == "All routes"
                    else [
                        route
                        for route in route_solution["routes"]
                        if route["route_id"] == selected_route
                    ]
                )
                for route in visible_routes:
                    st.markdown(
                        f"- **{route['route_id']}**: "
                        + " → ".join(route["sequence"])
                        + f" · {format_count(route['total_crates_collected'], 'crates')}"
                    )
        with map_col:
            if not {LATITUDE, LONGITUDE}.issubset(_stores().columns):
                st.warning("Coordinates are unavailable; geographic mapping cannot be displayed.")
            elif _stores()[[LATITUDE, LONGITUDE]].isna().any().any():
                st.warning("Some coordinates are missing; fix them before displaying the map.")
            else:
                map_view = _make_route_layers_map(
                    route_solutions,
                    selected_route,
                    selected_slot,
                    show_markers,
                    show_lines,
                )
                st_folium(map_view, use_container_width=True, height=520, returned_objects=[])

    _section_header("Scheduling and collection plan")
    _plotly_chart(
        build_vehicle_gantt(
            solution["routes"],
            solution["schedule"],
            _stores(),
            _matrix(),
            parameters["vehicle_speed_kmh"],
            parameters["fixed_collection_time_minutes"],
            parameters["variable_collection_time_minutes_per_crate"],
            parameters["slot_duration_minutes"],
        ),
        width="stretch",
    )
    occupancy = slot_utilization_frame(
        solution["schedule"], parameters["slot_duration_minutes"]
    )
    with st.expander("Time-slot occupancy and route details"):
        st.dataframe(occupancy, width="stretch", hide_index=True)
        st.dataframe(_route_records_table(solution), width="stretch", hide_index=True)

    _section_header("Performance insights")
    summary = _comparison_table()
    if summary is None:
        st.info("The baseline and optimized result are not both available for comparison.")
    else:
        indexed = summary.set_index("KPI")
        performance_metrics = [
            ("Total distance travelled", "Distance"),
            ("Total operational time", "Operating time"),
            ("Percentage of stores served", "Store coverage"),
        ]
        cards = []
        for kpi, label in performance_metrics:
            row = indexed.loc[kpi]
            unit = row["Unit"]
            if unit == "km":
                optimized_value = format_distance(row["Optimized Heuristic"])
                detail = f"Baseline: {format_distance(row['Initial Greedy'])}"
            elif unit == "minutes":
                optimized_value = format_time(row["Optimized Heuristic"])
                detail = f"Baseline: {format_time(row['Initial Greedy'])}"
            else:
                optimized_value = format_percent(row["Optimized Heuristic"])
                detail = f"Baseline: {format_percent(row['Initial Greedy'])}"
            cards.append((label, optimized_value, detail))
        _kpi_grid(cards)

        _plotly_chart(
            _combined_operational_comparison(indexed),
            width="stretch",
        )

        with st.expander("Detailed performance insight table"):
            display_summary = summary.copy()
            display_summary["Relative / percentage-point change"] = [
                percentage_point_change(row["Initial Greedy"], row["Optimized Heuristic"])
                if row["Unit"] == "%"
                else safe_relative_change(row["Initial Greedy"], row["Optimized Heuristic"])
                for _, row in display_summary.iterrows()
            ]
            st.dataframe(display_summary, width="stretch", hide_index=True)

    _section_header("Operational explanation")
    unserved = solution.get("unserved_stores")
    if unserved is None and st.session_state.greedy_solution is not None:
        unserved = st.session_state.greedy_solution.get("unserved_stores")
    served_count = sum(len(route["sequence"][1:-1]) for route in solution["routes"])
    feasibility = "Feasible" if solution["feasible"] else "Incomplete or infeasible"
    st.markdown(
        f"**Plan status:** {feasibility}. "
        f"The current plan visits **{format_count(served_count, 'stores')}** "
        f"and collects **{format_count(collection_quantity, 'crates')}** "
        f"across **{format_count(len(solution['routes']), 'routes')}** "
        f"and **{format_count(used_slots, 'slots')}**."
    )
    if unserved is not None and not unserved.empty:
        unserved_count = int(len(unserved))
        st.warning(f"{format_count(unserved_count, 'stores')} are explicitly unserved or infeasible.")
    else:
        st.success("No stores are explicitly listed as unserved.")
    st.caption(
        "The result is a heuristic plan, not a proven globally optimal solution. "
        "The route view uses straight-line/geodesic distances and one vehicle."
    )

    _section_header("Reports and downloads")
    with st.expander("Download planning reports", expanded=False):
        page_exports(compact=True)


def main() -> None:
    _initialize_state()
    _inject_styles()
    with st.sidebar:
        st.markdown("## ♻️ Reverse Logistics")
        st.caption("Collection planning decision support")
        navigation_request = st.session_state.pop(
            "sidebar_navigation_request",
            None,
        )
        if navigation_request in NAV_LABELS:
            st.session_state.sidebar_primary_nav = navigation_request
        selected_label = st.radio(
            "Navigation",
            NAV_LABELS,
            key="sidebar_primary_nav",
        )
        selected_page = PAGE_NAMES[NAV_LABELS.index(selected_label)]
        st.toggle(
            "Dark mode",
            key="dark_mode",
            help="Switch between light and dark appearance.",
        )
        st.divider()
        st.caption(f"Stores loaded: {len(_stores())}")
        report = _current_store_report()
        failures = int((report["Status"] == "Failed").sum())
        if failures:
            st.error(f"Validation failures: {failures}")
        else:
            st.success("Input validation passed")
        st.caption("One vehicle is modeled; all route lines are straight-line visualizations.")

    page = selected_page
    render_page = {
        PAGE_NAMES[0]: page_dashboard,
        PAGE_NAMES[1]: page_data_management,
        PAGE_NAMES[2]: page_optimization,
        PAGE_NAMES[3]: page_collection_plan_and_insights,
    }
    render_page[page]()


if __name__ == "__main__":
    main()
