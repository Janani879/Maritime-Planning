"""Read-only Streamlit viewer for a completed Phase 1 profile."""
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "phase1"
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
LAYERS = {
    "AIS fishing effort (hours)": "fishing_hours",
    "Unmatched SAR detections": "unmatched_sar_count",
    "Vessel encounters": "encounter_count",
    "Causal monthly SPI": "spi",
    "Descriptive monthly SPI": "legacy_descriptive_spi",
    "Observational uncertainty": "uncertainty",
    "Predictive variance": "predictive_variance",
    "Temporal persistence": "persistence",
    "Expected information gain (nats)": "expected_information_gain_nats",
}


@st.cache_data
def table(path, modification):
    return pd.read_csv(path)


def read(folder, name):
    filename = folder / f"{name}.csv"
    return table(filename, filename.stat().st_mtime_ns)


def main():
    st.set_page_config(page_title="Arabian Sea · Phase 1", layout="wide")
    st.title("Arabian Sea surveillance research")
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUTPUT
    profiles = [p for p in ("research", "smoke", "extended") if (root / p / "run_summary.json").is_file()]
    if not profiles:
        st.info("Generate a Phase 1 output profile with the runner to open the viewer.")
        return
    profile = st.sidebar.selectbox("Execution profile", profiles)
    folder = root / profile
    if profile == "smoke":
        st.sidebar.info("Smoke profile · one seed and a short training budget")
    tab, evaluation, gallery = st.tabs(["Monthly map", "Model comparison", "Research figures"])
    with tab:
        month = st.sidebar.selectbox("Month · 2022", range(1, 13), index=11, format_func=lambda m: MONTHS[m-1])
        layer = st.sidebar.selectbox("Map layer", LAYERS, index=3)
        show = st.sidebar.multiselect("Task categories", ["priority", "information", "mixed"],
                                      default=["priority", "information", "mixed"])
        data = read(folder, "monthly_spi").query("month == @month")
        for name in ("monthly_uncertainty", "temporal_persistence", "predictive_information"):
            addition = read(folder, name).query("month == @month")
            common = list(set(data.columns) & set(addition.columns) - {"cell_id", "month"})
            data = data.merge(addition.drop(columns=common), on=["cell_id", "month"], validate="one_to_one")
        tasks = read(folder, "patrol_tasks").query("month == @month")
        mapping = read(folder, "task_cell_mapping").query("month == @month")
        choices = ["All tasks", *tasks.loc[tasks.task_type.isin(show), "task_id"]]
        selected_task = st.sidebar.selectbox("Highlight cluster", choices)
        data = data.assign(west=data.longitude-.25, east=data.longitude+.25,
                           south=data.latitude-.25, north=data.latitude+.25)
        chosen = LAYERS[layer]
        if chosen in {"spi", "legacy_descriptive_spi", "uncertainty", "persistence"}:
            color_scale = alt.Scale(domain=[0, 1], scheme="viridis")
        else:
            color_scale = alt.Scale(scheme="viridis", zero=True)
        x = alt.Scale(domain=[65, 76], nice=False)
        y = alt.Scale(domain=[8, 22], nice=False)
        point = alt.selection_point(name="cell_selection", fields=["cell_id"], on="click", empty=False)
        cells = alt.Chart(data).mark_rect(stroke="#d7e1e9", strokeWidth=.15).encode(
            x=alt.X("west:Q", scale=x, title="Longitude (°E)"), x2="east:Q",
            y=alt.Y("south:Q", scale=y, title="Latitude (°N)"), y2="north:Q",
            color=alt.condition(f"isValid(datum.{chosen})",
                                alt.Color(f"{chosen}:Q", title=layer, scale=color_scale), alt.value("#d2d8de")),
            tooltip=["cell_id", alt.Tooltip(f"{chosen}:Q", title=layer, format=".4g"),
                     alt.Tooltip("spi:Q", format=".3f"), "class_fixed:N"],
        ).add_params(point)
        locations = tasks.loc[tasks.task_type.isin(show)]
        if selected_task != "All tasks":
            footprint = mapping.loc[mapping.task_id.eq(selected_task) & mapping.inside_footprint]
            cluster = mapping.loc[mapping.task_id.eq(selected_task) & mapping.cluster_member]
            highlight = data.loc[data.cell_id.isin(cluster.cell_id) | data.cell_id.isin(footprint.cell_id)]
            outline = alt.Chart(highlight).mark_rect(fillOpacity=0, stroke="#112b46", strokeWidth=1.4).encode(
                x=alt.X("west:Q", scale=x), x2="east:Q", y=alt.Y("south:Q", scale=y), y2="north:Q"
            )
            cells = cells + outline
        dots = alt.Chart(locations).mark_point(filled=True, size=80, stroke="white", strokeWidth=1.0).encode(
            x=alt.X("longitude:Q", scale=x), y=alt.Y("latitude:Q", scale=y),
            shape=alt.Shape("task_type:N", title="Task category"),
            color=alt.Color("task_type:N", title="Task category",
                            scale=alt.Scale(domain=["priority", "information", "mixed"],
                                            range=["#eb6b00", "#2862b0", "#b83c91"])),
            tooltip=["task_id", "task_type", "cell_count", alt.Tooltip("expected_information_gain:Q", format=".3f")],
        )
        map_column, detail_column = st.columns([1.6, 1])
        with map_column:
            chart = (cells + dots).resolve_scale(color="independent").properties(height=580)
            event = st.altair_chart(chart, on_select="rerun", selection_mode=["cell_selection"], key="map")
            st.caption("Gray cells have no estimate for the selected layer. Task footprints are simulated service areas.")
        with detail_column:
            selection = event.selection.get("cell_selection", [])
            st.subheader("Cell inspection")
            if selection:
                cell_id = selection[0]["cell_id"]
            else:
                cell_id = st.selectbox("Marine cell", data.cell_id, index=int(data.spi.to_numpy().argmax()))
            record = data.loc[data.cell_id.eq(cell_id)].iloc[0]
            fields = ["latitude", "longitude", *LAYERS.values(), "class_fixed", "priority_trend",
                      "fishing_record_available", "sar_record_available", "encounters_record_available"]
            st.dataframe(pd.DataFrame({"Field": fields, "Value": [str(record[f]) for f in fields]}),
                         hide_index=True, width="stretch")
            memberships = mapping.loc[mapping.cell_id.eq(cell_id),
                                      ["task_id", "cluster_member", "inside_footprint", "reward_eligible"]]
            if not memberships.empty:
                st.dataframe(memberships, hide_index=True, width="stretch")
            if selected_task != "All tasks":
                st.subheader("Selected task")
                st.dataframe(tasks.loc[tasks.task_id.eq(selected_task),
                                       ["task_id", "task_type", "cell_count", "information_gain_nats"]],
                             hide_index=True, width="stretch")
    with evaluation:
        st.subheader("Held-out spatial reconstruction")
        results = read(folder, "comparison").query("split == 'test'")
        source = st.selectbox("Reconstruction target", results.target.unique())
        subset = results.loc[results.target.eq(source)]
        summary = subset.groupby("method")[["mae", "rmse", "r2", "train_seconds", "inference_seconds"]].agg(["mean", "std"])
        summary.columns = [" ".join(c) for c in summary.columns]
        st.dataframe(summary, width="stretch")
        st.bar_chart(subset.groupby("method")[["mae", "rmse"]].mean())
    with gallery:
        figures = sorted((folder / "figures").glob("*.png"))
        if figures:
            figure = st.selectbox("Figure", figures, format_func=lambda p: p.stem.replace("_", " ").title())
            st.image(str(figure))
            st.download_button("Download PDF", figure.with_suffix(".pdf").read_bytes(),
                               file_name=figure.with_suffix(".pdf").name, mime="application/pdf")
        else:
            st.info("Generate figures for this output profile with the figures stage.")


if __name__ == "__main__":
    main()

