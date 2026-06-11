import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from streamlit_dataset import (
    cancel_analysis,
    cost_analytics,
    courier_perf,
    dashboard_df,
    delvery_perf,
    oper_kpi,
    unqiue_dataset,
    warehouse_insights,
)

st.set_page_config(
    page_title="Smart Logistics Management & Analytics Platform",
    initial_sidebar_state="collapsed",
    layout="wide",
)

dashboard = st.container(key="dash")
kpi = st.container(key="kpi")
analytics_vw = st.container(key="analytics")


def display_data(df: pd.DataFrame):
    with dashboard:
        data_cont = st.container(key="dataset")
        data_cont.dataframe(df, key="df1")


def dashboard_page():
    (
        st.session_state["ship_status"],
        st.session_state["ship_origin"],
        st.session_state["ship_dest"],
        st.session_state["ship_date"],
        st.session_state["courier_nm"],
    ) = unqiue_dataset()
    dashboard.header("Smart Logistics Management & Analytics Platform - Dashboard")
    col1, col2, col3, col4, col5, col6 = dashboard.columns(6)
    ship_id = col1.text_input("Shipment ID", key="ship_id")
    stat = col2.selectbox(
        "Shipment Status",
        options=st.session_state["ship_status"]["status"].values(),
        key="stat",
    )
    stat = "" if stat == "None" else stat

    org = col3.selectbox(
        "Origin",
        options=st.session_state["ship_origin"]["origin"].values(),
        key="origin",
    )
    org = "" if org == "None" else org

    dest = col4.selectbox(
        "Destination",
        options=st.session_state["ship_dest"]["destination"].values(),
        key="dest",
    )
    dest = "" if dest == "None" else dest

    date_rng = col5.date_input(
        "Order Date Range",
        min_value=st.session_state["ship_date"]["MIN(order_date)"][0],
        max_value=st.session_state["ship_date"]["MAX(order_date)"][0],
        value=(
            st.session_state["ship_date"]["MAX(order_date)"][0],
            st.session_state["ship_date"]["MAX(order_date)"][0],
        ),
        key="date",
    )
    dt_rng = f""" '{date_rng[0]}' AND '{date_rng[1]}'"""

    nm = col6.selectbox(
        "Courier",
        options=st.session_state["courier_nm"]["name"].values(),
        key="courier",
    )
    nm = "" if nm == "None" else nm

    if dashboard.button("Search", key="search"):
        df = dashboard_df(
            ship_id=ship_id,
            origin=org,
            dest=dest,
            courier=nm,
            status=stat,
            date_rng=dt_rng,
        )
        display_data(df)
        # dashboard.code(df, language="sql")
        #


def kpi_page():
    st.session_state.current_page = "KPI"
    ship_count_dict, avg_deliv, cost = oper_kpi()
    kpi_val = {
        "Total Shipments": f"{ship_count_dict['TOTAL_SHIPMENTS'][0]}",
        "Delivery Percentage": f"{ship_count_dict['Delivery_Percent'][0]}%",
        "Cancelled Percentage": f"{ship_count_dict['Cancelled_Percent'][0]}%",
        "Average Delivery Time": f"{avg_deliv['AVG_DEL'][0]}",
        "Total Cost": f"{cost['Total_Cost'][0]}",
    }
    kpi.header("Smart Logistics Management & Analytics Platform - KPIs")
    kpi.dataframe(kpi_val, key="kpi")


def analytics_page():
    df1, df2 = delvery_perf()
    courier_ship_df, deliv_per, rating_df = courier_perf()
    ship_cost_df, cost_per_route_df, fuel_labor_per_df, high_cost_ship_df = (
        cost_analytics()
    )
    org_cancel_rate_df, cour_cancel_rate_df, hours_to_cancel_df = cancel_analysis()
    wh_cap_df, city_traffic = warehouse_insights()

    with analytics_vw:
        st.header("Smart Logistics Management & Analytics Platform - Analytics View")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("AVERAGE DELIVERY TIME PER ROUTE")
            st.bar_chart(
                data=df1,
                x="ROUTE",
                y="AVG_TIME",
                y_label="Average Time",
                x_label="Routes",
            )

        with col2:
            st.subheader("MOST DELAYED ROUTES")
            st.bar_chart(
                data=df2,
                x="ROUTE",
                y="AVG_TIME",
                y_label="Average Time",
                x_label="Routes",
            )

        with col3:
            st.subheader("DELIVERY TIME TAKEN vs DISTANCE")
            st.bar_chart(
                data=df1,
                x="DISTANCE",
                y="AVG_TIME",
                y_label="Average Time",
                x_label="Distance",
            )

        col4, col5, col6 = st.columns(3)

        with col4:
            st.subheader("SHIPMENTS HANDLED PER COURIER")
            st.bar_chart(
                data=courier_ship_df,
                x="COURIER_ID",
                y="CNT",
                y_label="No. of Shipments",
                x_label="Courier ID",
            )

        with col5:
            st.subheader("ON-TIME DELIVERY %")

            st.bar_chart(
                data=deliv_per,
                x="COURIER_ID",
                y="ON_TIME",
                y_label="On TIme Delivery %",
                x_label="Courier ID",
            )

        with col6:
            st.subheader("AVERAGE RATING COMPARISON")
            st.bar_chart(
                data=rating_df,
                x="COURIER_ID",
                y="RATING",
                y_label="Ratings",
                x_label="Courier ID",
            )

        col7, col8, col9 = st.columns(3)
        with col7:
            st.subheader("TOTAL COST PER SHIPMENT")
            st.bar_chart(
                data=ship_cost_df.head(1000),
                x="SHIPMENT_ID",
                y="TOTAL_COST",
                y_label="Total Cost",
                x_label="Shipment ID",
            )

        with col8:
            st.subheader("COST PER ROUTE")
            st.bar_chart(
                data=cost_per_route_df,
                x="ROUTE_ID",
                y="TOTAL_COST",
                y_label="Total Cost",
                x_label="Route ID",
            )

        with col9:
            st.subheader("FUEL vs LABOR % CONTRIBUTION")

            fig, ax = plt.subplots()
            ax.pie(
                data=fuel_labor_per_df,
                x=fuel_labor_per_df["PERCENTAGE"],
                labels=["Fuel %", "Labor %"],
                startangle=90,
            )
            ax.axis("equal")

            st.pyplot(fig)

        col10, col11, col12 = st.columns(3)

        with col10:
            st.subheader("HIGH-COST SHIPMENT")
            st.bar_chart(
                data=high_cost_ship_df,
                x="SHIPMENT_ID",
                y="TOTAL_COST",
                y_label="Total Cost",
                x_label="Shipment ID",
            )

        with col11:
            st.subheader("CANCELLATION RATE BY ORIGIN")

            st.bar_chart(
                data=org_cancel_rate_df,
                x="ORIGIN",
                y="PERCENT",
                y_label="Cancellation Percentage",
                x_label="Origin",
            )

            # fig, ax = plt.subplots()
            # ax.pie(
            #     data=org_cancel_rate_df,
            #     x=org_cancel_rate_df["PERCENT"],
            #     labels=org_cancel_rate_df["ORIGIN"].to_list(),
            #     startangle=90,
            # )
            # ax.axis("equal")

            # st.pyplot(fig)

        with col12:
            st.subheader("CANCELLATION RATE BY COURIER")

            st.bar_chart(
                data=cour_cancel_rate_df,
                x="NAME",
                y="PERCENT",
                y_label="Cancellation Percentage",
                x_label="Courier Name",
            )

            # fig, ax = plt.subplots()
            # ax.pie(
            #     data=cour_cancel_rate_df,
            #     x=cour_cancel_rate_df["PERCENT"],
            #     labels=cour_cancel_rate_df["NAME"].to_list(),
            #     startangle=90,
            # )
            # ax.axis("equal")

            # st.pyplot(fig)

        col13, col14, col15 = st.columns(3)

        with col13:
            st.subheader("TIME-TO-CANCELLATION ANALYSIS")
            st.bar_chart(
                data=hours_to_cancel_df.head(100),
                x="SHIPMENT_ID",
                y="HOURS_TO_CANCELLATION",
                y_label="Hours to Cancel the Order",
                x_label="Shipment ID",
            )

        with col14:
            st.subheader("WAREHOUSE CAPACITY COMPARISON")
            st.bar_chart(
                data=wh_cap_df,
                x="WAREHOUSE_ID",
                y="CAPACITY",
                y_label="Capacity",
                x_label="Warehouse ID",
            )

        with col15:
            st.subheader("HIGH-TRAFFIC WAREHOUSE CITY")
            st.bar_chart(
                data=city_traffic,
                x="CITY",
                y="TOTAL_SHIPMENTS",
                y_label="Total Shipments",
                x_label="Warehouse City",
            )


page_setup = {"Dashboard": dashboard_page, "KPI": kpi_page, "Analytics": analytics_page}

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"


def switch_page(page: str):
    st.session_state.current_page = page


curr_page = page_setup.get(st.session_state.current_page)
curr_page()

with st.sidebar:
    st.header("Navigation")
    st.button("Shipment Search", on_click=switch_page, args=("Dashboard",))
    st.button("Operational KPIs", on_click=switch_page, args=("KPI",))
    st.button("Analytical Views", on_click=switch_page, args=("Analytics",))
