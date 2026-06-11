import pandas as pd

from load_engine_app import load_engine

CONFIG_PATH = "config.json"

engine = load_engine(CONFIG_PATH)


def unqiue_dataset():
    query: str = """SELECT 'None' as status FROM DUAL
    UNION SELECT DISTINCT status FROM shipments"""
    ship_status = pd.read_sql(con=engine, sql=query).to_dict()

    query: str = """SELECT 'None' as origin FROM DUAL
    UNION SELECT DISTINCT origin FROM shipments"""
    ship_origin = pd.read_sql(con=engine, sql=query).to_dict()

    query: str = """SELECT 'None' as destination FROM DUAL
    UNION SELECT DISTINCT destination FROM shipments"""
    ship_dest = pd.read_sql(con=engine, sql=query).to_dict()

    query: str = """SELECT MIN(order_date), MAX(order_date) FROM shipments"""
    ship_date = pd.read_sql(con=engine, sql=query).to_dict()

    query: str = """SELECT 'None' as name FROM DUAL
    UNION SELECT DISTINCT name FROM courier_staff"""
    courier_nm = pd.read_sql(con=engine, sql=query).to_dict()

    return ship_status, ship_origin, ship_dest, ship_date, courier_nm


def dashboard_df(
    ship_id: str = "",
    origin: str = "",
    dest: str = "",
    date_rng: str = "",
    courier: str = "",
    status: str = "",
):
    query: str = """
    SELECT s.shipment_id, s.order_date, s.origin, s.destination, s.weight, s.courier_id, s.status as Shipment_Status, s.delivery_date,
    st.tracking_id, st.status as Tracking_Status, st.timestamp as Tracking_Date_Time,
    cs.name as Courier_Name, cs.rating, cs.vehicle_type,
    c.fuel_cost, c.labor_cost, c.misc_cost
    FROM shipments s
    INNER JOIN shipment_tracking st
    on s.shipment_id = st.shipment_id
    INNER JOIN courier_staff as cs
    on s.courier_id = cs.courier_id
    INNER JOIN costs c
    on c.shipment_id = s.shipment_id
    WHERE 1=1"""

    if ship_id != "":
        query += f" AND s.shipment_id LIKE '%%{ship_id}%%'"
    if origin != "":
        query += f" AND s.origin = '{origin}'"
    if dest != "":
        query += f" AND s.destination = '{dest}'"
    if courier != "":
        query += f" AND cs.name = '{courier}'"
    if status != "":
        query += f" AND s.status = '{status}'"
    if date_rng != "":
        query += f" AND s.order_date BETWEEN {date_rng}"

    df = query

    df = pd.read_sql(con=engine, sql=query)

    return df


def oper_kpi():
    query = """SELECT COUNT(1) AS TOTAL_SHIPMENTS, SUM(CASE WHEN status = 'Delivered' Then 1 else 0 end) TOTAL_DELIVERY,
        (SUM(CASE WHEN status = 'Delivered' Then 1 else 0 end)/COUNT(1)) * 100  AS Delivery_Percent
        , SUM(CASE WHEN status = 'Cancelled' Then 1 else 0 end) TOTAL_CANCELLED,
        (SUM(CASE WHEN status = 'Cancelled' Then 1 else 0 end)/COUNT(1)) * 100  AS Cancelled_Percent
        FROM shipments"""

    ship_count_dict: dict = pd.read_sql(con=engine, sql=query).to_dict()

    query = """SELECT SEC_TO_TIME(AVG(TIMESTAMP)) AS AVG_DEL FROM shipment_tracking"""
    avg_deliv: dict = pd.read_sql(con=engine, sql=query).to_dict()

    query = """SELECT SUM(fuel_cost)+SUM(labor_cost)+SUM(misc_cost) AS Total_Cost
        FROM costs"""
    cost: dict = pd.read_sql(con=engine, sql=query).to_dict()

    return ship_count_dict, avg_deliv, cost


def delvery_perf():
    query = """ SELECT
       ROUTE_ID AS ROUTE,
       DISTANCE_KM AS DISTANCE,
       AVG_TIME_HOURS AS AVG_TIME
       FROM ROUTES"""

    df = pd.read_sql(con=engine, sql=query)
    df2 = df.sort_values(by="AVG_TIME", ascending=False).head(20)
    return df, df2


def courier_perf():
    query = """
    SELECT A.COURIER_ID, COUNT(1) AS CNT FROM SHIPMENTS A
        INNER JOIN COURIER_STAFF B
        ON A.COURIER_ID = B.COURIER_ID
        GROUP BY 1 ORDER BY 1
    """
    courier_ship_df = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT
        s.courier_id COURIER_ID,
        SUM(CASE
            WHEN TIMESTAMPDIFF(HOUR, s.order_date, s.delivery_date)
                 <= r.avg_time_hours
            THEN 1
            ELSE 0
        END) *100 / COUNT(1) AS ON_TIME
    FROM shipments s
    JOIN routes r
        ON s.origin = r.origin
       AND s.destination = r.destination
    WHERE s.status = 'Delivered'
    GROUP BY 1
    """

    deliv_per = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT COURIER_ID, RATING FROM COURIER_STAFF
    """
    rating_df = pd.read_sql(con=engine, sql=query)

    return courier_ship_df, deliv_per, rating_df


def cost_analytics():
    query = """
    SELECT SHIPMENT_ID, FUEL_COST+LABOR_COST+MISC_COST AS TOTAL_COST FROM COSTS
    """

    ship_cost_df = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT R.ROUTE_ID AS ROUTE_ID, SUM(C.FUEL_COST+C.LABOR_COST+C.MISC_COST) AS TOTAL_COST
       FROM ROUTES R
       INNER JOIN SHIPMENTS S
       ON R.ORIGIN = S.ORIGIN
       AND R.DESTINATION = S.DESTINATION
       INNER JOIN COSTS C
       ON S.SHIPMENT_ID = C.SHIPMENT_ID
       GROUP BY 1
       """

    cost_per_route_df = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT (SUM(FUEL_COST)/SUM(FUEL_COST+LABOR_COST))*  100 AS PERCENTAGE
    FROM COSTS
    UNION ALL
    SELECT (SUM(LABOR_COST)/SUM(FUEL_COST+LABOR_COST)) * 100 AS PERCENTAGE
    FROM COSTS
    """

    fuel_labor_per_df = pd.read_sql(con=engine, sql=query)

    high_cost_ship_df = ship_cost_df.sort_values(by="TOTAL_COST", ascending=False).head(
        20
    )

    return ship_cost_df, cost_per_route_df, fuel_labor_per_df, high_cost_ship_df


def cancel_analysis():
    query = """
    WITH TBL_CTE AS
    (
    SELECT ORIGIN, COUNT(1) AS CNT
    FROM SHIPMENTS
    GROUP BY 1
    )
    SELECT S.ORIGIN AS ORIGIN, (COUNT(1)/CNT) * 100 AS PERCENT FROM SHIPMENTS S
    INNER JOIN TBL_CTE C
    ON S.ORIGIN = C.ORIGIN
    WHERE S.STATUS='Cancelled'
    GROUP BY S.ORIGIN
    """

    org_cancel_rate_df = pd.read_sql(con=engine, sql=query)

    query = """
    WITH TBL_CTE AS
    (
    SELECT S.COURIER_ID,C.NAME, COUNT(1) AS CNT
    FROM SHIPMENTS S
    INNER JOIN COURIER_STAFF C
    ON S.COURIER_ID = C.COURIER_ID
    GROUP BY 1,2
    )
    SELECT T.NAME AS NAME, (COUNT(1)/CNT) * 100 AS PERCENT FROM SHIPMENTS S
    INNER JOIN TBL_CTE T
    ON S.COURIER_ID = T.COURIER_ID
    WHERE S.STATUS='Cancelled'
    GROUP BY T.NAME, T.CNT"""

    cour_cancel_rate_df = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT
        s.shipment_id AS SHIPMENT_ID,
        TIMESTAMPDIFF(HOUR, s.order_date, c.cancel_ts) AS HOURS_TO_CANCELLATION
    FROM shipments s
    JOIN (
        SELECT
            shipment_id,
            MIN(timestamp) AS cancel_ts
        FROM shipment_tracking
        WHERE status = 'Cancelled'
        GROUP BY shipment_id
    ) c
        ON s.shipment_id = c.shipment_id
    ORDER BY 2 DESC
    """
    hours_to_cancel_df = pd.read_sql(con=engine, sql=query)

    return org_cancel_rate_df, cour_cancel_rate_df, hours_to_cancel_df


def warehouse_insights():
    query = """
    SELECT WAREHOUSE_ID, CAPACITY FROM WAREHOUSES
    """

    wh_cap_df = pd.read_sql(con=engine, sql=query)

    query = """
    SELECT
        w.city AS CITY,
        COUNT(s.shipment_id) AS TOTAL_SHIPMENTS
    FROM warehouses w
    JOIN shipments s
        ON s.origin = w.city
        OR s.destination = w.city
    GROUP BY
        w.city
    ORDER BY
        total_shipments DESC
    """

    city_traffic = pd.read_sql(con=engine, sql=query)

    return wh_cap_df, city_traffic
