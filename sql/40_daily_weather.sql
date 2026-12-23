-- Daily weather per city. Wind direction is averaged as a vector (u/v components),
-- never as a plain mean of angles (mean of 350° and 10° must be 0°, not 180°).
CREATE OR REPLACE TABLE daily_weather AS
WITH h AS (
    SELECT
        city,
        CAST(time AS DATE) AS date,
        temperature_2m, relative_humidity_2m, boundary_layer_height,
        wind_speed_10m, wind_speed_100m,
        -wind_speed_10m  * SIN(RADIANS(wind_direction_10m))  AS u10,
        -wind_speed_10m  * COS(RADIANS(wind_direction_10m))  AS v10,
        -wind_speed_100m * SIN(RADIANS(wind_direction_100m)) AS u100,
        -wind_speed_100m * COS(RADIANS(wind_direction_100m)) AS v100
    FROM weather_hourly
), d AS (
    SELECT
        city, date,
        AVG(temperature_2m)        AS temp_c,
        AVG(relative_humidity_2m)  AS rh_pct,
        AVG(boundary_layer_height) AS blh_m,
        AVG(wind_speed_10m)        AS ws10_ms,
        AVG(wind_speed_100m)       AS ws100_ms,
        (DEGREES(ATAN2(-AVG(u10),  -AVG(v10)))  + 360) % 360 AS wd10_deg,
        (DEGREES(ATAN2(-AVG(u100), -AVG(v100))) + 360) % 360 AS wd100_deg,
        COUNT(*) AS n_hours
    FROM h GROUP BY city, date
)
SELECT
    d.*,
    -- sector tests: lo > hi means the sector wraps through north (e.g. 292.5 -> 22.5)
    (wd10_deg  >= {nw_lo} OR wd10_deg  < {nw_hi})   AS wind_nw,
    (wd10_deg  >= {wide_lo} OR wd10_deg < {wide_hi}) AS wind_nw_wide,
    (wd100_deg >= {nw_lo} OR wd100_deg < {nw_hi})   AS wind_nw_100m
FROM d
JOIN calendar USING (date);
