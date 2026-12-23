-- City-day PM2.5: mean of valid station-days of in-scope, non-supplementary stations.
-- meets_min marks days with at least the configured minimum number of stations.
CREATE OR REPLACE TABLE daily_pm25 AS
WITH mins AS (
    SELECT * FROM (VALUES {min_station_values}) AS t(city, min_stations)
)
SELECT
    m.city,
    s.date,
    AVG(s.pm25_mean)                           AS pm25_mean,
    MEDIAN(s.pm25_mean)                        AS pm25_median,
    COUNT(*)                                   AS n_stations,
    COALESCE(mi.min_stations, {default_min})   AS min_stations,
    COUNT(*) >= COALESCE(mi.min_stations, {default_min}) AS meets_min
FROM station_daily_pm25 s
JOIN station_meta m USING (station_key)
LEFT JOIN mins mi ON mi.city = m.city
WHERE s.valid AND m.in_scope AND NOT m.supplementary
GROUP BY m.city, s.date, mi.min_stations;

-- Single-station US Embassy series (robustness; covers 2023-2024 where CPCB data is absent).
CREATE OR REPLACE TABLE daily_pm25_supplementary AS
SELECT s.station_key, m.site, s.date, s.pm25_mean
FROM station_daily_pm25 s JOIN station_meta m USING (station_key)
WHERE s.valid AND m.supplementary;
