-- Station-day mean PM2.5. A station-day is valid only with >= {min_hours} clean hours.
CREATE OR REPLACE TABLE station_daily_pm25 AS
SELECT
    h.station_key,
    h.date,
    AVG(h.pm25)                AS pm25_mean,
    COUNT(*)                   AS n_hours,
    COUNT(*) >= {min_hours}    AS valid
FROM pm25_hourly h
JOIN calendar c USING (date)
GROUP BY h.station_key, h.date;
