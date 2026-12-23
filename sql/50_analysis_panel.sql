-- Lagged fire counts: fire_lags(date, variant, lag, value) = fires on (date - lag).
-- Built with a date-arithmetic join, so gaps never shift lags; lags reaching before the
-- start of a season (no fire data downloaded) are NULL, not zero.
CREATE OR REPLACE TABLE fire_lags AS
SELECT c.date, v.variant, k.lag, l.value
FROM calendar c
CROSS JOIN range(0, {max_lag} + 2) AS k(lag)   -- one extra lag for day-to-day differences
CROSS JOIN (SELECT DISTINCT variant FROM daily_fires_long) v
LEFT JOIN daily_fires_long l
       ON l.date = c.date - CAST(k.lag AS INTEGER) AND l.variant = v.variant;

-- Analysis panel: one row per city-day that meets the station minimum, with weather and
-- default-variant fire lags 0..{max_lag} pivoted wide.
CREATE OR REPLACE TABLE analysis_panel AS
WITH lags AS (
    PIVOT (SELECT date, lag, value FROM fire_lags WHERE variant = 'n_fires')
    ON 'fires_l' || lag USING FIRST(value) GROUP BY date
)
SELECT
    p.city, p.date, c.year,
    p.pm25_mean AS pm25, p.n_stations,
    w.temp_c, w.rh_pct, w.blh_m, w.ws10_ms, w.ws100_ms, w.wd10_deg, w.wd100_deg,
    w.wind_nw, w.wind_nw_wide, w.wind_nw_100m,
    dayofweek(p.date) AS dow,                     -- 0 = Sunday
    lags.*  EXCLUDE (date)
FROM daily_pm25 p
JOIN calendar c USING (date)
JOIN daily_weather w ON w.city = p.city AND w.date = p.date
JOIN lags ON lags.date = p.date
WHERE p.meets_min
ORDER BY p.city, p.date;
