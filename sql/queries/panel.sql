-- Model/lag panel for one PM2.5 series and one fire-filter variant.
-- Parameters: {series}, {variant}. Fire lag columns: f0 .. f<max_lag> (NULL if before season start).
WITH lags AS (
    PIVOT (SELECT date, lag, value FROM fire_lags WHERE variant = '{variant}')
    ON 'f' || lag USING FIRST(value) GROUP BY date
)
SELECT
    s.series, s.date, c.year,
    s.pm25,
    w.temp_c, w.rh_pct, w.blh_m, w.ws10_ms, w.ws100_ms, w.wd10_deg, w.wd100_deg,
    w.wind_nw, w.wind_nw_wide, w.wind_nw_100m,
    dayofweek(s.date) AS dow,
    lags.* EXCLUDE (date)
FROM pm_series s
JOIN calendar c USING (date)
JOIN daily_weather w ON w.city = s.weather_city AND w.date = s.date
JOIN lags ON lags.date = s.date
WHERE s.series = '{series}'
ORDER BY s.date;
