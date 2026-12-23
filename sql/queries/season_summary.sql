-- Per series-year: Sep baseline, Oct-Nov mean, peak 7-day mean, fires total, data coverage.
WITH roll AS (
    SELECT series, date, year(date) AS year, pm25,
           AVG(pm25) OVER (PARTITION BY series ORDER BY date
                           RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 3 DAY FOLLOWING) AS pm25_7d,
           COUNT(pm25) OVER (PARTITION BY series ORDER BY date
                           RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 3 DAY FOLLOWING) AS n_7d
    FROM pm_series
), fires AS (
    SELECT year(date) AS year,
           SUM(n_fires) FILTER (WHERE strftime(date, '%m-%d') BETWEEN '{core_lo}' AND '{core_hi}') AS fires_core,
           SUM(n_fires) AS fires_season,
           arg_max(date, n_fires) AS peak_fire_day
    FROM daily_fires GROUP BY 1
)
SELECT
    r.series, r.year,
    AVG(pm25) FILTER (WHERE strftime(date, '%m-%d') BETWEEN '{base_lo}' AND '{base_hi}') AS pm25_baseline,
    AVG(pm25) FILTER (WHERE strftime(date, '%m-%d') BETWEEN '{core_lo}' AND '{core_hi}') AS pm25_core,
    COUNT(pm25) FILTER (WHERE strftime(date, '%m-%d') BETWEEN '{core_lo}' AND '{core_hi}') AS days_core,
    MAX(pm25_7d) FILTER (WHERE n_7d >= 5)  AS peak_7d_mean,
    arg_max(date, pm25_7d) FILTER (WHERE n_7d >= 5) AS peak_7d_center,
    f.fires_core, f.fires_season, f.peak_fire_day
FROM roll r JOIN fires f USING (year)
GROUP BY r.series, r.year, f.fires_core, f.fires_season, f.peak_fire_day
ORDER BY r.series, r.year;
