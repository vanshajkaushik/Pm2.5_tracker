-- All PM2.5 series used in the analysis, in one long table.
--   series = a city name       : city mean (meets station minimum)       weather from that city
--   series = 'NCR mean'        : mean of available city means, >= {ncr_min_cities} cities  weather: {main_city}
--   series = 'Delhi (US Embassy)' : single supplementary station (covers 2023-24)   weather: {main_city}
CREATE OR REPLACE TABLE pm_series AS
SELECT city AS series, city AS weather_city, date, pm25_mean AS pm25
FROM daily_pm25 WHERE meets_min
UNION ALL
SELECT 'NCR mean', '{main_city}', date, AVG(pm25_mean)
FROM daily_pm25 WHERE meets_min
GROUP BY date HAVING COUNT(*) >= {ncr_min_cities}
UNION ALL
SELECT 'Delhi (US Embassy)', '{main_city}', date, pm25_mean
FROM daily_pm25_supplementary;
