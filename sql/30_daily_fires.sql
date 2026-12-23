-- Daily fire counts on the full calendar (days without detections = 0; that is a real
-- observation of "no fire detected", not imputation). Several filter variants are kept.
CREATE OR REPLACE TABLE daily_fires AS
SELECT
    c.date,
    COUNT(f.lat) FILTER (WHERE f.confidence IN ({default_conf}))                    AS n_fires,
    COUNT(f.lat) FILTER (WHERE f.confidence = 'h')                                  AS n_fires_high,
    COUNT(f.lat)                                                                    AS n_fires_all,
    COUNT(f.lat) FILTER (WHERE f.confidence IN ({default_conf}) AND f.in_core_box)  AS n_fires_core,
    COALESCE(SUM(f.frp) FILTER (WHERE f.confidence IN ({default_conf})), 0)         AS frp_sum,
    COUNT(f.lat) FILTER (WHERE f.confidence IN ({default_conf}) AND f.daynight='D') AS n_fires_day,
    COUNT(f.lat) FILTER (WHERE f.confidence IN ({default_conf}) AND f.daynight='N') AS n_fires_night
FROM calendar c
LEFT JOIN fire_points f USING (date)
GROUP BY c.date;

-- Long form for robustness (variant, value).
CREATE OR REPLACE TABLE daily_fires_long AS
UNPIVOT daily_fires
ON n_fires, n_fires_high, n_fires_all, n_fires_core, frp_sum
INTO NAME variant VALUE value;
