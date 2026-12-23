-- Schema for the analysis database (DuckDB). Created fresh on every build.
-- Raw-ish cleaned tables are loaded from Python; daily tables are built by the SQL files
-- 10_* .. 50_* in this folder.

CREATE TABLE station_meta (
    station_key      VARCHAR PRIMARY KEY,  -- city|site|agency, one row per physical station
    city             VARCHAR NOT NULL,     -- parsed from the CPCB station name
    site             VARCHAR,
    agency           VARCHAR,              -- DPCC, CPCB, IMD, HSPCB, UPPCB, IITM, ...
    provider         VARCHAR,              -- OpenAQ provider of the most recent location id
    lat              DOUBLE,
    lon              DOUBLE,
    location_ids     VARCHAR,              -- OpenAQ location ids merged into this station
    in_scope         BOOLEAN,              -- city is one of the five study cities
    supplementary    BOOLEAN,              -- e.g. US Embassy: robustness only, not in city means
    licence          VARCHAR
);

CREATE TABLE pm25_hourly (               -- cleaned station-hour PM2.5 (µg/m³)
    station_key  VARCHAR,
    hour_start   TIMESTAMP,                -- IST, start of the hourly period
    date         DATE,                     -- IST calendar date
    pm25         DOUBLE,
    n_sources    INTEGER                   -- number of raw records merged
);

CREATE TABLE fire_points (               -- cleaned VIIRS detections, Punjab+Haryana box
    lat          DOUBLE,
    lon          DOUBLE,
    acq_utc      TIMESTAMP,
    date         DATE,                     -- IST date of overpass
    confidence   VARCHAR,                  -- l / n / h
    frp          DOUBLE,                   -- fire radiative power, MW (NULL if invalid)
    daynight     VARCHAR,
    in_core_box  BOOLEAN
);

CREATE TABLE weather_hourly (            -- Open-Meteo (ERA5) hourly, IST
    city                  VARCHAR,
    time                  TIMESTAMP,
    temperature_2m        DOUBLE,          -- °C
    relative_humidity_2m  DOUBLE,          -- %
    wind_speed_10m        DOUBLE,          -- m/s
    wind_direction_10m    DOUBLE,          -- degrees, direction wind blows FROM
    wind_speed_100m       DOUBLE,
    wind_direction_100m   DOUBLE,
    boundary_layer_height DOUBLE           -- m
);

CREATE TABLE calendar (                  -- every study day, used to zero-fill fires
    date     DATE PRIMARY KEY,
    year     INTEGER
);
