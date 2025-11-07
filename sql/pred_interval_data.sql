-- FUEL_TABLE: fuel_{train,rank_submission}
-- TIMESERIES_TABLE: flighst_{train,rank}
SELECT
y.*,
s.altitude as start_altitude,
s.groundspeed as start_groundspeed,
s.source as start_source,
e.altitude as end_altitude,
e.groundspeed as end_groundspeed,
e.source as end_source
FROM {FUEL_TABLE} y
LEFT JOIN {TIMESERIES_TABLE} s on (y.flight_id = s.flight_id) and (y.start = s.timestamp)
LEFT JOIN {TIMESERIES_TABLE} e on (y.flight_id = e.flight_id) and (y.end = e.timestamp)