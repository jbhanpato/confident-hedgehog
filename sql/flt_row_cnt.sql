SELECT 
flight_id,
count(*)
FROM {TABLE}
group by flight_id