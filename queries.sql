-- ============================================================
-- Smart City Traffic and Road Safety Analysis: Thiruvananthapuram
-- SQL Queries (MySQL 8+)
-- Database : tvm_road_accidents
-- Table    : tvm_accidents
-- ============================================================

USE tvm_road_accidents;


-- 1. Overall accident summary (total accidents, deaths and injuries)
SELECT COUNT(accident_id)  AS total_accidents,
       SUM(persons_killed) AS total_deaths,
       SUM(persons_injured) AS total_injuries
FROM tvm_accidents;


-- 2. Accidents by severity
SELECT severity,
       COUNT(accident_id) AS total_accidents
FROM tvm_accidents
GROUP BY severity
ORDER BY total_accidents DESC;


-- 3. Accidents per location (black spots)
SELECT location_name,
       COUNT(accident_id) AS total_accidents
FROM tvm_accidents
GROUP BY location_name
ORDER BY total_accidents DESC;


-- 4. Accident types at each location
SELECT location_name,
       accident_type,
       COUNT(accident_id) AS total_accidents
FROM tvm_accidents
GROUP BY location_name, accident_type
ORDER BY location_name, total_accidents DESC;


-- 5. Accidents by accident type
SELECT accident_type,
       COUNT(accident_id) AS total_accidents
FROM tvm_accidents
GROUP BY accident_type
ORDER BY total_accidents DESC;


-- 6. Accidents by cause
SELECT cause,
       COUNT(accident_id) AS total_accidents
FROM tvm_accidents
GROUP BY cause
ORDER BY total_accidents DESC;


-- 7. Deaths and injuries per location
SELECT location_name,
       SUM(persons_killed)  AS total_persons_killed,
       SUM(persons_injured) AS total_persons_injured
FROM tvm_accidents
GROUP BY location_name
ORDER BY total_persons_killed DESC;


-- 8. Accidents, deaths and injuries by vehicle type
SELECT vehicle_type,
       COUNT(accident_id)   AS total_accidents,
       SUM(persons_killed)  AS total_deaths,
       SUM(persons_injured) AS total_injuries
FROM tvm_accidents
GROUP BY vehicle_type
ORDER BY total_accidents DESC;


-- 9. Accidents, average speed and deaths by weather condition
SELECT weather_condition,
       COUNT(accident_id)            AS total_accidents,
       ROUND(AVG(avg_speed_kmph), 1) AS avg_speed_kmph,
       SUM(persons_killed)           AS total_deaths
FROM tvm_accidents
GROUP BY weather_condition
ORDER BY total_accidents DESC;


-- 10. Accidents, average speed and deaths by road condition
SELECT road_condition,
       COUNT(accident_id)            AS total_accidents,
       ROUND(AVG(avg_speed_kmph), 1) AS avg_speed_kmph,
       SUM(persons_killed)           AS total_deaths
FROM tvm_accidents
GROUP BY road_condition
ORDER BY total_accidents DESC;


-- 11. Most common cause of accidents at each location
SELECT location_name,
       cause,
       total_accidents
FROM (
    SELECT location_name,
           cause,
           COUNT(accident_id) AS total_accidents,
           RANK() OVER (PARTITION BY location_name
                        ORDER BY COUNT(accident_id) DESC) AS rnk
    FROM tvm_accidents
    GROUP BY location_name, cause
) t
WHERE rnk = 1
ORDER BY total_accidents DESC;
