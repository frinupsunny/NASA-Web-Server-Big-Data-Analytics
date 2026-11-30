-- =====================================================
-- PROJECT: NASA WEB SERVER LOG ANALYSIS
-- TECHNOLOGY: APACHE HIVE
-- TABLE: nasa_logs
-- =====================================================

-- 1. TOTAL NUMBER OF RECORDS
SELECT COUNT(*) AS total_records
FROM nasa_logs;


-- 2. HTTP STATUS CODE DISTRIBUTION
SELECT
    status_code,
    COUNT(*) AS total_requests
FROM nasa_logs
GROUP BY status_code
ORDER BY total_requests DESC;

-- 3. TOP 10 REQUESTED PAGES
SELECT
    url,
    COUNT(*) AS total_requests
FROM nasa_logs
GROUP BY url
ORDER BY total_requests DESC
LIMIT 10;


-- 4. HOURLY TRAFFIC ANALYSIS
SELECT
    hour,
    COUNT(*) AS total_requests
FROM nasa_logs
GROUP BY hour
ORDER BY hour;


-- 5. TOP 10 VISITORS / HOSTS
SELECT
    host,
    COUNT(*) AS request_count
FROM nasa_logs
GROUP BY host
ORDER BY request_count DESC
LIMIT 10;

-- 6. HTTP METHODS DISTRIBUTION
SELECT
    method,
    COUNT(*) AS total_requests
FROM nasa_logs
GROUP BY method
ORDER BY total_requests DESC;


-- 7. TOTAL BANDWIDTH CONSUMPTION
SELECT
    SUM(response_bytes) AS total_bandwidth_bytes
FROM nasa_logs;

-- =====================================================
-- END OF HIVE ANALYSIS
-- =====================================================
