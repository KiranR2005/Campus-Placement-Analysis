-- Campus Placement Data Analytics - Analytical SQL Queries
-- Target table: campus_placement_db.student_placements
-- Note: NULL salary values for 'Not Placed' students are preserved and never treated as 0.

-- @name: total_student_count
SELECT
    COUNT(*) AS total_students
FROM student_placements;

-- @name: placed_student_count
SELECT
    COUNT(*) AS placed_students
FROM student_placements
WHERE status = 'Placed';

-- @name: not_placed_student_count
SELECT
    COUNT(*) AS not_placed_students
FROM student_placements
WHERE status = 'Not Placed';

-- @name: overall_placement_percentage
SELECT
    COUNT(*) AS total_students,
    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS placement_percentage
FROM student_placements;

-- @name: placement_percentage_by_gender
SELECT
    gender,
    COUNT(*) AS total_students,
    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS placement_percentage
FROM student_placements
GROUP BY gender
ORDER BY placement_percentage DESC, gender ASC;

-- @name: placement_percentage_by_degree_type
SELECT
    degree_t,
    COUNT(*) AS total_students,
    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS placement_percentage
FROM student_placements
GROUP BY degree_t
ORDER BY placement_percentage DESC, degree_t ASC;

-- @name: placement_percentage_by_specialisation
SELECT
    specialisation,
    COUNT(*) AS total_students,
    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS placement_percentage
FROM student_placements
GROUP BY specialisation
ORDER BY placement_percentage DESC, specialisation ASC;

-- @name: work_experience_vs_placement
SELECT
    workex,
    COUNT(*) AS total_students,
    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_students,
    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_students,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS placement_percentage,
    ROUND(AVG(CASE WHEN status = 'Placed' THEN salary END), 2) AS avg_placed_salary
FROM student_placements
GROUP BY workex
ORDER BY placement_percentage DESC, workex ASC;

-- @name: avg_ssc_by_status
SELECT
    status,
    COUNT(*) AS student_count,
    ROUND(AVG(ssc_p), 2) AS avg_ssc_p,
    ROUND(MIN(ssc_p), 2) AS min_ssc_p,
    ROUND(MAX(ssc_p), 2) AS max_ssc_p
FROM student_placements
GROUP BY status
ORDER BY status ASC;

-- @name: avg_hsc_by_status
SELECT
    status,
    COUNT(*) AS student_count,
    ROUND(AVG(hsc_p), 2) AS avg_hsc_p,
    ROUND(MIN(hsc_p), 2) AS min_hsc_p,
    ROUND(MAX(hsc_p), 2) AS max_hsc_p
FROM student_placements
GROUP BY status
ORDER BY status ASC;

-- @name: avg_degree_by_status
SELECT
    status,
    COUNT(*) AS student_count,
    ROUND(AVG(degree_p), 2) AS avg_degree_p,
    ROUND(MIN(degree_p), 2) AS min_degree_p,
    ROUND(MAX(degree_p), 2) AS max_degree_p
FROM student_placements
GROUP BY status
ORDER BY status ASC;

-- @name: avg_etest_by_status
SELECT
    status,
    COUNT(*) AS student_count,
    ROUND(AVG(etest_p), 2) AS avg_etest_p,
    ROUND(MIN(etest_p), 2) AS min_etest_p,
    ROUND(MAX(etest_p), 2) AS max_etest_p
FROM student_placements
GROUP BY status
ORDER BY status ASC;

-- @name: avg_mba_by_status
SELECT
    status,
    COUNT(*) AS student_count,
    ROUND(AVG(mba_p), 2) AS avg_mba_p,
    ROUND(MIN(mba_p), 2) AS min_mba_p,
    ROUND(MAX(mba_p), 2) AS max_mba_p
FROM student_placements
GROUP BY status
ORDER BY status ASC;

-- @name: avg_salary_placed
SELECT
    COUNT(*) AS placed_with_salary_count,
    ROUND(AVG(salary), 2) AS avg_salary
FROM student_placements
WHERE status = 'Placed'
  AND salary IS NOT NULL;

-- @name: min_max_salary_placed
SELECT
    COUNT(*) AS placed_with_salary_count,
    ROUND(MIN(salary), 2) AS min_salary,
    ROUND(MAX(salary), 2) AS max_salary
FROM student_placements
WHERE status = 'Placed'
  AND salary IS NOT NULL;

-- @name: salary_distribution_by_specialisation
SELECT
    specialisation,
    COUNT(*) AS placed_count,
    ROUND(MIN(salary), 2) AS min_salary,
    ROUND(AVG(salary), 2) AS avg_salary,
    ROUND(MAX(salary), 2) AS max_salary,
    ROUND(STDDEV_SAMP(salary), 2) AS stddev_salary
FROM student_placements
WHERE status = 'Placed'
  AND salary IS NOT NULL
GROUP BY specialisation
ORDER BY avg_salary DESC, specialisation ASC;
