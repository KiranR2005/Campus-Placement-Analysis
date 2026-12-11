-- Campus Placement Data Analytics - MySQL Schema
-- Database: campus_placement_db

CREATE DATABASE IF NOT EXISTS campus_placement_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE campus_placement_db;

CREATE TABLE IF NOT EXISTS student_placements (
    student_id INT AUTO_INCREMENT PRIMARY KEY,
    ssc_p DECIMAL(5, 2) NOT NULL,
    hsc_p DECIMAL(5, 2) NOT NULL,
    degree_p DECIMAL(5, 2) NOT NULL,
    etest_p DECIMAL(5, 2) NOT NULL,
    mba_p DECIMAL(5, 2) NOT NULL,
    gender VARCHAR(10) NOT NULL,
    ssc_b VARCHAR(20) NOT NULL,
    hsc_b VARCHAR(20) NOT NULL,
    hsc_s VARCHAR(30) NOT NULL,
    degree_t VARCHAR(30) NOT NULL,
    workex VARCHAR(10) NOT NULL,
    specialisation VARCHAR(30) NOT NULL,
    status VARCHAR(20) NOT NULL,
    salary DECIMAL(12, 2) NULL DEFAULT NULL,
    record_hash CHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_student_placements_record_hash UNIQUE (record_hash),
    CONSTRAINT chk_ssc_p CHECK (ssc_p >= 0.00 AND ssc_p <= 100.00),
    CONSTRAINT chk_hsc_p CHECK (hsc_p >= 0.00 AND hsc_p <= 100.00),
    CONSTRAINT chk_degree_p CHECK (degree_p >= 0.00 AND degree_p <= 100.00),
    CONSTRAINT chk_etest_p CHECK (etest_p >= 0.00 AND etest_p <= 100.00),
    CONSTRAINT chk_mba_p CHECK (mba_p >= 0.00 AND mba_p <= 100.00),
    CONSTRAINT chk_status CHECK (status IN ('Placed', 'Not Placed')),
    CONSTRAINT chk_salary_positive CHECK (salary IS NULL OR salary > 0.00),

    INDEX idx_student_placements_status (status),
    INDEX idx_student_placements_degree_t (degree_t),
    INDEX idx_student_placements_specialisation (specialisation),
    INDEX idx_student_placements_workex (workex),
    INDEX idx_student_placements_gender (gender)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
