package com.notificationrouter.migration;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Validates the Flyway migration script structure, constraints, and schema conformance.
 */
class FlywayMigrationValidationTest {

    @Test
    @DisplayName("V1 migration script exists and enforces correct tables and constraints")
    void validateV1MigrationScript() throws IOException {
        Path migrationPath = Paths.get("src/main/resources/db/migration/V1__init_schema.sql");
        assertTrue(Files.exists(migrationPath), "V1__init_schema.sql must exist");

        String sql = Files.readString(migrationPath);
        assertFalse(sql.isBlank(), "Migration script must not be empty");

        // 1. All 5 tables created
        assertTrue(sql.contains("CREATE TABLE users"), "Must create users table");
        assertTrue(sql.contains("CREATE TABLE notifications"), "Must create notifications table");
        assertTrue(sql.contains("CREATE TABLE decisions"), "Must create decisions table");
        assertTrue(sql.contains("CREATE TABLE feedback"), "Must create feedback table");
        assertTrue(sql.contains("CREATE TABLE bandit_state"), "Must create bandit_state table");

        // 2. Schema relationship verification:
        // Feedback has a UNIQUE constraint on decision_id
        assertTrue(sql.matches("(?s).*decision_id UUID NOT NULL UNIQUE REFERENCES decisions\\(id\\).*"),
                "feedback.decision_id must be UNIQUE");

        // Decisions has a plain FK (NO UNIQUE) on notification_id
        assertTrue(sql.matches("(?s).*notification_id UUID NOT NULL REFERENCES notifications\\(id\\).*"),
                "decisions.notification_id must be a plain FK");
        assertFalse(sql.matches("(?s).*notification_id UUID NOT NULL UNIQUE REFERENCES notifications\\(id\\).*"),
                "decisions.notification_id must NOT be UNIQUE");

        // Bandit state has composite unique constraint on (user_id, arm)
        assertTrue(sql.contains("uq_bandit_state_user_arm UNIQUE (user_id, arm)"),
                "bandit_state must enforce composite unique on (user_id, arm)");

        // JSONB columns on bandit_state
        assertTrue(sql.contains("a_inverse JSONB NOT NULL"),
                "bandit_state must store a_inverse as JSONB");
        assertTrue(sql.contains("b_vector JSONB NOT NULL"),
                "bandit_state must store b_vector as JSONB");
    }
}
