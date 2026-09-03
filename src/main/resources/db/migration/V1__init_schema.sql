-- =============================================================================
-- Personalized Notification Router — Initial Database Schema
-- Migration: V1__init_schema.sql
-- =============================================================================

-- 1. Users table (v1 uses anonymous_token cookie identity, ready for v2 auth)
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    anonymous_token VARCHAR(255) NOT NULL UNIQUE,
    email VARCHAR(255) NULL,
    password_hash VARCHAR(255) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Notifications table (raw incoming notifications with categorical context)
CREATE TABLE notifications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    app_source VARCHAR(64) NOT NULL,
    sender_type VARCHAR(64) NOT NULL,
    content_type VARCHAR(64) NOT NULL,
    time_slot VARCHAR(64) NOT NULL,
    user_context VARCHAR(64) NOT NULL,
    notification_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Decisions table (routing decision made by the bandit agent)
-- Note: notification_id is a plain FK (non-unique) to allow re-decisions/retries if needed
CREATE TABLE decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    notification_id UUID NOT NULL REFERENCES notifications(id) ON DELETE CASCADE,
    chosen_action VARCHAR(32) NOT NULL,
    score_now DOUBLE PRECISION NOT NULL,
    score_batch DOUBLE PRECISION NOT NULL,
    score_mute DOUBLE PRECISION NOT NULL,
    decided_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Feedback table (user-provided true action and computed reward)
-- Note: decision_id is strictly UNIQUE — exactly one feedback per decision
CREATE TABLE feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    decision_id UUID NOT NULL UNIQUE REFERENCES decisions(id) ON DELETE CASCADE,
    true_action VARCHAR(32) NOT NULL,
    reward DOUBLE PRECISION NOT NULL,
    given_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Bandit State table (disjoint LinUCB parameters per user and arm)
-- Stores a_inverse (65x65 matrix) and b_vector (65 vector) as JSONB
CREATE TABLE bandit_state (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    arm VARCHAR(32) NOT NULL,
    a_inverse JSONB NOT NULL,
    b_vector JSONB NOT NULL,
    dimension INTEGER NOT NULL DEFAULT 65,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_bandit_state_user_arm UNIQUE (user_id, arm)
);

-- Indexes for efficient querying and foreign key lookups
CREATE INDEX idx_notifications_user_id ON notifications(user_id);
CREATE INDEX idx_notifications_created_at ON notifications(created_at);
CREATE INDEX idx_decisions_notification_id ON decisions(notification_id);
CREATE INDEX idx_decisions_decided_at ON decisions(decided_at);
CREATE INDEX idx_feedback_decision_id ON feedback(decision_id);
CREATE INDEX idx_bandit_state_user_id ON bandit_state(user_id);
