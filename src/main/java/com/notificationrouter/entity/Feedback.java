package com.notificationrouter.entity;

import jakarta.persistence.*;
import lombok.*;

import java.time.Instant;
import java.util.UUID;

/**
 * Feedback entity recording user ground-truth preference and computed bandit reward.
 * Has a strict {@code @OneToOne} unique relationship to {@link Decision}.
 */
@Entity
@Table(name = "feedback")
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class Feedback {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    @Column(name = "id", updatable = false, nullable = false)
    private UUID id;

    @OneToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "decision_id", nullable = false, unique = true)
    private Decision decision;

    @Column(name = "true_action", nullable = false, length = 32)
    private String trueAction;

    @Column(name = "reward", nullable = false)
    private double reward;

    @Column(name = "given_at", nullable = false, updatable = false)
    private Instant givenAt;

    @PrePersist
    protected void onCreate() {
        if (givenAt == null) {
            givenAt = Instant.now();
        }
    }
}
