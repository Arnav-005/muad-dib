package com.notificationrouter.entity;

import com.notificationrouter.model.Action;
import jakarta.persistence.*;
import lombok.*;

import java.time.Instant;
import java.util.UUID;

/**
 * Decision entity recording the routing action and per-arm UCB scores chosen by the bandit agent.
 * <p>
 * Note: Mapped as {@code @ManyToOne} to {@link Notification} to match the plain foreign key
 * in the database schema (without unique constraint), allowing re-decisions or retries.
 */
@Entity
@Table(name = "decisions")
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class Decision {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    @Column(name = "id", updatable = false, nullable = false)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "notification_id", nullable = false)
    private Notification notification;

    @Enumerated(EnumType.STRING)
    @Column(name = "chosen_action", nullable = false, length = 32)
    private Action chosenAction;

    @Column(name = "score_now", nullable = false)
    private double scoreNow;

    @Column(name = "score_batch", nullable = false)
    private double scoreBatch;

    @Column(name = "score_mute", nullable = false)
    private double scoreMute;

    @Column(name = "decided_at", nullable = false, updatable = false)
    private Instant decidedAt;

    @PrePersist
    protected void onCreate() {
        if (decidedAt == null) {
            decidedAt = Instant.now();
        }
    }
}
