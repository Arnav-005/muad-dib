package com.notificationrouter.entity;

import jakarta.persistence.*;
import lombok.*;

import java.time.Instant;
import java.util.UUID;

/**
 * Notification entity capturing incoming notification details and context features.
 */
@Entity
@Table(name = "notifications")
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class Notification {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    @Column(name = "id", updatable = false, nullable = false)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "user_id", nullable = false)
    private User user;

    @Column(name = "app_source", nullable = false, length = 64)
    private String appSource;

    @Column(name = "sender_type", nullable = false, length = 64)
    private String senderType;

    @Column(name = "content_type", nullable = false, length = 64)
    private String contentType;

    @Column(name = "time_slot", nullable = false, length = 64)
    private String timeSlot;

    @Column(name = "user_context", nullable = false, length = 64)
    private String userContext;

    @Column(name = "notification_text", nullable = false, columnDefinition = "TEXT")
    private String notificationText;

    @Column(name = "created_at", nullable = false, updatable = false)
    private Instant createdAt;

    @PrePersist
    protected void onCreate() {
        if (createdAt == null) {
            createdAt = Instant.now();
        }
    }
}
