package com.notificationrouter.entity;

import com.notificationrouter.entity.converter.DoubleMatrixJsonConverter;
import com.notificationrouter.entity.converter.DoubleVectorJsonConverter;
import com.notificationrouter.model.Action;
import jakarta.persistence.*;
import lombok.*;

import java.time.Instant;
import java.util.UUID;

/**
 * BanditState entity persisting the disjoint LinUCB parameters per user and per arm.
 * <p>
 * Columns {@code a_inverse} (65x65 matrix) and {@code b_vector} (65-length vector)
 * are mapped to PostgreSQL {@code JSONB} columns via custom JPA {@link AttributeConverter}s.
 * Enforces unique constraint on {@code (user_id, arm)}.
 */
@Entity
@Table(
        name = "bandit_state",
        uniqueConstraints = {
                @UniqueConstraint(name = "uq_bandit_state_user_arm", columnNames = {"user_id", "arm"})
        }
)
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class BanditState {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    @Column(name = "id", updatable = false, nullable = false)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "user_id", nullable = false)
    private User user;

    @Enumerated(EnumType.STRING)
    @Column(name = "arm", nullable = false, length = 32)
    private Action arm;

    @Convert(converter = DoubleMatrixJsonConverter.class)
    @Column(name = "a_inverse", nullable = false, columnDefinition = "jsonb")
    private double[][] aInverse;

    @Convert(converter = DoubleVectorJsonConverter.class)
    @Column(name = "b_vector", nullable = false, columnDefinition = "jsonb")
    private double[] bVector;

    @Column(name = "dimension", nullable = false)
    @Builder.Default
    private int dimension = 65;

    @Column(name = "updated_at", nullable = false)
    private Instant updatedAt;

    @PrePersist
    @PreUpdate
    protected void onUpdate() {
        this.updatedAt = Instant.now();
    }
}
