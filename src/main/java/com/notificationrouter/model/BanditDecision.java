package com.notificationrouter.model;

import java.util.Collections;
import java.util.Map;
import java.util.Objects;

/**
 * Immutable decision record returned by {@link com.notificationrouter.service.BanditService#decide}.
 * <p>
 * Contains the chosen action alongside the per-arm UCB scores, expected payoffs,
 * and uncertainty bounds for full observability in the dashboard.
 * Zero persistence dependencies.
 *
 * @param chosenAction    the selected arm (highest UCB score)
 * @param scores          map of arm to UCB score ($\hat{\mu}_a + \alpha \sigma_a$)
 * @param expectedPayoffs map of arm to expected payoff ($\hat{\mu}_a = \hat{\theta}_a^T x$)
 * @param uncertainties   map of arm to standard deviation bound ($\sigma_a = \sqrt{x^T A_a^{-1} x}$)
 */
public record BanditDecision(
        Action chosenAction,
        Map<Action, Double> scores,
        Map<Action, Double> expectedPayoffs,
        Map<Action, Double> uncertainties
) {
    public BanditDecision {
        Objects.requireNonNull(chosenAction, "chosenAction cannot be null");
        scores = Collections.unmodifiableMap(scores);
        expectedPayoffs = Collections.unmodifiableMap(expectedPayoffs);
        uncertainties = Collections.unmodifiableMap(uncertainties);
    }
}
