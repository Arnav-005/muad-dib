package com.notificationrouter.service;

import com.notificationrouter.model.Action;
import com.notificationrouter.model.BanditArmState;
import com.notificationrouter.model.BanditDecision;
import org.springframework.stereotype.Service;

import java.util.EnumMap;
import java.util.Map;
import java.util.Objects;

/**
 * Pure mathematical implementation of the Disjoint Contextual Bandit (LinUCB)
 * with Sherman-Morrison $O(d^2)$ rank-1 matrix inversion updates.
 * <p>
 * This service is fully decoupled from persistence and database entities:
 * it operates purely on in-memory arrays and {@link BanditArmState} models,
 * allowing full testability without any Spring context or database.
 */
@Service
public class BanditService {

    /**
     * Evaluates all arms for a given context vector and selects the arm with the highest UCB score.
     *
     * @param context   the context feature vector $x \in \mathbb{R}^d$
     * @param armStates mapping of each available {@link Action} to its current {@link BanditArmState}
     * @param alpha     exploration parameter ($\alpha > 0$)
     * @return a {@link BanditDecision} containing the chosen action and all per-arm metrics
     */
    public BanditDecision decide(double[] context, Map<Action, BanditArmState> armStates, double alpha) {
        Objects.requireNonNull(context, "context vector cannot be null");
        Objects.requireNonNull(armStates, "armStates cannot be null");
        if (alpha < 0) {
            throw new IllegalArgumentException("alpha must be non-negative, got: " + alpha);
        }

        int d = context.length;
        if (d == 0) {
            throw new IllegalArgumentException("Context vector dimension cannot be 0");
        }

        Map<Action, Double> scores = new EnumMap<>(Action.class);
        Map<Action, Double> expectedPayoffs = new EnumMap<>(Action.class);
        Map<Action, Double> uncertainties = new EnumMap<>(Action.class);

        Action bestAction = null;
        double bestScore = Double.NEGATIVE_INFINITY;

        for (Action action : Action.values()) {
            BanditArmState state = armStates.get(action);
            if (state == null) {
                throw new IllegalArgumentException("Missing BanditArmState for arm: " + action);
            }
            if (state.getDimension() != d) {
                throw new IllegalArgumentException(String.format(
                        "Dimension mismatch for arm %s: context length is %d but arm dimension is %d",
                        action, d, state.getDimension()));
            }

            double[][] aInv = state.getAInverse();
            double[] b = state.getBVector();

            double[] theta = computeTheta(aInv, b);
            double expectedPayoff = dotProduct(theta, context);

            // Variance: x^T * A^{-1} * x
            double[] aInvX = matrixVectorMultiply(aInv, context);
            double variance = dotProduct(context, aInvX);
            if (variance < 0.0) {
                // Guard against floating point underflow/noise near zero
                variance = 0.0;
            }
            double uncertainty = Math.sqrt(variance);
            double ucbScore = expectedPayoff + alpha * uncertainty;

            scores.put(action, ucbScore);
            expectedPayoffs.put(action, expectedPayoff);
            uncertainties.put(action, uncertainty);

            // Strict inequality ensures deterministic tie-breaking in Action enum declaration order
            if (ucbScore > bestScore) {
                bestScore = ucbScore;
                bestAction = action;
            }
        }

        return new BanditDecision(bestAction, scores, expectedPayoffs, uncertainties);
    }

    /**
     * Computes the scalar UCB score for an incoming context vector given an arm's
     * inverse covariance matrix and bias vector.
     * <p>
     * Formula:
     * $$\text{UCB}(x) = (A^{-1} b)^T x + \alpha \sqrt{x^T A^{-1} x}$$
     *
     * @param context  context vector $x$
     * @param aInverse inverse covariance matrix $A^{-1}$
     * @param bVector  bias vector $b$
     * @param alpha    exploration parameter $\alpha$
     * @return UCB score
     */
    public double computeUcbScore(double[] context, double[][] aInverse, double[] bVector, double alpha) {
        validateDimensions(context, aInverse, bVector);
        double[] theta = computeTheta(aInverse, bVector);
        double expectedPayoff = dotProduct(theta, context);

        double[] aInvX = matrixVectorMultiply(aInverse, context);
        double variance = dotProduct(context, aInvX);
        if (variance < 0.0) {
            variance = 0.0;
        }
        return expectedPayoff + alpha * Math.sqrt(variance);
    }

    /**
     * Computes the ridge regression parameter estimate vector $\hat{\theta} = A^{-1} b$.
     *
     * @param aInverse inverse covariance matrix $A^{-1} \in \mathbb{R}^{d \times d}$
     * @param bVector  bias vector $b \in \mathbb{R}^d$
     * @return vector $\hat{\theta} \in \mathbb{R}^d$
     */
    public double[] computeTheta(double[][] aInverse, double[] bVector) {
        return matrixVectorMultiply(aInverse, bVector);
    }

    /**
     * Performs the incremental Sherman-Morrison rank-1 update to the arm's inverse covariance matrix
     * and bias vector after observing feedback reward $r$.
     * <p>
     * Rank-1 Update Equations:
     * $$v = A^{-1} x$$
     * $$\text{denom} = 1.0 + x^T v = 1.0 + x^T A^{-1} x$$
     * $$A_{\text{new}}^{-1} = A^{-1} - \frac{v v^T}{\text{denom}}$$
     * $$b_{\text{new}} = b + r \cdot x$$
     *
     * @param currentState the arm's state prior to update
     * @param context      the context vector $x \in \mathbb{R}^d$ associated with the decision
     * @param reward       the observed scalar reward $r$
     * @return a new {@link BanditArmState} with updated $A^{-1}$ and $b$
     */
    public BanditArmState update(BanditArmState currentState, double[] context, double reward) {
        Objects.requireNonNull(currentState, "currentState cannot be null");
        Objects.requireNonNull(context, "context cannot be null");

        int d = currentState.getDimension();
        if (context.length != d) {
            throw new IllegalArgumentException(String.format(
                    "Context length (%d) does not match arm state dimension (%d)", context.length, d));
        }

        double[][] aInv = currentState.getAInverse();
        double[] b = currentState.getBVector();

        // 1. v = A^{-1} * x  [O(d^2)]
        double[] v = matrixVectorMultiply(aInv, context);

        // 2. denom = 1.0 + x^T * v  [O(d)]
        double denom = 1.0 + dotProduct(context, v);
        if (Math.abs(denom) < 1e-12) {
            throw ArithmeticException("Sherman-Morrison denominator is near zero: " + denom);
        }

        // 3. outer product v * v^T divided by denom  [O(d^2)]
        // 4. A_new^{-1} = A^{-1} - (v v^T) / denom
        double[][] aInvNew = new double[d][d];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                double delta = (v[i] * v[j]) / denom;
                aInvNew[i][j] = aInv[i][j] - delta;
            }
        }

        // 5. b_new = b + reward * x  [O(d)]
        double[] bNew = new double[d];
        for (int i = 0; i < d; i++) {
            bNew[i] = b[i] + reward * context[i];
        }

        return new BanditArmState(aInvNew, bNew);
    }

    // ── Pure Vector & Matrix Math Utilities ──────────────────────────────────────

    public double dotProduct(double[] u, double[] v) {
        if (u.length != v.length) {
            throw new IllegalArgumentException(
                    "Vectors must have same length: " + u.length + " vs " + v.length);
        }
        double sum = 0.0;
        for (int i = 0; i < u.length; i++) {
            sum += u[i] * v[i];
        }
        return sum;
    }

    public double[] matrixVectorMultiply(double[][] matrix, double[] vector) {
        int rows = matrix.length;
        int cols = vector.length;
        if (rows == 0) {
            return new double[0];
        }
        if (matrix[0].length != cols) {
            throw new IllegalArgumentException(
                    "Matrix columns (" + matrix[0].length + ") must match vector length (" + cols + ")");
        }
        double[] result = new double[rows];
        for (int i = 0; i < rows; i++) {
            double sum = 0.0;
            for (int j = 0; j < cols; j++) {
                sum += matrix[i][j] * vector[j];
            }
            result[i] = sum;
        }
        return result;
    }

    private void validateDimensions(double[] context, double[][] aInverse, double[] bVector) {
        Objects.requireNonNull(context, "context cannot be null");
        Objects.requireNonNull(aInverse, "aInverse cannot be null");
        Objects.requireNonNull(bVector, "bVector cannot be null");

        int d = context.length;
        if (aInverse.length != d || bVector.length != d) {
            throw new IllegalArgumentException(String.format(
                    "Dimension mismatch: context has length %d, aInverse has %d rows, bVector has length %d",
                    d, aInverse.length, bVector.length));
        }
        for (int i = 0; i < d; i++) {
            if (aInverse[i].length != d) {
                throw new IllegalArgumentException("Matrix row " + i + " length must equal " + d);
            }
        }
    }

    private RuntimeException ArithmeticException(String message) {
        return new ArithmeticException(message);
    }
}
