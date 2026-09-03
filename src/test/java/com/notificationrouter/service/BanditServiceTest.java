package com.notificationrouter.service;

import com.notificationrouter.model.Action;
import com.notificationrouter.model.BanditArmState;
import com.notificationrouter.model.BanditDecision;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pure JUnit 5 test suite for {@link BanditService}.
 * <p>
 * Does NOT use @SpringBootTest, Spring context, or any database.
 */
class BanditServiceTest {

    private BanditService banditService;
    private static final double EPSILON = 1e-6;

    @BeforeEach
    void setUp() {
        banditService = new BanditService();
    }

    @Test
    @DisplayName("Step A: Reproduces exact hand-worked 2D numeric example from roadmap")
    void reproduceStepAWorkedExample() {
        int d = 2;
        double alpha = 0.5;

        // 1. Initial state for NOW and MUTE arms (A^-1 = I_2, b = [0, 0])
        BanditArmState nowState = BanditArmState.initialize(d);
        BanditArmState muteState = BanditArmState.initialize(d);
        BanditArmState batchState = BanditArmState.initialize(d);

        // 2. Incoming context x1 = [0.6, 0.8]^T
        double[] x1 = {0.6, 0.8};

        // Compute initial UCB score on x1 for NOW:
        // theta = [0, 0], expectedPayoff = 0.0, variance = 0.6^2 + 0.8^2 = 1.0, ucb = 0.5 * 1.0 = 0.50
        double initialScore = banditService.computeUcbScore(x1, nowState.getAInverse(), nowState.getBVector(), alpha);
        assertEquals(0.500000, initialScore, EPSILON, "Initial UCB score on x1 must equal 0.50");

        // 3. Receive feedback: reward = 1.0 on NOW arm
        BanditArmState updatedNowState = banditService.update(nowState, x1, 1.0);

        // Verify updated A^-1: [[0.82, -0.24], [-0.24, 0.68]]
        double[][] updatedAInv = updatedNowState.getAInverse();
        assertEquals(0.82, updatedAInv[0][0], EPSILON, "A_inv[0][0] mismatch");
        assertEquals(-0.24, updatedAInv[0][1], EPSILON, "A_inv[0][1] mismatch");
        assertEquals(-0.24, updatedAInv[1][0], EPSILON, "A_inv[1][0] mismatch");
        assertEquals(0.68, updatedAInv[1][1], EPSILON, "A_inv[1][1] mismatch");

        // Verify updated b: [0.6, 0.8]^T
        double[] updatedB = updatedNowState.getBVector();
        assertEquals(0.6, updatedB[0], EPSILON, "b[0] mismatch");
        assertEquals(0.8, updatedB[1], EPSILON, "b[1] mismatch");

        // 4. Next context x2 = [1.0, 0.2]^T
        double[] x2 = {1.0, 0.2};

        // Verify theta = A^-1 * b = [0.30, 0.40]^T
        double[] theta = banditService.computeTheta(updatedAInv, updatedB);
        assertEquals(0.30, theta[0], EPSILON, "theta[0] mismatch");
        assertEquals(0.40, theta[1], EPSILON, "theta[1] mismatch");

        // Verify expected payoff: theta^T * x2 = 0.30 * 1.0 + 0.40 * 0.2 = 0.38
        double expectedPayoff = banditService.dotProduct(theta, x2);
        assertEquals(0.38, expectedPayoff, EPSILON, "expected payoff mismatch");

        // Verify variance: x2^T * A^-1 * x2 = 0.7512
        double[] aInvX2 = banditService.matrixVectorMultiply(updatedAInv, x2);
        double variance = banditService.dotProduct(x2, aInvX2);
        assertEquals(0.7512, variance, EPSILON, "variance mismatch");

        // Verify standard deviation: sqrt(0.7512) ~ 0.8667179...
        double stdDev = Math.sqrt(variance);
        assertEquals(0.866718, stdDev, EPSILON, "uncertainty mismatch");

        // Verify final UCB score on x2: 0.38 + 0.5 * 0.8667179... ~ 0.813359
        double ucbNow = banditService.computeUcbScore(x2, updatedAInv, updatedB, alpha);
        assertEquals(0.813359, ucbNow, EPSILON, "UCB score for NOW arm mismatch");

        // Verify MUTE arm (still at initial state): variance = 1.0^2 + 0.2^2 = 1.04, ucb = 0.5 * sqrt(1.04) ~ 0.509902
        double ucbMute = banditService.computeUcbScore(x2, muteState.getAInverse(), muteState.getBVector(), alpha);
        assertEquals(0.509902, ucbMute, EPSILON, "UCB score for MUTE arm mismatch");

        // 5. Verify multi-arm decision chooses NOW
        Map<Action, BanditArmState> armStates = new EnumMap<>(Action.class);
        armStates.put(Action.NOW, updatedNowState);
        armStates.put(Action.BATCH, batchState);
        armStates.put(Action.MUTE, muteState);

        BanditDecision decision = banditService.decide(x2, armStates, alpha);
        assertEquals(Action.NOW, decision.chosenAction(), "Bandit must select NOW as optimal arm");
        assertEquals(0.813359, decision.scores().get(Action.NOW), EPSILON);
        assertEquals(0.509902, decision.scores().get(Action.MUTE), EPSILON);
    }

    @Test
    @DisplayName("Direct 2x2 matrix inversion mathematically matches Sherman-Morrison update")
    void shermanMorrisonMatchesDirectInversion() {
        int d = 2;
        double[] x = {0.6, 0.8};

        // Sherman-Morrison update from A = I
        BanditArmState initial = BanditArmState.initialize(d);
        BanditArmState smUpdated = banditService.update(initial, x, 1.0);
        double[][] aInvSM = smUpdated.getAInverse();

        // Direct inverse of (I + x x^T):
        // A = [[1 + 0.36, 0.48], [0.48, 1 + 0.64]] = [[1.36, 0.48], [0.48, 1.64]]
        // det(A) = 1.36 * 1.64 - 0.48^2 = 2.2304 - 0.2304 = 2.0
        // A^-1 = (1/2.0) * [[1.64, -0.48], [-0.48, 1.36]] = [[0.82, -0.24], [-0.24, 0.68]]
        double det = 1.36 * 1.64 - 0.48 * 0.48;
        double[][] aInvDirect = {
                {1.64 / det, -0.48 / det},
                {-0.48 / det, 1.36 / det}
        };

        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                assertEquals(aInvDirect[i][j], aInvSM[i][j], 1e-12,
                        "Sherman-Morrison must match direct inversion to floating point precision");
            }
        }
    }

    @Test
    @DisplayName("Full 65-dimensional context handling preserves matrix symmetry and positivity")
    void productionDimension65Properties() {
        int d = 65;
        double alpha = 0.3;
        Random rng = new Random(42);

        Map<Action, BanditArmState> armStates = new EnumMap<>(Action.class);
        for (Action a : Action.values()) {
            armStates.put(a, BanditArmState.initialize(d));
        }

        // Simulate 20 updates with random 65-dimensional unit-norm context vectors
        for (int step = 0; step < 20; step++) {
            double[] x = new double[d];
            double norm = 0.0;
            for (int i = 0; i < d; i++) {
                x[i] = rng.nextGaussian();
                norm += x[i] * x[i];
            }
            norm = Math.sqrt(norm);
            for (int i = 0; i < d; i++) {
                x[i] /= norm;
            }

            BanditDecision decision = banditService.decide(x, armStates, alpha);
            assertNotNull(decision.chosenAction());

            // Check uncertainty bound is strictly positive
            assertTrue(decision.uncertainties().get(decision.chosenAction()) > 0.0);

            // Update chosen arm with reward in [-1.0, 1.0]
            double reward = rng.nextDouble() * 2.0 - 1.0;
            BanditArmState updatedState = banditService.update(armStates.get(decision.chosenAction()), x, reward);
            armStates.put(decision.chosenAction(), updatedState);

            // Invariance check: A^-1 must remain symmetric
            double[][] aInv = updatedState.getAInverse();
            for (int r = 0; r < d; r++) {
                for (int c = r + 1; c < d; c++) {
                    assertEquals(aInv[r][c], aInv[c][r], 1e-9, "Matrix must remain symmetric");
                }
            }
        }
    }

    @Test
    @DisplayName("Dimension mismatch validation")
    void dimensionMismatchValidation() {
        BanditArmState state = BanditArmState.initialize(65);
        double[] wrongContext = new double[33]; // Wrong dimension

        assertThrows(IllegalArgumentException.class, () ->
                banditService.update(state, wrongContext, 1.0));

        Map<Action, BanditArmState> states = Map.of(
                Action.NOW, state,
                Action.BATCH, state,
                Action.MUTE, state
        );
        assertThrows(IllegalArgumentException.class, () ->
                banditService.decide(wrongContext, states, 0.3));

        assertThrows(IllegalArgumentException.class, () ->
                banditService.decide(new double[65], states, -0.1));
    }

    @Test
    @DisplayName("Decoupling Guard: BanditService, BanditArmState, and BanditDecision have ZERO persistence imports")
    void verifyZeroPersistenceImports() throws IOException {
        List<String> forbiddenPackages = List.of(
                "jakarta.persistence",
                "javax.persistence",
                "org.springframework.data",
                "org.hibernate",
                "com.notificationrouter.repository",
                "com.notificationrouter.entity"
        );

        List<Path> filesToCheck = List.of(
                Path.of("src/main/java/com/notificationrouter/service/BanditService.java"),
                Path.of("src/main/java/com/notificationrouter/model/BanditArmState.java"),
                Path.of("src/main/java/com/notificationrouter/model/BanditDecision.java"),
                Path.of("src/main/java/com/notificationrouter/model/Action.java")
        );

        for (Path file : filesToCheck) {
            assertTrue(Files.exists(file), "File must exist: " + file);
            String content = Files.readString(file);
            for (String forbidden : forbiddenPackages) {
                assertFalse(content.contains(forbidden),
                        String.format("File %s must NOT import or reference forbidden package: %s",
                                file.getFileName(), forbidden));
            }
        }
    }
}
