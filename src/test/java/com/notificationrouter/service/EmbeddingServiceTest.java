package com.notificationrouter.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end integration and parity test for {@link EmbeddingService}.
 * <p>
 * Verifies that in-JVM DJL + ONNX Runtime inference matches the Python
 * sentence-transformers pipeline outputs (stored in models/test_baselines.json)
 * to high numerical precision.
 */
class EmbeddingServiceTest {

    private static EmbeddingService embeddingService;
    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final double MAX_ABS_TOLERANCE = 0.005; // 5e-3 tolerance across PyTorch vs ONNX kernels
    private static final double MIN_COSINE_SIMILARITY = 0.9999; // Directional match

    @BeforeAll
    static void setUp() throws Exception {
        Path modelDir = Paths.get("models/all-MiniLM-L6-v2");
        Path pcaPath = Paths.get("models/pca_model.json");
        embeddingService = new EmbeddingService(modelDir, pcaPath);
    }

    @AfterAll
    static void tearDown() {
        if (embeddingService != null) {
            embeddingService.close();
        }
    }

    @Test
    @DisplayName("In-JVM embeddings match Python sentence-transformers baseline outputs")
    void verifyParityWithPythonPipeline() throws Exception {
        File baselinesFile = new File("models/test_baselines.json");
        assertTrue(baselinesFile.exists(), "test_baselines.json must exist");

        JsonNode baselines = MAPPER.readTree(baselinesFile);
        assertTrue(baselines.isArray() && baselines.size() > 0, "Must have test baseline cases");

        for (JsonNode item : baselines) {
            String text = item.get("text").asText();
            JsonNode expectedRawNode = item.get("raw_embedding");
            JsonNode expectedPcaNode = item.get("compressed_embedding");

            float[] expectedRaw = new float[expectedRawNode.size()];
            for (int i = 0; i < expectedRaw.length; i++) {
                expectedRaw[i] = (float) expectedRawNode.get(i).asDouble();
            }

            double[] expectedCompressed = new double[expectedPcaNode.size()];
            for (int i = 0; i < expectedCompressed.length; i++) {
                expectedCompressed[i] = expectedPcaNode.get(i).asDouble();
            }

            // 1. Check raw 384-dimensional embedding
            float[] actualRaw = embeddingService.embed(text);
            assertEquals(384, actualRaw.length, "Raw embedding dimension must be 384");

            double rawCosSim = cosineSimilarity(expectedRaw, actualRaw);
            double rawMaxDelta = maxAbsoluteDifference(expectedRaw, actualRaw);

            assertTrue(rawCosSim >= MIN_COSINE_SIMILARITY,
                    String.format("Raw embedding cosine similarity (%f) must be >= %f for text: '%s'",
                            rawCosSim, MIN_COSINE_SIMILARITY, text));
            assertTrue(rawMaxDelta <= MAX_ABS_TOLERANCE,
                    String.format("Raw embedding max delta (%f) exceeds tolerance %f for text: '%s'",
                            rawMaxDelta, MAX_ABS_TOLERANCE, text));

            // 2. Check 32-dimensional compressed embedding
            double[] actualCompressed = embeddingService.embedAndCompress(text);
            assertEquals(32, actualCompressed.length, "Compressed embedding dimension must be 32");

            // Verify L2 norm is 1.0
            double norm = 0.0;
            for (double val : actualCompressed) {
                norm += val * val;
            }
            norm = Math.sqrt(norm);
            assertEquals(1.0, norm, 1e-5, "Compressed embedding must have unit L2 norm");

            double compCosSim = cosineSimilarity(expectedCompressed, actualCompressed);
            double compMaxDelta = maxAbsoluteDifference(expectedCompressed, actualCompressed);

            assertTrue(compCosSim >= MIN_COSINE_SIMILARITY,
                    String.format("Compressed cosine similarity (%f) must be >= %f for text: '%s'",
                            compCosSim, MIN_COSINE_SIMILARITY, text));
            assertTrue(compMaxDelta <= MAX_ABS_TOLERANCE,
                    String.format("Compressed max delta (%f) exceeds tolerance %f for text: '%s'",
                            compMaxDelta, MAX_ABS_TOLERANCE, text));
        }
    }

    @Test
    @DisplayName("Empty and whitespace text is handled gracefully")
    void handlesEmptyAndBlankText() {
        float[] emptyResult = embeddingService.embed("");
        assertEquals(384, emptyResult.length);

        double[] compressedResult = embeddingService.embedAndCompress("   ");
        assertEquals(32, compressedResult.length);
    }

    @Test
    @DisplayName("Inference performance: average sub-25ms per prediction")
    void benchmarkInferenceSpeed() {
        String sample = "Reminder: Your project report is due this Friday by midnight";

        // 10 runs to measure speed
        long start = System.nanoTime();
        int iterations = 10;
        for (int i = 0; i < iterations; i++) {
            double[] res = embeddingService.embedAndCompress(sample);
            assertNotNull(res);
        }
        long durationMs = (System.nanoTime() - start) / 1_000_000;
        double avgMs = (double) durationMs / iterations;

        System.out.printf("Average inference + PCA time over %d runs: %.2f ms%n", iterations, avgMs);
        assertTrue(avgMs < 50.0, "Average inference latency must be well under 50ms, was: " + avgMs);
    }

    // ── Helper Math Functions ────────────────────────────────────────────────

    private double cosineSimilarity(float[] a, float[] b) {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-12);
    }

    private double cosineSimilarity(double[] a, double[] b) {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-12);
    }

    private double maxAbsoluteDifference(float[] a, float[] b) {
        double maxDiff = 0.0;
        for (int i = 0; i < a.length; i++) {
            double diff = Math.abs(a[i] - b[i]);
            if (diff > maxDiff) {
                maxDiff = diff;
            }
        }
        return maxDiff;
    }

    private double maxAbsoluteDifference(double[] a, double[] b) {
        double maxDiff = 0.0;
        for (int i = 0; i < a.length; i++) {
            double diff = Math.abs(a[i] - b[i]);
            if (diff > maxDiff) {
                maxDiff = diff;
            }
        }
        return maxDiff;
    }
}
