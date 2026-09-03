package com.notificationrouter.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Applies a pre-fit Principal Component Analysis (PCA) projection and L2 normalization
 * to reduce 384-dimensional sentence embeddings down to 32 dimensions.
 * <p>
 * Mathematical Formulation:
 * $$y_j = \sum_{k=0}^{383} (x_k - \mu_k) \cdot W_{j, k} \quad (j = 0 \dots 31)$$
 * $$z_j = \frac{y_j}{\|y\|_2 + 10^{-9}}$$
 * where:
 * <ul>
 *   <li>$\mu \in \mathbb{R}^{384}$ is the feature-wise training mean ({@code mean_})</li>
 *   <li>$W \in \mathbb{R}^{32 \times 384}$ is the orthogonal projection matrix ({@code components_})</li>
 *   <li>$z \in \mathbb{R}^{32}$ is the normalized compressed semantic representation</li>
 * </ul>
 */
public final class PcaTransformer {

    private static final double EPSILON = 1e-9;
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final int nFeatures;
    private final int nComponents;
    private final float[] mean;
    private final float[][] components;

    public PcaTransformer(float[] mean, float[][] components) {
        Objects.requireNonNull(mean, "mean vector cannot be null");
        Objects.requireNonNull(components, "components matrix cannot be null");

        this.nFeatures = mean.length;
        this.nComponents = components.length;

        if (nComponents == 0 || nFeatures == 0) {
            throw new IllegalArgumentException("PCA components or features cannot be 0");
        }

        this.mean = new float[nFeatures];
        System.arraycopy(mean, 0, this.mean, 0, nFeatures);

        this.components = new float[nComponents][nFeatures];
        for (int i = 0; i < nComponents; i++) {
            if (components[i] == null || components[i].length != nFeatures) {
                throw new IllegalArgumentException("Component row " + i + " must have length " + nFeatures);
            }
            System.arraycopy(components[i], 0, this.components[i], 0, nFeatures);
        }
    }

    /**
     * Loads pre-fit PCA parameters from a JSON file (exported from scikit-learn).
     *
     * @param jsonPath path to pca_model.json
     * @return initialized PcaTransformer
     * @throws IOException if reading or parsing fails
     */
    public static PcaTransformer load(Path jsonPath) throws IOException {
        try (InputStream in = Files.newInputStream(jsonPath)) {
            return load(in);
        }
    }

    /**
     * Loads pre-fit PCA parameters from an InputStream.
     */
    public static PcaTransformer load(InputStream in) throws IOException {
        JsonNode root = MAPPER.readTree(in);
        int nComponents = root.get("n_components").asInt();
        int nFeatures = root.get("n_features").asInt();

        float[] mean = new float[nFeatures];
        JsonNode meanNode = root.get("mean");
        for (int i = 0; i < nFeatures; i++) {
            mean[i] = (float) meanNode.get(i).asDouble();
        }

        float[][] components = new float[nComponents][nFeatures];
        JsonNode compNode = root.get("components");
        for (int i = 0; i < nComponents; i++) {
            JsonNode rowNode = compNode.get(i);
            for (int j = 0; j < nFeatures; j++) {
                components[i][j] = (float) rowNode.get(j).asDouble();
            }
        }

        return new PcaTransformer(mean, components);
    }

    /**
     * Transforms a 384-dimensional raw embedding into a 32-dimensional L2-normalized vector.
     *
     * @param rawEmbedding 384-dimensional float vector
     * @return 32-dimensional double vector with $\|z\|_2 = 1.0$
     */
    public double[] transform(float[] rawEmbedding) {
        Objects.requireNonNull(rawEmbedding, "rawEmbedding cannot be null");
        if (rawEmbedding.length != nFeatures) {
            throw new IllegalArgumentException(String.format(
                    "Expected %d features, but got embedding with length %d", nFeatures, rawEmbedding.length));
        }

        double[] projected = new double[nComponents];
        double sumSq = 0.0;

        for (int j = 0; j < nComponents; j++) {
            double dot = 0.0;
            float[] compRow = components[j];
            for (int k = 0; k < nFeatures; k++) {
                dot += (rawEmbedding[k] - mean[k]) * compRow[k];
            }
            projected[j] = dot;
            sumSq += dot * dot;
        }

        // L2-normalize: z = y / (norm + 1e-9)
        double norm = Math.sqrt(sumSq) + EPSILON;
        double[] normalized = new double[nComponents];
        for (int j = 0; j < nComponents; j++) {
            normalized[j] = projected[j] / norm;
        }

        return normalized;
    }

    public int getNFeatures() {
        return nFeatures;
    }

    public int getNComponents() {
        return nComponents;
    }
}
