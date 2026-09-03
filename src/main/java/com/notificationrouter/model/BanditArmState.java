package com.notificationrouter.model;

import java.util.Arrays;
import java.util.Objects;

/**
 * Pure in-memory state container for a single bandit arm.
 * <p>
 * In disjoint LinUCB, each arm maintains:
 * <ul>
 *   <li>{@code aInverse}: The cached inverse covariance matrix $A^{-1} \in \mathbb{R}^{d \times d}$</li>
 *   <li>{@code bVector}: The accumulated reward-bias vector $b \in \mathbb{R}^d$</li>
 *   <li>{@code dimension}: The context dimensionality $d$ (e.g. 65 in full production)</li>
 * </ul>
 * This class has zero dependencies on JPA, Spring Data, or any persistence framework.
 */
public final class BanditArmState {

    private final int dimension;
    private final double[][] aInverse;
    private final double[] bVector;

    /**
     * Constructs a BanditArmState with the given matrix and vector.
     * Defensive copies are made to ensure encapsulation.
     *
     * @param aInverse square $d \times d$ inverse covariance matrix
     * @param bVector  length $d$ reward-weighted feature vector
     */
    public BanditArmState(double[][] aInverse, double[] bVector) {
        Objects.requireNonNull(aInverse, "aInverse matrix cannot be null");
        Objects.requireNonNull(bVector, "bVector cannot be null");

        this.dimension = bVector.length;
        if (aInverse.length != dimension) {
            throw new IllegalArgumentException(
                    "Matrix rows (" + aInverse.length + ") must match vector length (" + dimension + ")");
        }

        this.aInverse = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            if (aInverse[i] == null || aInverse[i].length != dimension) {
                throw new IllegalArgumentException(
                        "Matrix row " + i + " length must equal dimension " + dimension);
            }
            System.arraycopy(aInverse[i], 0, this.aInverse[i], 0, dimension);
        }

        this.bVector = new double[dimension];
        System.arraycopy(bVector, 0, this.bVector, 0, dimension);
    }

    /**
     * Factory method to initialize an arm state for a given dimension $d$.
     * $A^{-1}$ is initialized to the $d \times d$ identity matrix $I_d$,
     * and $b$ is initialized to the zero vector $\mathbf{0}_d$.
     *
     * @param dimension context dimensionality (must be > 0)
     * @return initialized BanditArmState
     */
    public static BanditArmState initialize(int dimension) {
        if (dimension <= 0) {
            throw new IllegalArgumentException("Dimension must be positive, got: " + dimension);
        }
        double[][] identity = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            identity[i][i] = 1.0;
        }
        double[] zeros = new double[dimension];
        return new BanditArmState(identity, zeros);
    }

    public int getDimension() {
        return dimension;
    }

    /**
     * Returns a defensive copy of the $d \times d$ inverse covariance matrix.
     */
    public double[][] getAInverse() {
        double[][] copy = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            System.arraycopy(aInverse[i], 0, copy[i], 0, dimension);
        }
        return copy;
    }

    /**
     * Returns a defensive copy of the length-$d$ bias vector.
     */
    public double[] getBVector() {
        double[] copy = new double[dimension];
        System.arraycopy(bVector, 0, copy, 0, dimension);
        return copy;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof BanditArmState that)) return false;
        if (dimension != that.dimension) return false;
        return Arrays.deepEquals(aInverse, that.aInverse) && Arrays.equals(bVector, that.bVector);
    }

    @Override
    public int hashCode() {
        int result = Objects.hash(dimension);
        result = 31 * result + Arrays.deepHashCode(aInverse);
        result = 31 * result + Arrays.hashCode(bVector);
        return result;
    }

    @Override
    public String toString() {
        return "BanditArmState(dimension=" + dimension + ")";
    }
}
