package com.notificationrouter.entity.converter;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests verifying exact floating-point round-trip serialization and deserialization
 * for {@link DoubleMatrixJsonConverter} and {@link DoubleVectorJsonConverter}.
 */
class MatrixJsonConverterTest {

    private DoubleMatrixJsonConverter matrixConverter;
    private DoubleVectorJsonConverter vectorConverter;

    @BeforeEach
    void setUp() {
        matrixConverter = new DoubleMatrixJsonConverter();
        vectorConverter = new DoubleVectorJsonConverter();
    }

    @Test
    @DisplayName("Null values convert to null in both directions")
    void handlesNullValues() {
        assertNull(matrixConverter.convertToDatabaseColumn(null));
        assertNull(matrixConverter.convertToEntityAttribute(null));
        assertNull(matrixConverter.convertToEntityAttribute("   "));

        assertNull(vectorConverter.convertToDatabaseColumn(null));
        assertNull(vectorConverter.convertToEntityAttribute(null));
        assertNull(vectorConverter.convertToEntityAttribute("   "));
    }

    @Test
    @DisplayName("Full 65x65 matrix preserves exact floating point round-trip equality with ZERO tolerance")
    void full65x65MatrixExactZeroToleranceRoundTrip() {
        int d = 65;
        double[][] original = new double[d][d];
        Random rng = new Random(1337);

        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                original[i][j] = rng.nextGaussian() * 100.0;
            }
        }

        String json = matrixConverter.convertToDatabaseColumn(original);
        assertNotNull(json);
        assertTrue(json.startsWith("[[") && json.endsWith("]]"));

        double[][] roundtripped = matrixConverter.convertToEntityAttribute(json);
        assertNotNull(roundtripped);
        assertEquals(d, roundtripped.length);

        // Bit-for-bit exact check with zero tolerance on all 4,225 elements
        for (int i = 0; i < d; i++) {
            assertEquals(d, roundtripped[i].length);
            for (int j = 0; j < d; j++) {
                assertEquals(original[i][j], roundtripped[i][j],
                        "Matrix cell [" + i + "][" + j + "] must match with zero tolerance");
                assertEquals(Double.doubleToLongBits(original[i][j]),
                        Double.doubleToLongBits(roundtripped[i][j]),
                        "Matrix cell [" + i + "][" + j + "] must be bit-for-bit identical");
            }
        }
    }

    @Test
    @DisplayName("65-length vector preserves exact floating point round-trip equality with ZERO tolerance")
    void length65VectorExactZeroToleranceRoundTrip() {
        int d = 65;
        double[] original = new double[d];
        Random rng = new Random(42);

        for (int i = 0; i < d; i++) {
            original[i] = rng.nextGaussian() * 50.0;
        }

        String json = vectorConverter.convertToDatabaseColumn(original);
        assertNotNull(json);
        assertTrue(json.startsWith("[") && json.endsWith("]"));

        double[] roundtripped = vectorConverter.convertToEntityAttribute(json);
        assertNotNull(roundtripped);
        assertEquals(d, roundtripped.length);

        // Bit-for-bit exact check with zero tolerance on all 65 elements
        for (int i = 0; i < d; i++) {
            assertEquals(original[i], roundtripped[i],
                    "Vector element [" + i + "] must match with zero tolerance");
            assertEquals(Double.doubleToLongBits(original[i]),
                    Double.doubleToLongBits(roundtripped[i]),
                    "Vector element [" + i + "] must be bit-for-bit identical");
        }
    }

    @Test
    @DisplayName("Extreme magnitudes and edge values round-trip exactly")
    void extremeValuesRoundTripExactly() {
        double[] edgeValues = {
                0.0,
                -0.0,
                1.0,
                -1.0,
                1e-15,
                -1e-15,
                1e15,
                -1e15,
                Math.PI,
                Math.E,
                Double.MIN_NORMAL,
                1.2345678901234567e-5,
                9.876543210987654e7
        };

        String json = vectorConverter.convertToDatabaseColumn(edgeValues);
        double[] restored = vectorConverter.convertToEntityAttribute(json);

        assertEquals(edgeValues.length, restored.length);
        for (int i = 0; i < edgeValues.length; i++) {
            assertEquals(edgeValues[i], restored[i],
                    "Edge value at index " + i + " (" + edgeValues[i] + ") must round-trip exactly");
            assertEquals(Double.doubleToLongBits(edgeValues[i]),
                    Double.doubleToLongBits(restored[i]),
                    "Edge value at index " + i + " must have identical IEEE 754 bit representation");
        }
    }
}
