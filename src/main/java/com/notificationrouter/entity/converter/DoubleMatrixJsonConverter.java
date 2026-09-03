package com.notificationrouter.entity.converter;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.persistence.AttributeConverter;
import jakarta.persistence.Converter;

import java.io.IOException;

/**
 * JPA AttributeConverter that maps a 2D {@code double[][]} matrix (such as the 65x65
 * inverse covariance matrix $A^{-1}$) to a JSON string for PostgreSQL {@code JSONB} storage.
 */
@Converter(autoApply = false)
public class DoubleMatrixJsonConverter implements AttributeConverter<double[][], String> {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @Override
    public String convertToDatabaseColumn(double[][] attribute) {
        if (attribute == null) {
            return null;
        }
        try {
            return MAPPER.writeValueAsString(attribute);
        } catch (JsonProcessingException e) {
            throw new IllegalArgumentException("Error converting double[][] matrix to JSON", e);
        }
    }

    @Override
    public double[][] convertToEntityAttribute(String dbData) {
        if (dbData == null || dbData.isBlank()) {
            return null;
        }
        try {
            return MAPPER.readValue(dbData, double[][].class);
        } catch (IOException e) {
            throw new IllegalArgumentException("Error parsing JSON to double[][] matrix: " + dbData, e);
        }
    }
}
