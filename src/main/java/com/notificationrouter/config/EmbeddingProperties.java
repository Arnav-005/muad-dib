package com.notificationrouter.config;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.context.annotation.Configuration;

/**
 * Configuration properties for the semantic embedding and PCA pipeline.
 * Injected from application.yml (or env vars EMBEDDING_MODEL_DIR, EMBEDDING_PCA_PATH).
 */
@Configuration
@ConfigurationProperties(prefix = "app.embedding")
public class EmbeddingProperties {

    private String modelDir = "models/all-MiniLM-L6-v2";
    private String pcaPath = "models/pca_model.json";

    public String getModelDir() {
        return modelDir;
    }

    public void setModelDir(String modelDir) {
        this.modelDir = modelDir;
    }

    public String getPcaPath() {
        return pcaPath;
    }

    public void setPcaPath(String pcaPath) {
        this.pcaPath = pcaPath;
    }
}
