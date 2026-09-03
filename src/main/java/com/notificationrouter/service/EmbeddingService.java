package com.notificationrouter.service;

import ai.djl.ModelException;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.djl.huggingface.translator.TextEmbeddingTranslator;
import ai.djl.inference.Predictor;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;
import com.notificationrouter.config.EmbeddingProperties;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Objects;

/**
 * Service providing in-process semantic text embeddings and PCA dimensionality reduction.
 * <p>
 * Architecture:
 * <ul>
 *   <li>Embeds text using {@code all-MiniLM-L6-v2} (ONNX Runtime via DJL) $\rightarrow$ 384-dim L2-normalized vector</li>
 *   <li>Compresses 384-dim $\rightarrow$ 32-dim using pre-fit {@link PcaTransformer} and L2-normalizes</li>
 *   <li>Zero external Python dependencies at runtime</li>
 *   <li>Model is loaded once at startup and shared across threads via {@link ThreadLocal} predictors</li>
 * </ul>
 */
@Service
public class EmbeddingService implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(EmbeddingService.class);

    private final ZooModel<String, float[]> model;
    private final PcaTransformer pcaTransformer;
    private final ThreadLocal<Predictor<String, float[]>> threadLocalPredictor;

    @Autowired
    public EmbeddingService(EmbeddingProperties properties) throws IOException, ModelException {
        this(Paths.get(properties.getModelDir()), Paths.get(properties.getPcaPath()));
    }

    public EmbeddingService(Path modelDir, Path pcaPath) throws IOException, ModelException {
        Objects.requireNonNull(modelDir, "modelDir cannot be null");
        Objects.requireNonNull(pcaPath, "pcaPath cannot be null");

        if (!Files.exists(modelDir)) {
            throw new IllegalArgumentException("Model directory does not exist: " + modelDir.toAbsolutePath());
        }
        if (!Files.exists(pcaPath)) {
            throw new IllegalArgumentException("PCA parameter file does not exist: " + pcaPath.toAbsolutePath());
        }

        log.info("Initializing EmbeddingService with model from: {} and PCA from: {}",
                modelDir.toAbsolutePath(), pcaPath.toAbsolutePath());

        // 1. Load Hugging Face Fast Tokenizer
        Path tokenizerPath = modelDir.resolve("tokenizer.json");
        if (!Files.exists(tokenizerPath)) {
            throw new IllegalArgumentException("tokenizer.json not found in: " + modelDir.toAbsolutePath());
        }

        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.builder()
                .optTokenizerPath(tokenizerPath)
                .optPadding(true)
                .optTruncation(true)
                .optMaxLength(256)
                .build();

        // 2. Build DJL TextEmbeddingTranslator (mean pooling + L2 normalize)
        TextEmbeddingTranslator translator = TextEmbeddingTranslator.builder(tokenizer)
                .optPoolingMode("mean")
                .optNormalize(true)
                .optIncludeTokenTypes(true)
                .build();

        // 3. Load ONNX Model via DJL ONNX Runtime Engine
        Criteria<String, float[]> criteria = Criteria.builder()
                .setTypes(String.class, float[].class)
                .optEngine("OnnxRuntime")
                .optModelPath(modelDir)
                .optModelName("model.onnx")
                .optTranslator(translator)
                .build();

        long start = System.currentTimeMillis();
        this.model = criteria.loadModel();
        long loadTime = System.currentTimeMillis() - start;
        log.info("ONNX model loaded into JVM in {} ms", loadTime);

        // 4. Load PCA Transformer
        this.pcaTransformer = PcaTransformer.load(pcaPath);
        log.info("PCA parameters loaded successfully ({} -> {} dimensions)",
                pcaTransformer.getNFeatures(), pcaTransformer.getNComponents());

        // 5. Thread-safe predictor factory
        this.threadLocalPredictor = ThreadLocal.withInitial(model::newPredictor);

        // Warmup inference on dummy text
        embed("warmup");
        log.info("EmbeddingService warmup complete");
    }

    /**
     * Embeds input notification text into a 384-dimensional normalized vector.
     *
     * @param text notification text
     * @return 384-dimensional float vector
     */
    public float[] embed(String text) {
        if (text == null || text.isBlank()) {
            text = "";
        }
        try {
            return threadLocalPredictor.get().predict(text);
        } catch (TranslateException e) {
            throw new RuntimeException("Embedding inference failed for input: '" + text + "'", e);
        }
    }

    /**
     * Embeds notification text to 384 dimensions and compresses it to 32 dimensions via PCA.
     * The resulting 32-dimensional vector is L2-normalized and directly ready for
     * concatenation into the 65-dimensional LinUCB context vector.
     *
     * @param text notification text
     * @return 32-dimensional double vector with unit L2-norm
     */
    public double[] embedAndCompress(String text) {
        float[] raw384 = embed(text);
        return pcaTransformer.transform(raw384);
    }

    public PcaTransformer getPcaTransformer() {
        return pcaTransformer;
    }

    @PreDestroy
    @Override
    public void close() {
        if (model != null) {
            log.info("Closing DJL ZooModel and releasing native ONNX runtime resources");
            model.close();
        }
    }
}
