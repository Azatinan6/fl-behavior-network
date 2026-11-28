package com.flbehavior.coordinator.federated;

import com.flbehavior.coordinator.node.EdgeNode;
import com.flbehavior.coordinator.node.NodeService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import tools.jackson.databind.ObjectMapper;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@Service
public class FederatedService {

    private static final double MAX_ALLOWED_WEIGHT_NORM = 500.0;

    private record WeightsPayload(Map<String, double[]> weights) {}

    private final GlobalModelRepository globalModelRepository;
    private final ModelUpdateRepository modelUpdateRepository;
    private final NodeService nodeService;
    private final ObjectMapper objectMapper;
    private final Path modelsDir;
    private final int minNodesPerRound;

    public FederatedService(
            GlobalModelRepository globalModelRepository,
            ModelUpdateRepository modelUpdateRepository,
            NodeService nodeService,
            ObjectMapper objectMapper,
            @Value("${fl.storage.models-dir:../storage/models}") String modelsDirPath,
            @Value("${fl.aggregation.min-nodes-per-round:2}") int minNodesPerRound
    ) {
        this.globalModelRepository = globalModelRepository;
        this.modelUpdateRepository = modelUpdateRepository;
        this.nodeService = nodeService;
        this.objectMapper = objectMapper;
        this.modelsDir = Path.of(modelsDirPath).toAbsolutePath().normalize();
        this.minNodesPerRound = minNodesPerRound;
    }

    @Transactional
    public synchronized UpdateReceiptResponse submitUpdate(String nodeToken, SubmitUpdateRequest request) {
        EdgeNode node = nodeService.verifyAndTouchNode(request.nodeId(), nodeToken);

        int currentGlobalRound = globalModelRepository.findTopByOrderByRoundNumberDesc()
                .map(GlobalModel::getRoundNumber)
                .orElse(0);
        int targetRound = currentGlobalRound + 1;

        if (modelUpdateRepository.existsByNodeIdAndRoundNumber(node.getId(), targetRound)) {
            throw new IllegalArgumentException("Bu cihaz Tur " + targetRound + " için zaten güncelleme gönderdi.");
        }

        double norm = validateAndMeasureNorm(request.weights());

        Path updateFile = saveWeightsFile(
                modelsDir.resolve("updates").resolve("round_" + targetRound + "_" + node.getNodeName() + ".json"),
                request.weights()
        );

        ModelUpdate savedUpdate = modelUpdateRepository.save(new ModelUpdate(
                node,
                targetRound,
                request.sampleCount(),
                norm,
                request.clipNorm(),
                request.noiseMultiplier(),
                updateFile.toString()
        ));

        List<ModelUpdate> pending = modelUpdateRepository.findByRoundNumberAndStatus(targetRound, "PENDING");

        if (pending.size() >= minNodesPerRound) {
            GlobalModel aggregatedModel = runFedAvg(targetRound, pending);
            return new UpdateReceiptResponse(
                    savedUpdate.getId(),
                    targetRound,
                    pending.size(),
                    minNodesPerRound,
                    true,
                    aggregatedModel.getModelVersion(),
                    norm
            );
        }

        return new UpdateReceiptResponse(
                savedUpdate.getId(),
                targetRound,
                pending.size(),
                minNodesPerRound,
                false,
                null,
                norm
        );
    }

    @Transactional(readOnly = true)
    public Optional<GlobalModelResponse> getLatestGlobalModel() {
        return globalModelRepository.findTopByOrderByRoundNumberDesc().map(gm -> {
            Map<String, double[]> weights = readWeightsFile(Path.of(gm.getFilePath()));
            return new GlobalModelResponse(
                    gm.getRoundNumber(),
                    gm.getModelVersion(),
                    gm.getParticipatingNodes(),
                    gm.getTotalSamples(),
                    gm.getCreatedAt(),
                    weights
            );
        });
    }

    @Transactional(readOnly = true)
    public List<GlobalModelResponse> listRoundsMetadata() {
        return globalModelRepository.findAllByOrderByRoundNumberDesc().stream()
                .map(gm -> new GlobalModelResponse(
                        gm.getRoundNumber(),
                        gm.getModelVersion(),
                        gm.getParticipatingNodes(),
                        gm.getTotalSamples(),
                        gm.getCreatedAt(),
                        null
                ))
                .toList();
    }

    private GlobalModel runFedAvg(int targetRound, List<ModelUpdate> updates) {
        int totalSamples = updates.stream().mapToInt(ModelUpdate::getSampleCount).sum();
        Map<String, double[]> aggregated = new LinkedHashMap<>();

        for (ModelUpdate u : updates) {
            Map<String, double[]> clientWeights = readWeightsFile(Path.of(u.getFilePath()));
            double weightFactor = (double) u.getSampleCount() / (double) totalSamples;

            if (aggregated.isEmpty()) {
                for (Map.Entry<String, double[]> entry : clientWeights.entrySet()) {
                    double[] src = entry.getValue();
                    double[] acc = new double[src.length];
                    for (int i = 0; i < src.length; i++) {
                        acc[i] = src[i] * weightFactor;
                    }
                    aggregated.put(entry.getKey(), acc);
                }
            } else {
                if (!aggregated.keySet().equals(clientWeights.keySet())) {
                    throw new IllegalArgumentException("Katman şeması uyuşmayan model güncellemesi tespit edildi.");
                }
                for (Map.Entry<String, double[]> entry : clientWeights.entrySet()) {
                    double[] acc = aggregated.get(entry.getKey());
                    double[] src = entry.getValue();
                    if (acc.length != src.length) {
                        throw new IllegalArgumentException("Katman boyutu uyuşmazlığı: " + entry.getKey());
                    }
                    for (int i = 0; i < src.length; i++) {
                        acc[i] += src[i] * weightFactor;
                    }
                }
            }
        }

        String version = "st-gcn-ae-fl-r" + targetRound;
        Path globalFile = saveWeightsFile(
                modelsDir.resolve("global_round_" + targetRound + ".json"),
                aggregated
        );

        for (ModelUpdate u : updates) {
            u.markAggregated();
        }
        modelUpdateRepository.saveAll(updates);

        return globalModelRepository.save(new GlobalModel(
                targetRound,
                version,
                globalFile.toString(),
                updates.size(),
                totalSamples
        ));
    }

    private double validateAndMeasureNorm(Map<String, double[]> weights) {
        double sumSq = 0.0;
        for (Map.Entry<String, double[]> entry : weights.entrySet()) {
            double[] arr = entry.getValue();
            if (arr == null || arr.length == 0) {
                throw new IllegalArgumentException("Boş ağırlık katmanı: " + entry.getKey());
            }
            for (double v : arr) {
                if (Double.isNaN(v) || Double.isInfinite(v)) {
                    throw new IllegalArgumentException("Geçersiz sayısal değer (NaN/Inf): " + entry.getKey());
                }
                sumSq += v * v;
            }
        }
        double norm = Math.sqrt(sumSq);
        if (norm > MAX_ALLOWED_WEIGHT_NORM) {
            throw new IllegalArgumentException("Ağırlık normu güvenlik sınırını aşıyor (olası model zehirlenmesi): " + norm);
        }
        return norm;
    }

    private Path saveWeightsFile(Path path, Map<String, double[]> weights) {
        try {
            Files.createDirectories(path.getParent());
            objectMapper.writeValue(path.toFile(), new WeightsPayload(weights));
            return path;
        } catch (Exception e) {
            throw new IllegalStateException("Model ağırlık dosyası yazılamadı: " + path, e);
        }
    }

    private Map<String, double[]> readWeightsFile(Path path) {
        try {
            return objectMapper.readValue(path.toFile(), WeightsPayload.class).weights();
        } catch (Exception e) {
            throw new IllegalStateException("Model ağırlık dosyası okunamadı: " + path, e);
        }
    }
}
