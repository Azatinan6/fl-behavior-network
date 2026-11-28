package com.flbehavior.coordinator.federated;

import java.time.Instant;
import java.util.Map;

public record GlobalModelResponse(
        int roundNumber,
        String modelVersion,
        int participatingNodes,
        int totalSamples,
        Instant createdAt,
        Map<String, double[]> weights
) {}
