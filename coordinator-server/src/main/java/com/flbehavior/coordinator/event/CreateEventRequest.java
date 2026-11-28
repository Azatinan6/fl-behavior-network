package com.flbehavior.coordinator.event;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.PositiveOrZero;

import java.time.Instant;
import java.util.UUID;

public record CreateEventRequest(
        @NotNull(message = "nodeId zorunludur")
        UUID nodeId,

        @NotBlank(message = "modelVersion zorunludur")
        String modelVersion,

        @PositiveOrZero(message = "anomalyScore negatif olamaz")
        double anomalyScore,

        @PositiveOrZero(message = "thresholdUsed negatif olamaz")
        double thresholdUsed,

        @PositiveOrZero(message = "inferenceLatencyMs negatif olamaz")
        double inferenceLatencyMs,

        @NotNull(message = "detectedAt zorunludur")
        Instant detectedAt
) {}
