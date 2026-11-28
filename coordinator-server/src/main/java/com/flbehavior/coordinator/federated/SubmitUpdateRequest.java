package com.flbehavior.coordinator.federated;

import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.PositiveOrZero;

import java.util.Map;
import java.util.UUID;

public record SubmitUpdateRequest(
        @NotNull(message = "nodeId zorunludur")
        UUID nodeId,

        @Min(value = 0, message = "baseRound negatif olamaz")
        int baseRound,

        @Positive(message = "sampleCount pozitif olmalıdır")
        int sampleCount,

        @Positive(message = "clipNorm pozitif olmalıdır")
        double clipNorm,

        @PositiveOrZero(message = "noiseMultiplier negatif olamaz")
        double noiseMultiplier,

        @NotEmpty(message = "weights boş olamaz")
        Map<String, double[]> weights
) {}
