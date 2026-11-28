package com.flbehavior.coordinator.event;

import java.time.Instant;
import java.util.UUID;

public record EventResponse(
        UUID eventId,
        UUID nodeId,
        String siteCode,
        String modelVersion,
        double anomalyScore,
        double thresholdUsed,
        double inferenceLatencyMs,
        Instant detectedAt,
        Instant receivedAt
) {
    public static EventResponse from(AnomalyEvent event) {
        return new EventResponse(
                event.getId(),
                event.getNode().getId(),
                event.getNode().getSiteCode(),
                event.getModelVersion(),
                event.getAnomalyScore(),
                event.getThresholdUsed(),
                event.getInferenceLatencyMs(),
                event.getDetectedAt(),
                event.getReceivedAt()
        );
    }
}
