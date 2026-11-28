package com.flbehavior.coordinator.event;

import com.flbehavior.coordinator.node.EdgeNode;
import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "anomaly_events", indexes = {
        @Index(name = "idx_anomaly_events_detected_at", columnList = "detected_at"),
        @Index(name = "idx_anomaly_events_node_id", columnList = "node_id")
})
public class AnomalyEvent {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "node_id", nullable = false)
    private EdgeNode node;

    @Column(name = "model_version", nullable = false, length = 50)
    private String modelVersion;

    @Column(name = "anomaly_score", nullable = false)
    private double anomalyScore;

    @Column(name = "threshold_used", nullable = false)
    private double thresholdUsed;

    @Column(name = "inference_latency_ms", nullable = false)
    private double inferenceLatencyMs;

    @Column(name = "detected_at", nullable = false)
    private Instant detectedAt;

    @Column(name = "received_at", nullable = false, updatable = false)
    private Instant receivedAt;

    protected AnomalyEvent() {
    }

    public AnomalyEvent(
            EdgeNode node,
            String modelVersion,
            double anomalyScore,
            double thresholdUsed,
            double inferenceLatencyMs,
            Instant detectedAt
    ) {
        this.node = node;
        this.modelVersion = modelVersion;
        this.anomalyScore = anomalyScore;
        this.thresholdUsed = thresholdUsed;
        this.inferenceLatencyMs = inferenceLatencyMs;
        this.detectedAt = detectedAt;
        this.receivedAt = Instant.now();
    }

    public UUID getId() { return id; }
    public EdgeNode getNode() { return node; }
    public String getModelVersion() { return modelVersion; }
    public double getAnomalyScore() { return anomalyScore; }
    public double getThresholdUsed() { return thresholdUsed; }
    public double getInferenceLatencyMs() { return inferenceLatencyMs; }
    public Instant getDetectedAt() { return detectedAt; }
    public Instant getReceivedAt() { return receivedAt; }
}
