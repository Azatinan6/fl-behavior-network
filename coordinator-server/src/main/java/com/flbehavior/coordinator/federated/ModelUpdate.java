package com.flbehavior.coordinator.federated;

import com.flbehavior.coordinator.node.EdgeNode;
import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "model_updates", indexes = {
        @Index(name = "idx_model_updates_round", columnList = "round_number")
})
public class ModelUpdate {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "node_id", nullable = false)
    private EdgeNode node;

    @Column(name = "round_number", nullable = false)
    private int roundNumber;

    @Column(name = "sample_count", nullable = false)
    private int sampleCount;

    @Column(name = "l2_norm", nullable = false)
    private double l2Norm;

    @Column(name = "clip_norm", nullable = false)
    private double clipNorm;

    @Column(name = "noise_multiplier", nullable = false)
    private double noiseMultiplier;

    @Column(name = "file_path", nullable = false, length = 255)
    private String filePath;

    @Column(name = "status", nullable = false, length = 20)
    private String status;

    @Column(name = "submitted_at", nullable = false, updatable = false)
    private Instant submittedAt;

    protected ModelUpdate() {
    }

    public ModelUpdate(
            EdgeNode node,
            int roundNumber,
            int sampleCount,
            double l2Norm,
            double clipNorm,
            double noiseMultiplier,
            String filePath
    ) {
        this.node = node;
        this.roundNumber = roundNumber;
        this.sampleCount = sampleCount;
        this.l2Norm = l2Norm;
        this.clipNorm = clipNorm;
        this.noiseMultiplier = noiseMultiplier;
        this.filePath = filePath;
        this.status = "PENDING";
        this.submittedAt = Instant.now();
    }

    public void markAggregated() {
        this.status = "AGGREGATED";
    }

    public UUID getId() { return id; }
    public EdgeNode getNode() { return node; }
    public int getRoundNumber() { return roundNumber; }
    public int getSampleCount() { return sampleCount; }
    public double getL2Norm() { return l2Norm; }
    public double getClipNorm() { return clipNorm; }
    public double getNoiseMultiplier() { return noiseMultiplier; }
    public String getFilePath() { return filePath; }
    public String getStatus() { return status; }
    public Instant getSubmittedAt() { return submittedAt; }
}
