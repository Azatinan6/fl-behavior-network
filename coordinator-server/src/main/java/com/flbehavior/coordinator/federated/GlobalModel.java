package com.flbehavior.coordinator.federated;

import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "global_models")
public class GlobalModel {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @Column(name = "round_number", nullable = false, unique = true)
    private int roundNumber;

    @Column(name = "model_version", nullable = false, unique = true, length = 60)
    private String modelVersion;

    @Column(name = "file_path", nullable = false, length = 255)
    private String filePath;

    @Column(name = "participating_nodes", nullable = false)
    private int participatingNodes;

    @Column(name = "total_samples", nullable = false)
    private int totalSamples;

    @Column(name = "created_at", nullable = false, updatable = false)
    private Instant createdAt;

    protected GlobalModel() {
    }

    public GlobalModel(int roundNumber, String modelVersion, String filePath, int participatingNodes, int totalSamples) {
        this.roundNumber = roundNumber;
        this.modelVersion = modelVersion;
        this.filePath = filePath;
        this.participatingNodes = participatingNodes;
        this.totalSamples = totalSamples;
        this.createdAt = Instant.now();
    }

    public UUID getId() { return id; }
    public int getRoundNumber() { return roundNumber; }
    public String getModelVersion() { return modelVersion; }
    public String getFilePath() { return filePath; }
    public int getParticipatingNodes() { return participatingNodes; }
    public int getTotalSamples() { return totalSamples; }
    public Instant getCreatedAt() { return createdAt; }
}
