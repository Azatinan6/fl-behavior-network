package com.flbehavior.coordinator.federated;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.UUID;

public interface ModelUpdateRepository extends JpaRepository<ModelUpdate, UUID> {
    boolean existsByNodeIdAndRoundNumber(UUID nodeId, int roundNumber);
    List<ModelUpdate> findByRoundNumberAndStatus(int roundNumber, String status);
}
