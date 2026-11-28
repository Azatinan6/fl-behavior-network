package com.flbehavior.coordinator.event;

import org.springframework.data.jpa.repository.EntityGraph;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.UUID;

public interface AnomalyEventRepository extends JpaRepository<AnomalyEvent, UUID> {

    @EntityGraph(attributePaths = "node")
    List<AnomalyEvent> findTop50ByOrderByDetectedAtDesc();

    @EntityGraph(attributePaths = "node")
    List<AnomalyEvent> findTop50ByNodeIdOrderByDetectedAtDesc(UUID nodeId);
}
