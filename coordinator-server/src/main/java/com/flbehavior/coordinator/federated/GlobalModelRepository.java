package com.flbehavior.coordinator.federated;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;

public interface GlobalModelRepository extends JpaRepository<GlobalModel, UUID> {
    Optional<GlobalModel> findTopByOrderByRoundNumberDesc();
    List<GlobalModel> findAllByOrderByRoundNumberDesc();
}
