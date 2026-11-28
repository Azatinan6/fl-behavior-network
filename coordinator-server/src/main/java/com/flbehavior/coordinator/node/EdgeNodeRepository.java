package com.flbehavior.coordinator.node;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Optional;
import java.util.UUID;

public interface EdgeNodeRepository extends JpaRepository<EdgeNode, UUID> {
    Optional<EdgeNode> findByNodeName(String nodeName);
    boolean existsByNodeName(String nodeName);
}
