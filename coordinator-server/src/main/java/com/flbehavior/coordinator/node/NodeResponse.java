package com.flbehavior.coordinator.node;

import java.time.Instant;
import java.util.UUID;

public record NodeResponse(
        UUID id,
        String nodeName,
        String siteCode,
        String apiToken,
        String status,
        Instant registeredAt,
        Instant lastSeenAt
) {
    public static NodeResponse from(EdgeNode node, boolean includeToken) {
        return new NodeResponse(
                node.getId(),
                node.getNodeName(),
                node.getSiteCode(),
                includeToken ? node.getApiToken() : null,
                node.getStatus(),
                node.getRegisteredAt(),
                node.getLastSeenAt()
        );
    }
}
