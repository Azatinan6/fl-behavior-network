package com.flbehavior.coordinator.federated;

import java.util.UUID;

public record UpdateReceiptResponse(
        UUID updateId,
        int targetRound,
        int pendingCountForRound,
        int requiredNodes,
        boolean aggregated,
        String globalModelVersion,
        double computedL2Norm
) {}
