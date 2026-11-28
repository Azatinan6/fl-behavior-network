package com.flbehavior.coordinator.node;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.security.MessageDigest;
import java.security.SecureRandom;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.List;
import java.util.UUID;

@Service
public class NodeService {

    private final EdgeNodeRepository nodeRepository;
    private final SecureRandom secureRandom = new SecureRandom();

    public NodeService(EdgeNodeRepository nodeRepository) {
        this.nodeRepository = nodeRepository;
    }

    @Transactional
    public NodeResponse registerNode(RegisterNodeRequest request) {
        if (nodeRepository.existsByNodeName(request.nodeName())) {
            throw new IllegalArgumentException("Bu isimde bir cihaz zaten kayıtlı: " + request.nodeName());
        }

        String token = generateSecureToken();
        EdgeNode saved = nodeRepository.save(
                new EdgeNode(request.nodeName(), request.siteCode(), token)
        );
        return NodeResponse.from(saved, true);
    }

    @Transactional(readOnly = true)
    public List<NodeResponse> listNodes() {
        return nodeRepository.findAll().stream()
                .map(node -> NodeResponse.from(node, false))
                .toList();
    }

    @Transactional
    public EdgeNode verifyAndTouchNode(UUID nodeId, String apiToken) {
        EdgeNode node = nodeRepository.findById(nodeId)
                .orElseThrow(() -> new IllegalArgumentException("Cihaz bulunamadı: " + nodeId));

        if (!"ACTIVE".equals(node.getStatus())) {
            throw new SecurityException("Cihaz aktif değil.");
        }

        // Zamanlama saldırılarına (timing attack) karşı sabit zamanlı karşılaştırma
        boolean tokenMatches = MessageDigest.isEqual(
                node.getApiToken().getBytes(StandardCharsets.UTF_8),
                apiToken.getBytes(StandardCharsets.UTF_8)
        );

        if (!tokenMatches) {
            throw new SecurityException("Geçersiz cihaz token'ı.");
        }

        node.markSeen();
        return node;
    }

    private String generateSecureToken() {
        byte[] bytes = new byte[32];
        secureRandom.nextBytes(bytes);
        return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
    }
}
