package com.flbehavior.coordinator.node;

import jakarta.persistence.*;
import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "edge_nodes", indexes = {
        @Index(name = "idx_edge_nodes_site_code", columnList = "site_code")
})
public class EdgeNode {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    private UUID id;

    @Column(name = "node_name", nullable = false, unique = true, length = 100)
    private String nodeName;

    @Column(name = "site_code", nullable = false, length = 50)
    private String siteCode;

    @Column(name = "api_token", nullable = false, unique = true, length = 128)
    private String apiToken;

    @Column(name = "status", nullable = false, length = 20)
    private String status = "ACTIVE";

    @Column(name = "registered_at", nullable = false, updatable = false)
    private Instant registeredAt;

    @Column(name = "last_seen_at", nullable = false)
    private Instant lastSeenAt;

    protected EdgeNode() {
    }

    public EdgeNode(String nodeName, String siteCode, String apiToken) {
        Instant now = Instant.now();
        this.nodeName = nodeName;
        this.siteCode = siteCode;
        this.apiToken = apiToken;
        this.status = "ACTIVE";
        this.registeredAt = now;
        this.lastSeenAt = now;
    }

    public void markSeen() {
        this.lastSeenAt = Instant.now();
    }

    public UUID getId() { return id; }
    public String getNodeName() { return nodeName; }
    public String getSiteCode() { return siteCode; }
    public String getApiToken() { return apiToken; }
    public String getStatus() { return status; }
    public Instant getRegisteredAt() { return registeredAt; }
    public Instant getLastSeenAt() { return lastSeenAt; }

    public void setStatus(String status) { this.status = status; }
}
